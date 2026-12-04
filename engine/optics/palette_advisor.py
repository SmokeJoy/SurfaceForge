"""Image-aware candidate filament palette advisor (simulated optics, user-selectable candidates only).

Selects the optimal 1..8 subset from a user-provided (or realistic standard PLA) candidate pool
to minimize simulated weighted CIEDE2000 error on a target image, respecting physical carve bounds.
Never fabricates imaginary unpurchasable continuous RGBs and always labels predictions SIMULATED.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Sequence

import numpy as np
from PIL import Image

from engine.optics.beer_lambert import Filament, linear_rgb_to_lab, srgb_to_linear
from engine.optics.metrics import delta_e_2000
from engine.optics.multifilament import build_multifilament_gamut, compute_state_required_carve_mm


STANDARD_PLA_CANDIDATE_LIBRARY: tuple[Filament, ...] = (
    Filament("PLA Black", (24, 24, 26), td_mm=0.35),
    Filament("PLA White", (242, 240, 234), td_mm=2.20),
    Filament("PLA Light Grey", (175, 178, 182), td_mm=1.60),
    Filament("PLA True Red", (212, 34, 34), td_mm=1.60),
    Filament("PLA Crimson", (156, 20, 44), td_mm=1.35),
    Filament("PLA Orange", (245, 124, 0), td_mm=2.40),
    Filament("PLA Warm Yellow", (253, 216, 53), td_mm=3.20),
    Filament("PLA Lemon Yellow", (245, 235, 92), td_mm=3.00),
    Filament("PLA Leaf Green", (46, 152, 62), td_mm=1.80),
    Filament("PLA Forest Green", (24, 96, 48), td_mm=1.20),
    Filament("PLA Lime Green", (134, 204, 62), td_mm=2.30),
    Filament("PLA Turquoise", (0, 172, 193), td_mm=2.10),
    Filament("PLA Sky Blue", (68, 166, 232), td_mm=2.25),
    Filament("PLA Royal Blue", (28, 76, 196), td_mm=1.65),
    Filament("PLA Navy Blue", (22, 38, 108), td_mm=1.10),
    Filament("PLA Purple", (91, 44, 142), td_mm=1.60),
    Filament("PLA Fuchsia", (216, 27, 122), td_mm=1.90),
    Filament("PLA Pink", (244, 143, 177), td_mm=2.60),
    Filament("PLA Warm Beige", (234, 194, 152), td_mm=2.50),
    Filament("PLA Brown", (112, 66, 38), td_mm=1.15),
)


def _dedupe_candidates(
    candidates: Sequence[Filament],
    fixed_core: Filament | None,
) -> list[Filament]:
    pool: list[Filament] = []
    seen_rgb: set[tuple[int, int, int]] = set()
    if fixed_core is not None:
        pool.append(fixed_core)
        seen_rgb.add(tuple(int(c) for c in fixed_core.rgb))
    for f in candidates:
        key = tuple(int(c) for c in f.rgb)
        if key in seen_rgb:
            continue
        seen_rgb.add(key)
        pool.append(f)
    return pool


def _quantize_weighted_lab_clusters(
    image: Image.Image,
    *,
    sample_grid: tuple[int, int] = (72, 72),
    roi_mask: np.ndarray | None = None,
    roi_weight: float = 3.0,
    max_clusters: int = 180,
) -> tuple[np.ndarray, np.ndarray]:
    """Compress downsampled image pixels into weighted CIELAB clusters for fast sub-second optimization."""
    gw, gh = max(16, int(sample_grid[0])), max(16, int(sample_grid[1]))
    im_s = image.convert("RGB").resize((gw, gh), Image.Resampling.LANCZOS)
    arr = np.asarray(im_s, dtype=np.float64) / 255.0
    weights = np.ones((gh, gw), dtype=np.float64)
    if roi_mask is not None:
        m_pil = Image.fromarray(roi_mask.astype(np.uint8) * 255).resize((gw, gh), Image.Resampling.NEAREST)
        m_arr = np.asarray(m_pil) > 127
        weights = np.where(m_arr, float(roi_weight), 1.0)

    rgb_flat = arr.reshape(-1, 3)
    w_flat = weights.ravel()
    # Deterministic 5-bit uniform RGB bin quantization (step=16 -> <= 32768 buckets -> keep top weights)
    q = np.clip((rgb_flat * 16.0).astype(np.int64), 0, 15)
    keys = (q[:, 0] << 8) | (q[:, 1] << 4) | q[:, 2]
    buckets: dict[int, list[int]] = defaultdict(list)
    for idx_px, k in enumerate(keys.tolist()):
        buckets[k].append(idx_px)

    cluster_rgb: list[np.ndarray] = []
    cluster_w: list[float] = []
    for idxs in buckets.values():
        idx_arr = np.asarray(idxs, dtype=np.int64)
        ws = w_flat[idx_arr]
        w_sum = float(np.sum(ws))
        if w_sum <= 0.0:
            continue
        mean_rgb = np.sum(rgb_flat[idx_arr] * ws[:, None], axis=0) / w_sum
        cluster_rgb.append(mean_rgb)
        cluster_w.append(w_sum)

    order = np.argsort(np.asarray(cluster_w))[::-1][:max_clusters]
    sel_rgb = np.asarray([cluster_rgb[int(i)] for i in order], dtype=np.float64)
    sel_w = np.asarray([cluster_w[int(i)] for i in order], dtype=np.float64)
    sel_w /= max(float(np.sum(sel_w)), 1e-12)
    sel_lab = linear_rgb_to_lab(srgb_to_linear(np.clip(sel_rgb, 0.0, 1.0)))
    return sel_lab, sel_w


def _eval_subset_de(
    de_matrix: np.ndarray,
    weights: np.ndarray,
    base_idx: np.ndarray,
    top_idx: np.ndarray,
    subset_indices: set[int],
) -> tuple[float, float, np.ndarray]:
    mask = np.isin(base_idx, list(subset_indices)) & ((top_idx < 0) | np.isin(top_idx, list(subset_indices)))
    sub_de = de_matrix[:, mask]
    best_pos = np.argmin(sub_de, axis=1)
    min_de = sub_de[np.arange(len(weights)), best_pos]
    mean_de = float(np.sum(min_de * weights))
    # Weighted 95th percentile
    ord_i = np.argsort(min_de)
    cw = np.cumsum(weights[ord_i])
    p95_idx = int(np.searchsorted(cw, 0.95, side="left"))
    p95_de = float(min_de[ord_i[min(p95_idx, len(ord_i) - 1)]])
    masked_global_idx = np.where(mask)[0][best_pos]
    return mean_de, p95_de, masked_global_idx


def suggest_palette_for_image(
    image: Image.Image,
    candidate_filaments: Sequence[Filament] | None = None,
    *,
    current_filaments: Sequence[Filament] | None = None,
    max_slots: int = 8,
    fixed_core_filament: Filament | None = None,
    roi_mask: np.ndarray | None = None,
    optical_model: str = "kubelka_munk",
    layer_height_mm: float = 0.12,
    max_top_layers: int = 5,
    max_carve_mm: float | None = None,
    sample_grid: tuple[int, int] = (72, 72),
) -> dict[str, object]:
    """Select an optimal 1..8 candidate filament palette minimizing simulated image CIEDE2000."""
    target_slots = max(2, min(8, int(max_slots)))
    raw_pool = list(candidate_filaments) if candidate_filaments is not None else list(STANDARD_PLA_CANDIDATE_LIBRARY)
    if fixed_core_filament is None and current_filaments:
        fixed_core_filament = current_filaments[0]
    pool = _dedupe_candidates(raw_pool, fixed_core_filament)
    if not pool:
        raise ValueError("Candidate filament pool cannot be empty.")

    clusters_lab, weights = _quantize_weighted_lab_clusters(image, sample_grid=sample_grid, roi_mask=roi_mask)

    # Precompute full-pool KM/BL stacks ONCE cleanly without 8-filament cap
    from engine.optics.beer_lambert import linear_to_srgb, predict_stack_linear_rgb
    from engine.optics.kubelka_munk import KMFilament, predict_stack_km

    km_pool = [KMFilament.from_filament(f) for f in pool] if optical_model == "kubelka_munk" else []
    base_ids: list[int] = []
    top_ids: list[int] = []
    top_mms: list[float] = []
    lin_rgbs: list[np.ndarray] = []

    for b_i, f_b in enumerate(pool):
        base_ids.append(b_i)
        top_ids.append(-1)
        top_mms.append(0.0)
        lin_rgbs.append(f_b.linear_rgb)

    if max_top_layers > 0:
        t_levels = np.arange(1, int(max_top_layers) + 1, dtype=np.float64) * float(layer_height_mm)
        for b_i, f_b in enumerate(pool):
            for t_i, f_t in enumerate(pool):
                if t_i == b_i:
                    continue
                if optical_model == "kubelka_munk":
                    stack_lin = predict_stack_km([(km_pool[t_i], t_levels)], km_pool[b_i])
                else:
                    stack_lin = predict_stack_linear_rgb([(f_t, t_levels)], f_b)
                for t_mm, lrgb in zip(t_levels, stack_lin):
                    base_ids.append(b_i)
                    top_ids.append(t_i)
                    top_mms.append(float(t_mm))
                    lin_rgbs.append(lrgb)

    b_arr = np.asarray(base_ids, dtype=np.int64)
    t_arr = np.asarray(top_ids, dtype=np.int64)
    tm_arr = np.asarray(top_mms, dtype=np.float64)
    all_lab = linear_rgb_to_lab(np.asarray(lin_rgbs, dtype=np.float64))

    if max_carve_mm is not None:
        is_solid = t_arr < 0
        req_mm = np.where(
            is_solid & (b_arr == 0),
            0.0,
            np.where((~is_solid) & (b_arr == 0), tm_arr, np.where(is_solid, max(layer_height_mm, 0.24), tm_arr + 0.24)),
        )
        feasible_mask = req_mm <= float(max_carve_mm) + 1e-6
        b_arr = b_arr[feasible_mask]
        t_arr = t_arr[feasible_mask]
        tm_arr = tm_arr[feasible_mask]
        all_lab = all_lab[feasible_mask]

    de_matrix = delta_e_2000(clusters_lab[:, None, :], all_lab[None, :, :])

    chosen: set[int] = {0}  # Always keep Slot 1 structural core (fixed_core)
    best_mean, best_p95, best_states = _eval_subset_de(de_matrix, weights, b_arr, t_arr, chosen)

    # Greedy forward addition up to target_slots
    while len(chosen) < min(target_slots, len(pool)):
        cand_best_i: int | None = None
        cand_best_de = float("inf")
        for c_i in range(1, len(pool)):
            if c_i in chosen:
                continue
            m_de, _, _ = _eval_subset_de(de_matrix, weights, b_arr, t_arr, chosen | {c_i})
            if m_de < cand_best_de:
                cand_best_de = m_de
                cand_best_i = c_i
        if cand_best_i is None:
            break
        chosen.add(cand_best_i)
        best_mean, best_p95, best_states = _eval_subset_de(de_matrix, weights, b_arr, t_arr, chosen)

    # 1-swap coordinate refinement until convergence
    for _ in range(16):
        improved = False
        cur_list = sorted(c for c in chosen if c != 0)
        rem_list = [i for i in range(1, len(pool)) if i not in chosen]
        for out_i in cur_list:
            for in_i in rem_list:
                trial = (chosen - {out_i}) | {in_i}
                m_de, p_de, st_idx = _eval_subset_de(de_matrix, weights, b_arr, t_arr, trial)
                if m_de < best_mean - 1e-4:
                    chosen = trial
                    best_mean, best_p95, best_states = m_de, p_de, st_idx
                    improved = True
                    break
            if improved:
                break
        if not improved:
            break

    # Order slots nicely: Core F0 first, then White (if chosen) / highest usage weight
    usage_by_pool: dict[int, float] = defaultdict(float)
    for cl_i, st in enumerate(best_states.tolist()):
        w_cl = float(weights[cl_i])
        usage_by_pool[int(b_arr[st])] += w_cl
        if int(t_arr[st]) >= 0:
            usage_by_pool[int(t_arr[st])] += w_cl
    ordered_pool_ids = [0] + sorted((c for c in chosen if c != 0), key=lambda idx: -usage_by_pool.get(idx, 0.0))
    suggested_fils = [pool[i] for i in ordered_pool_ids]
    tot_use = max(sum(usage_by_pool.get(i, 0.0) for i in ordered_pool_ids), 1e-9)
    usage_pct = {
        pool[i].name: round(100.0 * usage_by_pool.get(i, 0.0) / tot_use, 2) for i in ordered_pool_ids
    }

    current_metrics = None
    if current_filaments:
        cur_gamut = build_multifilament_gamut(
            list(current_filaments)[:8],
            model=optical_model,
            layer_height_mm=layer_height_mm,
            max_top_layers=max_top_layers,
        )
        cur_lab = cur_gamut.lab
        if max_carve_mm is not None:
            req_c = compute_state_required_carve_mm(cur_gamut)
            cur_lab = cur_lab[req_c <= float(max_carve_mm) + 1e-6]
        de_cur = np.min(delta_e_2000(clusters_lab[:, None, :], cur_lab[None, :, :]), axis=1)
        ord_c = np.argsort(de_cur)
        cw_c = np.cumsum(weights[ord_c])
        p95_c_i = int(np.searchsorted(cw_c, 0.95, side="left"))
        current_metrics = {
            "mean_delta_e_2000": round(float(np.sum(de_cur * weights)), 4),
            "p95_delta_e_2000": round(float(de_cur[ord_c[min(p95_c_i, len(ord_c) - 1)]]), 4),
        }

    sugg_metrics = {
        "mean_delta_e_2000": round(best_mean, 4),
        "p95_delta_e_2000": round(best_p95, 4),
    }
    improvement = (
        round(float(current_metrics["mean_delta_e_2000"]) - float(sugg_metrics["mean_delta_e_2000"]), 4)
        if current_metrics is not None
        else None
    )

    return {
        "suggested_filaments": suggested_fils,
        "suggested_specs": [
            {"slot": i + 1, "name": f.name, "rgb": list(f.rgb), "td_mm": float(f.td_mm)}
            for i, f in enumerate(suggested_fils)
        ],
        "suggested_metrics_simulated": sugg_metrics,
        "current_metrics_simulated": current_metrics,
        "delta_e_improvement": improvement,
        "filament_usage_pct": usage_pct,
        "calibration_source": "simulated_literature_prior_not_measured",
        "user_confirmation_required": True,
        "candidate_pool_size": len(pool),
    }
