"""Multi-filament (up to 8 slots) optical LUT, CIEDE2000 solver, and conformal geometry engine.

Supports:
- Direct solid colors (1 filament)
- 2-material optical stacks (substrate filament + 1..N quantized layers of top filament)
- Models: Beer-Lambert double-pass, Kubelka-Munk two-flux, and Empirical LUT
- Color matching in CIELAB via vectorized cKDTree + CIEDE2000 refinement
- Selective dithering on out-of-gamut / high-DeltaE regions
- Watertight multi-material 3D conformal mesh generation (<= 8 extruders)
"""

from __future__ import annotations

from dataclasses import dataclass
import time
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
import trimesh

from engine.geometry.conformal_layers import (
    _build_cell_mask_solid,
    _cell_thickness_to_nodal,
    compute_surface_normals,
)
from engine.geometry.wavy_fixture import WavySurfaceSpec, build_solid_between_surfaces
from engine.optics.beer_lambert import (
    Filament,
    linear_rgb_to_lab,
    linear_to_srgb,
    predict_stack_linear_rgb,
    srgb_to_linear,
)
from engine.optics.kubelka_munk import KMFilament, predict_stack_km
from engine.optics.metrics import delta_e_2000, evaluate_image_metrics


def default_vice_city_8_palette() -> list[Filament]:
    """Experimental 8-filament palette for PS5 Vice City / GTA VI."""
    return [
        Filament("PLA Black", (24, 24, 26), td_mm=0.35),
        Filament("PLA White", (242, 240, 234), td_mm=2.20),
        Filament("PLA Purple", (91, 44, 142), td_mm=1.60),
        Filament("PLA Fuchsia", (216, 27, 122), td_mm=1.90),
        Filament("PLA Pink", (244, 143, 177), td_mm=2.60),
        Filament("PLA Orange", (245, 124, 0), td_mm=2.40),
        Filament("PLA Yellow", (253, 216, 53), td_mm=3.20),
        Filament("PLA Turquoise", (0, 172, 193), td_mm=2.10),
    ]


@dataclass
class MultiFilamentGamut:
    """Precomputed optical LUT of 1-filament solid + 2-filament layered combinations."""

    filaments: list[Filament]
    model: str
    layer_height_mm: float
    base_idx: np.ndarray     # (M,) int
    top_idx: np.ndarray      # (M,) int (-1 if solid base only)
    top_mm: np.ndarray       # (M,) float
    srgb: np.ndarray         # (M, 3) float in [0, 1]
    lab: np.ndarray          # (M, 3) float
    tree: cKDTree
    build_time_s: float


def build_multifilament_gamut(
    filaments: list[Filament],
    model: str = "beer_lambert",
    layer_height_mm: float = 0.08,
    max_top_layers: int = 10,
    empirical_lut: dict[tuple[int, int, int], tuple[float, float, float]] | None = None,
) -> MultiFilamentGamut:
    """Build a cached optical LUT of up to 8 filaments (solid + 2-filament stacks).

    Supports ``model`` in ``{"beer_lambert", "kubelka_munk", "empirical_lut"}``.
    """
    if not 1 <= len(filaments) <= 8:
        raise ValueError(f"SurfaceForge supports 1..8 filaments, got {len(filaments)}")

    t0 = time.perf_counter()
    km_fils = [KMFilament.from_filament(f) for f in filaments] if model == "kubelka_munk" else []

    base_ids: list[int] = []
    top_ids: list[int] = []
    top_mms: list[float] = []
    lin_rgbs: list[np.ndarray] = []

    # 1. Pure solid states (t_top = 0)
    for b_i, f_b in enumerate(filaments):
        base_ids.append(b_i)
        top_ids.append(-1)
        top_mms.append(0.0)
        lin_rgbs.append(f_b.linear_rgb)

    # 2. Two-filament translucent overlays (1 .. max_top_layers)
    if max_top_layers > 0:
        t_levels = np.arange(1, max_top_layers + 1, dtype=np.float64) * layer_height_mm
        for b_i, f_b in enumerate(filaments):
            for t_i, f_t in enumerate(filaments):
                if t_i == b_i:
                    continue
                if model == "empirical_lut" and empirical_lut is not None:
                    for k_idx, t_mm in enumerate(t_levels, 1):
                        key = (b_i, t_i, k_idx)
                        if key in empirical_lut:
                            base_ids.append(b_i)
                            top_ids.append(t_i)
                            top_mms.append(float(t_mm))
                            lin_rgbs.append(srgb_to_linear(np.asarray(empirical_lut[key], dtype=np.float64)))
                elif model == "kubelka_munk":
                    stack_lin = predict_stack_km([(km_fils[t_i], t_levels)], km_fils[b_i])
                    for t_mm, lrgb in zip(t_levels, stack_lin):
                        base_ids.append(b_i)
                        top_ids.append(t_i)
                        top_mms.append(float(t_mm))
                        lin_rgbs.append(lrgb)
                else:
                    stack_lin = predict_stack_linear_rgb([(f_t, t_levels)], f_b)
                    for t_mm, lrgb in zip(t_levels, stack_lin):
                        base_ids.append(b_i)
                        top_ids.append(t_i)
                        top_mms.append(float(t_mm))
                        lin_rgbs.append(lrgb)

    lin_arr = np.asarray(lin_rgbs, dtype=np.float64)
    srgb_arr = linear_to_srgb(lin_arr)
    lab_arr = linear_rgb_to_lab(lin_arr)
    tree = cKDTree(lab_arr)

    return MultiFilamentGamut(
        filaments=list(filaments),
        model=model,
        layer_height_mm=layer_height_mm,
        base_idx=np.asarray(base_ids, dtype=np.int64),
        top_idx=np.asarray(top_ids, dtype=np.int64),
        top_mm=np.asarray(top_mms, dtype=np.float64),
        srgb=srgb_arr,
        lab=lab_arr,
        tree=tree,
        build_time_s=round(time.perf_counter() - t0, 4),
    )


_LAST_OPTICAL_BACKEND_INFO: dict[str, object] = {
    "requested": "cpu_numpy",
    "actual_backend": "cpu_numpy",
    "fallback_triggered": False,
    "reason": "default",
}


def get_last_optical_backend_info() -> dict[str, object]:
    """Return telemetry about the actual backend used by the most recent optical gamut match."""
    return dict(_LAST_OPTICAL_BACKEND_INFO)


def match_image_to_gamut(
    target_srgb: np.ndarray,
    gamut: MultiFilamentGamut,
    top_k_ciede2000: int = 8,
    selective_dither_de_threshold: float = 0.0,
    compute_backend: str = "cpu",
) -> tuple[np.ndarray, np.ndarray]:
    """Match an (H, W, 3) sRGB image to the optical LUT using CIELAB k-NN + CIEDE2000 refinement.

    When ``compute_backend`` is ``"gpu_auto"`` or ``"gpu_force"``, uses OpenGL 4.3 Compute CIEDE2000
    above the measured workload crossover with automatic CPU fallback and honest backend telemetry.
    Returns ``(state_indices (H, W), simulated_srgb (H, W, 3))``.
    """
    global _LAST_OPTICAL_BACKEND_INFO
    h, w, _ = target_srgb.shape
    k = min(top_k_ciede2000, len(gamut.lab))
    req_b = str(compute_backend or "cpu").strip().lower()
    use_gpu_path = req_b in {"gpu_auto", "gpu_force", "gpu", "gpu_opengl_compute"}

    if use_gpu_path and selective_dither_de_threshold <= 0.0:
        from engine.compute.gpu_backend import gpu_match_srgb_to_gamut_ciede2000

        best_state, actual_be, be_info = gpu_match_srgb_to_gamut_ciede2000(
            np.clip(target_srgb, 0.0, 1.0).reshape(-1, 3),
            gamut.lab,
            top_k=k,
            requested_backend=req_b,
        )
        _LAST_OPTICAL_BACKEND_INFO = dict(be_info)
        state_grid = best_state.reshape(h, w)
        return state_grid, gamut.srgb[state_grid]

    t_lin = srgb_to_linear(np.clip(target_srgb, 0.0, 1.0))
    t_lab = linear_rgb_to_lab(t_lin).reshape(-1, 3)

    if use_gpu_path:
        from engine.compute.gpu_backend import gpu_match_lab_to_gamut, resolve_compute_backend

        decision = resolve_compute_backend(req_b, workload_ops=len(t_lab) * len(gamut.lab))
        if decision["backend"] == "gpu_opengl_compute":
            cand_idx, actual_be, gpu_info = gpu_match_lab_to_gamut(t_lab, gamut.lab, top_k=k, prefer_gpu=True)
            _LAST_OPTICAL_BACKEND_INFO = {**decision, "actual_backend": actual_be, **gpu_info}
        else:
            _, cand_idx = gamut.tree.query(t_lab, k=k, workers=-1)
            if k == 1:
                cand_idx = cand_idx[:, None]
            _LAST_OPTICAL_BACKEND_INFO = dict(decision)
    else:
        _, cand_idx = gamut.tree.query(t_lab, k=k, workers=-1)
        if k == 1:
            cand_idx = cand_idx[:, None]
        _LAST_OPTICAL_BACKEND_INFO = {
            "requested": req_b,
            "actual_backend": "cpu_numpy",
            "fallback_triggered": False,
            "reason": "Selezionato manualmente CPU NumPy",
        }

    # Refine with exact CIEDE2000 across top-K candidates in bounded chunks to avoid large RAM spikes
    n_px = len(t_lab)
    chunk_px = 65536
    best_state = np.empty(n_px, dtype=np.int64)
    best_de = np.empty(n_px, dtype=np.float64)
    second_state = np.empty(n_px, dtype=np.int64) if (selective_dither_de_threshold > 0.0 and k >= 2) else None
    for s0 in range(0, n_px, chunk_px):
        s1 = min(n_px, s0 + chunk_px)
        c_chunk = cand_idx[s0:s1]
        cand_lab = gamut.lab[c_chunk]  # (C, K, 3)
        de00 = delta_e_2000(t_lab[s0:s1, None, :], cand_lab)  # (C, K)
        order = np.argsort(de00, axis=1)
        rows = np.arange(s1 - s0)
        best_pos = order[:, 0]
        best_state[s0:s1] = c_chunk[rows, best_pos]
        best_de[s0:s1] = de00[rows, best_pos]
        if second_state is not None:
            second_state[s0:s1] = c_chunk[rows, order[:, 1]]

    if second_state is not None:
        # Compute projection blend weight alpha along Lab segment [best, second]
        lab_a = gamut.lab[best_state]
        lab_b = gamut.lab[second_state]
        ab = lab_b - lab_a
        ab_norm2 = np.sum(ab * ab, axis=-1)
        alpha = np.where(
            ab_norm2 > 1e-6,
            np.clip(np.sum((t_lab - lab_a) * ab, axis=-1) / np.maximum(ab_norm2, 1e-6), 0.0, 1.0),
            0.0,
        )
        bayer = (
            np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]], dtype=np.float64) + 0.5
        ) / 16.0
        thr = np.tile(bayer, (h // 4 + 1, w // 4 + 1))[:h, :w].ravel()
        use_dither = (best_de > selective_dither_de_threshold) & (alpha > thr)
        best_state = np.where(use_dither, second_state, best_state)

    state_grid = best_state.reshape(h, w)
    sim_srgb = gamut.srgb[state_grid]
    return state_grid, sim_srgb


@dataclass
class MultiColorResult:
    """Result bundle from 1..8 filament conformal surface painting."""

    model: str
    meshes: dict[str, tuple[trimesh.Trimesh, int]]  # name -> (mesh, 0-based filament_idx)
    simulated_srgb: np.ndarray
    target_srgb: np.ndarray
    metrics: dict[str, float]
    max_outer_deviation_mm: float
    used_filament_indices: list[int]
    solve_time_s: float


def run_multicolor_hybrid_conformal(
    spec: WavySurfaceSpec,
    image: Image.Image,
    filaments: list[Filament],
    model: str = "beer_lambert",
    layer_height_mm: float = 0.08,
    max_top_layers: int = 10,
    min_base_mm: float = 1.0,
    structural_filament_idx: int = 0,
    selective_dither_de: float = 4.0,
) -> MultiColorResult:
    """Apply 1..8 filament hybrid optical stratification onto a curved surface spec.

    Every cell ``(j, i)`` selects either a pure solid filament ``b`` (exposed on outer
    surface from ``z_base_top`` to ``z_top``) or an optical stack ``b`` beneath
    ``t_z`` mm of translucent top filament ``t`` (from ``z_int`` to ``z_top``).
    All generated solids are non-overlapping, watertight, 2-manifold, and mapped
    to <= 8 extruder slots.
    """
    t0 = time.perf_counter()
    gamut = build_multifilament_gamut(
        filaments=filaments,
        model=model,
        layer_height_mm=layer_height_mm,
        max_top_layers=max_top_layers,
    )

    x_grid, y_grid = spec.grid_xy()
    z_top = spec.eval_z_top(x_grid, y_grid)
    z_bot = spec.eval_z_bottom(x_grid, y_grid)

    rgb_img = image.convert("RGB").resize((spec.nx, spec.ny), Image.Resampling.BILINEAR)
    target_nodal = np.flipud(np.asarray(rgb_img, dtype=np.float64) / 255.0)
    target_cell = 0.25 * (
        target_nodal[:-1, :-1]
        + target_nodal[:-1, 1:]
        + target_nodal[1:, :-1]
        + target_nodal[1:, 1:]
    )

    state_cell, sim_cell = match_image_to_gamut(
        target_cell,
        gamut,
        top_k_ciede2000=8,
        selective_dither_de_threshold=selective_dither_de,
    )

    b_cell = gamut.base_idx[state_cell]
    t_cell = gamut.top_idx[state_cell]
    mm_cell = gamut.top_mm[state_cell]

    normals = compute_surface_normals(x_grid, y_grid, z_top)
    nz_nodal = np.clip(normals[..., 2], 0.40, 1.0)
    nz_cell = 0.25 * (nz_nodal[:-1, :-1] + nz_nodal[:-1, 1:] + nz_nodal[1:, :-1] + nz_nodal[1:, 1:])

    max_shell_tz = float(min(max_top_layers * layer_height_mm / 0.40, float(np.min(z_top - z_bot)) - min_base_mm))
    max_shell_tz = max(max_shell_tz, layer_height_mm + 0.16)
    z_base_top = z_top - max_shell_tz

    meshes: dict[str, tuple[trimesh.Trimesh, int]] = {}
    meshes[f"Core_F{structural_filament_idx}"] = (
        build_solid_between_surfaces(x_grid, y_grid, z_base_top, z_bot),
        structural_filament_idx,
    )

    used_fils = {structural_filament_idx}

    # Build consolidated watertight surface meshes grouped by top filament (<= 8 parts)
    surface_fil = np.where(t_cell >= 0, t_cell, b_cell)
    t_z_surface = np.where(
        t_cell >= 0,
        np.clip(mm_cell / nz_cell, layer_height_mm, max_shell_tz - 0.16),
        max_shell_tz,
    )
    for f_idx in range(len(filaments)):
        surf_mask = surface_fil == f_idx
        if not np.any(surf_mask):
            continue
        t_z_nodal = np.minimum(_cell_thickness_to_nodal(t_z_surface, surf_mask, layer_height_mm), max_shell_tz)
        z_bot_surf = z_top - t_z_nodal
        m_surf = _build_cell_mask_solid(x_grid, y_grid, z_top, z_bot_surf, surf_mask)
        meshes[f"Surface_F{f_idx}"] = (m_surf, f_idx)
        used_fils.add(f_idx)

    # Build consolidated watertight substrate meshes grouped by base filament where top overlay exists (<= 8 parts)
    for b_idx in range(len(filaments)):
        sub_mask = (t_cell >= 0) & (b_cell == b_idx)
        if not np.any(sub_mask):
            continue
        t_z_nodal = np.minimum(_cell_thickness_to_nodal(t_z_surface, sub_mask, layer_height_mm), max_shell_tz - 0.16)
        z_int_sub = z_top - t_z_nodal
        m_sub = _build_cell_mask_solid(x_grid, y_grid, z_int_sub, z_base_top, sub_mask)
        meshes[f"Sub_F{b_idx}"] = (m_sub, b_idx)
        used_fils.add(b_idx)

    # Evaluate outer surface deviation
    outer_dev = 0.0
    for mname, (mesh, _) in meshes.items():
        if mname.startswith("Surface_") and len(mesh.vertices) > 0:
            tv = mesh.vertices[0::2]
            z_exp = spec.eval_z_top(tv[:, 0], tv[:, 1])
            outer_dev = max(outer_dev, float(np.max(np.abs(tv[:, 2] - z_exp))))

    sim_nodal = np.zeros_like(target_nodal)
    sim_nodal[:-1, :-1] = sim_cell
    sim_nodal[-1, :-1] = sim_cell[-1, :]
    sim_nodal[:-1, -1] = sim_cell[:, -1]
    sim_nodal[-1, -1] = sim_cell[-1, -1]

    metrics = evaluate_image_metrics(target_nodal, sim_nodal, blur_sigma_px=1.5)
    solve_s = round(time.perf_counter() - t0, 4)

    return MultiColorResult(
        model=model,
        meshes=meshes,
        simulated_srgb=sim_nodal,
        target_srgb=target_nodal,
        metrics={k: round(v, 4) for k, v in metrics.items()},
        max_outer_deviation_mm=round(outer_dev, 6),
        used_filament_indices=sorted(used_fils),
        solve_time_s=solve_s,
    )


def match_image_adaptive_swap_budget(
    target_srgb: np.ndarray,
    gamut: MultiFilamentGamut,
    *,
    roi_mask: np.ndarray | None = None,
    top_k_ciede2000: int = 8,
    roi_dither_de_threshold: float = 4.0,
    bg_dither_de_threshold: float = 0.0,
    bg_max_top_layers: int = 3,
    bg_swap_budget_penalty: float = 2.2,
    max_bg_active_states: int = 24,
    compute_backend: str = "cpu",
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    """Adaptive hybrid color matcher (Strategy D): protects facial/subject ROI at full precision
    while aggressively pruning rare optical states outside the ROI to reduce filament swaps.

    Returns ``(state_grid (H, W), simulated_srgb (H, W, 3), debug_stats)``.
    """
    h, w, _ = target_srgb.shape
    roi = np.ones((h, w), dtype=bool) if roi_mask is None else roi_mask.astype(bool)

    t_lin = srgb_to_linear(np.clip(target_srgb, 0.0, 1.0))
    t_lab = linear_rgb_to_lab(t_lin).reshape(-1, 3)

    # Full-precision match everywhere first
    full_state, full_sim = match_image_to_gamut(
        target_srgb,
        gamut,
        top_k_ciede2000=top_k_ciede2000,
        selective_dither_de_threshold=roi_dither_de_threshold,
        compute_backend=compute_backend,
    )
    if np.all(roi):
        return full_state, full_sim, {"roi_fraction": 1.0, "unique_states_total": int(len(np.unique(full_state))), "unique_states_bg": 0}

    # Build pruned state set for background: solid base states + shallow overlays (<= bg_max_top_layers)
    # capped to the most common background states + solid anchors
    bg_flat = (~roi).ravel()
    layer_counts = np.round(gamut.top_mm / max(gamut.layer_height_mm, 1e-6)).astype(int)
    bg_allowed = (gamut.top_idx < 0) | (layer_counts <= bg_max_top_layers)
    allowed_ids = np.where(bg_allowed)[0]

    # Select top background states by frequency among non-ROI pixels, always keeping pure solid states
    bg_states_raw = full_state.ravel()[bg_flat]
    uniq, counts = np.unique(bg_states_raw, return_counts=True)
    # Keep all solid anchors + top most frequent allowed overlay states
    solid_ids = np.where(gamut.top_idx < 0)[0]
    freq_order = uniq[np.argsort(-counts)]
    kept = list(solid_ids.tolist())
    for sid in freq_order:
        if sid in allowed_ids and sid not in kept:
            kept.append(int(sid))
        if len(kept) >= max_bg_active_states + len(solid_ids):
            break
    kept_arr = np.asarray(sorted(set(kept)), dtype=np.int64)

    # Evaluate CIEDE2000 on the compact background state palette + swap complexity penalty
    bg_lab = t_lab[bg_flat]
    cand_lab = gamut.lab[kept_arr]  # (M_bg, 3)
    de00_bg = delta_e_2000(bg_lab[:, None, :], cand_lab[None, :, :])
    # Penalize multi-layer overlays mildly outside ROI so smooth/flat gradients use cleaner swaps
    state_penalty = np.where(gamut.top_idx[kept_arr] >= 0, bg_swap_budget_penalty * 0.35, 0.0)
    adj_cost = de00_bg + state_penalty[None, :]
    best_bg_pos = np.argmin(adj_cost, axis=1)
    best_bg_state = kept_arr[best_bg_pos]

    if bg_dither_de_threshold > 0.0 and len(kept_arr) >= 2:
        order = np.argsort(adj_cost, axis=1)
        s1 = kept_arr[order[:, 0]]
        s2 = kept_arr[order[:, 1]]
        de_best = de00_bg[np.arange(len(bg_lab)), order[:, 0]]
        bayer = (
            np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]], dtype=np.float64) + 0.5
        ) / 16.0
        thr_full = np.tile(bayer, (h // 4 + 1, w // 4 + 1))[:h, :w].ravel()[bg_flat]
        best_bg_state = np.where((de_best > bg_dither_de_threshold) & (thr_full < 0.35), s2, s1)

    out_flat = full_state.ravel().copy()
    out_flat[bg_flat] = best_bg_state
    state_grid = out_flat.reshape(h, w)
    sim_srgb = gamut.srgb[state_grid]

    stats = {
        "roi_fraction": round(float(np.mean(roi)), 4),
        "unique_states_total": int(len(np.unique(state_grid))),
        "unique_states_bg": int(len(np.unique(best_bg_state))),
        "unique_states_full_unpruned": int(len(np.unique(full_state))),
    }
    return state_grid, sim_srgb, stats


def match_image_direct_bg_optical_roi(
    target_srgb: np.ndarray,
    gamut: MultiFilamentGamut,
    *,
    roi_mask: np.ndarray | None = None,
    top_k_ciede2000: int = 8,
    roi_dither_de_threshold: float = 4.0,
    compute_backend: str = "cpu",
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    """Hybrid ROI + Direct-Color Background (Phase 5 Strategy D):

    Uses full Kubelka-Munk / Beer-Lambert optical stacking inside ``roi_mask`` (characters/faces)
    and collapses the background cleanly onto direct solid filament slots (top_idx < 0) so
    background gradient layers require zero translucent multi-layer transitions.
    """
    h, w, _ = target_srgb.shape
    roi = np.ones((h, w), dtype=bool) if roi_mask is None else roi_mask.astype(bool)

    full_state, _ = match_image_to_gamut(
        target_srgb,
        gamut,
        top_k_ciede2000=top_k_ciede2000,
        selective_dither_de_threshold=roi_dither_de_threshold,
        compute_backend=compute_backend,
    )
    solid_ids = np.where(gamut.top_idx < 0)[0]
    t_lin = srgb_to_linear(np.clip(target_srgb, 0.0, 1.0))
    t_lab = linear_rgb_to_lab(t_lin).reshape(-1, 3)
    bg_flat = (~roi).ravel()
    if np.any(bg_flat):
        de_bg = delta_e_2000(t_lab[bg_flat][:, None, :], gamut.lab[solid_ids][None, :, :])
        bg_states = solid_ids[np.argmin(de_bg, axis=1)]
    else:
        bg_states = np.empty(0, dtype=np.int64)

    out_flat = full_state.ravel().copy()
    if np.any(bg_flat):
        out_flat[bg_flat] = bg_states
    state_grid = out_flat.reshape(h, w)
    sim_srgb = gamut.srgb[state_grid]

    return state_grid, sim_srgb, {
        "roi_fraction": round(float(np.mean(roi)), 4),
        "unique_states_total": int(len(np.unique(state_grid))),
        "unique_states_bg": int(len(np.unique(bg_states))) if len(bg_states) else 0,
        "bg_mode": "direct_solid_only",
    }


def compute_state_required_carve_mm(
    gamut: MultiFilamentGamut,
    *,
    core_idx: int = 0,
    base_min_mm: float = 0.24,
) -> np.ndarray:
    """Return required perpendicular carve depth (mm) for each gamut optical state."""
    is_solid = gamut.top_idx < 0
    is_core_base = gamut.base_idx == int(core_idx)
    req = np.empty(len(gamut.base_idx), dtype=np.float64)
    # Solid StructuralCore_F0 requires zero carving
    m_core_solid = is_solid & is_core_base
    # Translucent overlay directly on StructuralCore_F0 only carves the overlay depth
    m_core_over = (~is_solid) & is_core_base
    # Solid non-core direct color needs >= 1 layer thickness
    m_noncore_solid = is_solid & (~is_core_base)
    # 2-layer non-core stack needs top_mm + structural substrate thickness (base_min_mm)
    m_noncore_stack = (~is_solid) & (~is_core_base)
    req[m_core_solid] = 0.0
    req[m_core_over] = np.maximum(gamut.top_mm[m_core_over], gamut.layer_height_mm)
    req[m_noncore_solid] = max(float(gamut.layer_height_mm), float(base_min_mm))
    req[m_noncore_stack] = gamut.top_mm[m_noncore_stack] + float(base_min_mm)
    return req


def apply_clamp_aware_state_selection(
    target_srgb: np.ndarray,
    state_grid: np.ndarray,
    gamut: MultiFilamentGamut,
    avail_perp_mm: np.ndarray,
    paint_cells: np.ndarray,
    *,
    core_idx: int = 0,
    base_min_mm: float = 0.24,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Re-select only infeasible cells onto the lowest-CIEDE2000 state physically fitting avail_perp_mm.

    Instead of a binary thin-wall cliff dropping all cells below ~1.09 mm onto 1-filament solids,
    preserves 1..K translucent layers wherever local structural wall budget permits.
    """
    req_mm = compute_state_required_carve_mm(gamut, core_idx=core_idx, base_min_mm=base_min_mm)
    cur_req = req_mm[state_grid]
    need_fix = np.asarray(paint_cells, dtype=bool) & (cur_req > np.asarray(avail_perp_mm, dtype=np.float64) + 1e-6)
    out_states = state_grid.copy()
    n_reselected = 0

    if np.any(need_fix):
        fix_ys, fix_xs = np.where(need_fix)
        t_fix = np.clip(target_srgb[fix_ys, fix_xs], 0.0, 1.0)
        t_lab = linear_rgb_to_lab(srgb_to_linear(t_fix))
        avail_fix = np.asarray(avail_perp_mm[fix_ys, fix_xs], dtype=np.float64)
        # Fallback mask: core solid (req=0) is ALWAYS feasible even at zero budget
        always_ok = req_mm <= 1e-9
        chunk = 4096
        chosen = np.empty(len(t_lab), dtype=np.int64)
        for s0 in range(0, len(t_lab), chunk):
            s1 = min(len(t_lab), s0 + chunk)
            de = delta_e_2000(t_lab[s0:s1, None, :], gamut.lab[None, :, :])
            feasible = (req_mm[None, :] <= avail_fix[s0:s1, None] + 1e-6) | always_ok[None, :]
            de_masked = np.where(feasible, de, 1e9)
            chosen[s0:s1] = np.argmin(de_masked, axis=1)
        out_states[fix_ys, fix_xs] = chosen
        n_reselected = int(len(chosen))

    active_states = out_states[np.asarray(paint_cells, dtype=bool)]
    is_core_solid = (gamut.base_idx[active_states] == int(core_idx)) & (gamut.top_idx[active_states] < 0)
    is_2layer = gamut.top_idx[active_states] >= 0
    is_noncore_solid = (gamut.base_idx[active_states] != int(core_idx)) & (gamut.top_idx[active_states] < 0)
    stats = {
        "reselected_clamp_aware_cells": n_reselected,
        "feasible_2layer_retained_cells": int(np.sum(is_2layer)),
        "fallback_1layer_solid_cells": int(np.sum(is_noncore_solid)),
        "core_color_0carve_cells": int(np.sum(is_core_solid)),
    }
    return out_states, gamut.srgb[out_states], stats
