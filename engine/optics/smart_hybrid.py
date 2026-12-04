"""Phase 7 P1 — SMART HYBRID Optimizer, Exact Cross-Section Layer Z Cost Model & Non-Dominated Pareto Benchmark.

Key guarantees (review P7-R4 #6098909942):
- Layer swap/waste/time costs MUST use exact planar cross-sections (manifold3d.Manifold.slice(z_k))
  on actual Z print slices, NEVER global slot Z-min/Z-max bounding boxes or naive set-difference counts.
- Toolchange count is estimated via sequential intra-layer + inter-layer transitions with 1-layer lookahead.
- Pareto non-dominance is verified explicitly over evaluated post-clamp solutions (never assumes monotonicity).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
import math
from pathlib import Path
import sys
from typing import Any

import manifold3d as m3d
import numpy as np
from PIL import Image
import trimesh

from engine.optics.beer_lambert import Filament, linear_rgb_to_lab, srgb_to_linear
from engine.optics.metrics import delta_e_2000
from engine.optics.multifilament import MultiFilamentGamut, match_image_to_gamut


@dataclass(frozen=True)
class SmartHybridConfig:
    """Parameterized SMART HYBRID optimization profile."""

    name: str
    bg_max_top_layers: int = 2
    bg_swap_penalty_de: float = 1.8
    layer_prune_de_budget: float = 2.2
    bg_max_active_slots: int = 4
    roi_dither_de: float = 3.5
    bg_direct_only: bool = False


SMART_HYBRID_CANDIDATES: dict[str, SmartHybridConfig] = {
    "P0_BASELINE": SmartHybridConfig(
        name="P0_BASELINE",
        bg_max_top_layers=8,
        bg_swap_penalty_de=0.0,
        layer_prune_de_budget=0.0,
        bg_max_active_slots=8,
        roi_dither_de=3.5,
        bg_direct_only=False,
    ),
    "SMART_QUALITY": SmartHybridConfig(
        name="SMART_QUALITY",
        bg_max_top_layers=2,
        bg_swap_penalty_de=1.2,
        layer_prune_de_budget=1.2,
        bg_max_active_slots=5,
        roi_dither_de=3.5,
        bg_direct_only=False,
    ),
    "SMART_BALANCED": SmartHybridConfig(
        name="SMART_BALANCED",
        bg_max_top_layers=1,
        bg_swap_penalty_de=2.2,
        layer_prune_de_budget=2.5,
        bg_max_active_slots=3,
        roi_dither_de=3.5,
        bg_direct_only=False,
    ),
    "SMART_FAST": SmartHybridConfig(
        name="SMART_FAST",
        bg_max_top_layers=0,
        bg_swap_penalty_de=3.5,
        layer_prune_de_budget=4.5,
        bg_max_active_slots=2,
        roi_dither_de=3.5,
        bg_direct_only=True,
    ),
}


def _default_flush_volume_mm3() -> float:
    """Read mean off-diagonal flush volume (mm^3) from versioned Kobra 3 profile if present, else 280.0 mm^3."""
    if getattr(sys, "frozen", False) and getattr(sys, "_MEIPASS", None):
        repo_root = Path(getattr(sys, "_MEIPASS")).resolve()
    else:
        repo_root = Path(__file__).resolve().parent.parent.parent
    prof = repo_root / "profiles" / "anycubic_kobra3_dual_ace_v1" / "process_012_hybrid_v1.json"
    if prof.is_file():
        try:
            data = json.loads(prof.read_text(encoding="utf-8"))
            raw = data.get("flush_volumes_matrix")
            if isinstance(raw, list) and len(raw) >= 4:
                n = int(round(math.sqrt(len(raw))))
                if n * n == len(raw) and n > 1:
                    vals = [
                        float(raw[r * n + c])
                        for r in range(n)
                        for c in range(n)
                        if r != c
                    ]
                    if vals:
                        return float(np.mean(vals))
        except Exception:
            pass
    return 280.0


def analyze_layer_cross_sections(
    slot_manifolds_bed: dict[int, m3d.Manifold],
    layer_height_mm: float,
    *,
    min_section_area_mm2: float = 1e-3,
    flush_volume_mm3_per_swap: float | None = None,
    pla_density_g_per_cm3: float = 1.24,
    swap_cycle_s: float = 55.0,
) -> dict[str, object]:
    """Compute exact planar cross-section active slots at every print slice Z_k using Manifold.slice().

    - Samples ALL layers including any non-integer trailing partial layer via ceil().
    - NEVER relies on global min/max Z bounding boxes of materials.
    - Distinguishes flush VOLUME (mm^3) from equivalent 1.75mm filament LENGTH (mm).
    """
    lh = max(float(layer_height_mm), 0.02)
    flush_vol_mm3 = float(flush_volume_mm3_per_swap) if flush_volume_mm3_per_swap is not None else _default_flush_volume_mm3()
    fil_area_mm2 = math.pi * (1.75 / 2.0) ** 2
    flush_len_mm = flush_vol_mm3 / fil_area_mm2
    non_empty = {int(s): mf for s, mf in slot_manifolds_bed.items() if mf is not None and not mf.is_empty()}
    if not non_empty:
        return {
            "method": "exact_manifold_plane_slice",
            "section_area_threshold_mm2": float(min_section_area_mm2),
            "layer_height_mm": lh,
            "total_layers": 0,
            "multimaterial_layers": 0,
            "estimated_intra_layer_swaps": 0,
            "estimated_inter_layer_swaps": 0,
            "estimated_total_swaps": 0,
            "flush_volume_mm3_per_swap": round(flush_vol_mm3, 2),
            "flush_filament_length_mm_per_swap": round(flush_len_mm, 2),
            "pla_density_g_per_cm3": float(pla_density_g_per_cm3),
            "estimated_flush_waste_mm3": 0.0,
            "estimated_flush_waste_g": 0.0,
            "estimated_swap_time_s": 0.0,
            "active_slots_overall": [],
            "per_layer_active_slot_counts": {},
            "sample_layer_active_slots": [],
            "estimation_note": "Stima geometrica da sezioni layer Z (NON misurata fisicamente)",
        }

    z_mins: list[float] = []
    z_maxs: list[float] = []
    for mf in non_empty.values():
        bb = mf.bounding_box()  # (min_x, min_y, min_z, max_x, max_y, max_z)
        z_mins.append(float(bb[2]))
        z_maxs.append(float(bb[5]))
    z_lo = min(z_mins)
    z_hi = max(z_maxs)
    span_z = max(z_hi - z_lo, 0.0)
    n_layers = max(1, int(math.ceil((span_z - 1e-6) / lh)) if span_z > 1e-5 else 1)

    layer_slots: list[list[int]] = []
    slot_bboxes = {s: mf.bounding_box() for s, mf in non_empty.items()}
    for k in range(n_layers):
        z_bot_k = z_lo + k * lh
        z_top_k = min(z_lo + (k + 1) * lh, z_hi)
        zk = 0.5 * (z_bot_k + z_top_k) if z_top_k > z_bot_k else min(z_bot_k, z_hi)
        active_k: list[int] = []
        for s in sorted(non_empty):
            bb = slot_bboxes[s]
            if zk < float(bb[2]) - 1e-6 or zk > float(bb[5]) + 1e-6:
                continue
            cs = non_empty[s].slice(zk)
            if not cs.is_empty() and float(cs.area()) > min_section_area_mm2:
                active_k.append(s)
        if active_k:
            layer_slots.append(active_k)

    # Sequential slice-by-slice tool transition estimator with 1-layer lookahead
    intra_swaps = 0
    inter_swaps = 0
    cur_tool: int | None = None
    active_overall: set[int] = set()
    hist: dict[str, int] = {}

    for k, s_k in enumerate(layer_slots):
        active_overall.update(s_k)
        c_key = str(len(s_k))
        hist[c_key] = hist.get(c_key, 0) + 1

        next_set = set(layer_slots[k + 1]) if (k + 1) < len(layer_slots) else set()
        if cur_tool is None:
            intra_swaps += max(0, len(s_k) - 1)
            shared = [s for s in s_k if s in next_set]
            cur_tool = shared[-1] if shared else s_k[-1]
            continue

        if cur_tool in s_k:
            rem = [s for s in s_k if s != cur_tool]
            intra_swaps += len(rem)
            if rem:
                shared_rem = [s for s in rem if s in next_set]
                cur_tool = shared_rem[-1] if shared_rem else rem[-1]
        else:
            inter_swaps += 1
            if len(s_k) == 1:
                cur_tool = s_k[0]
            else:
                shared = [s for s in s_k if s in next_set]
                non_shared = [s for s in s_k if s not in next_set]
                order_k = non_shared + shared if non_shared else list(s_k)
                cur_tool = order_k[-1]
                intra_swaps += len(s_k) - 1

    total_swaps = intra_swaps + inter_swaps
    total_flush_mm3 = round(total_swaps * flush_vol_mm3, 2)
    flush_g = round(total_flush_mm3 * (float(pla_density_g_per_cm3) / 1000.0), 2)
    swap_time_s = round(total_swaps * float(swap_cycle_s), 1)
    multimaterial_layers = sum(1 for s_k in layer_slots if len(s_k) > 1)

    return {
        "method": "exact_manifold_plane_slice",
        "section_area_threshold_mm2": float(min_section_area_mm2),
        "layer_height_mm": lh,
        "z_range_mm": [round(z_lo, 4), round(z_hi, 4)],
        "total_layers": len(layer_slots),
        "multimaterial_layers": multimaterial_layers,
        "estimated_intra_layer_swaps": intra_swaps,
        "estimated_inter_layer_swaps": inter_swaps,
        "estimated_total_swaps": total_swaps,
        "flush_volume_mm3_per_swap": round(flush_vol_mm3, 2),
        "flush_filament_length_mm_per_swap": round(flush_len_mm, 2),
        "pla_density_g_per_cm3": float(pla_density_g_per_cm3),
        "estimated_flush_waste_mm3": total_flush_mm3,
        "estimated_flush_waste_g": flush_g,
        "estimated_swap_time_s": swap_time_s,
        "active_slots_overall": sorted(active_overall),
        "per_layer_active_slot_counts": hist,
        "sample_layer_active_slots": [
            {"layer_index": idx, "slots": s_k}
            for idx, s_k in enumerate(layer_slots[:12])
        ],
        "estimation_note": "Stima geometrica da sezioni layer Z (NON misurata fisicamente)",
    }


def _state_uses_only_slots(gamut: MultiFilamentGamut, allowed_slots: set[int]) -> np.ndarray:
    """Boolean mask (M,) of gamut states whose base and top filament indices both belong to allowed_slots."""
    b_ok = np.isin(gamut.base_idx, list(allowed_slots))
    t_ok = (gamut.top_idx < 0) | np.isin(gamut.top_idx, list(allowed_slots))
    return b_ok & t_ok


def optimize_smart_hybrid_states(
    target_cell: np.ndarray,
    gamut: MultiFilamentGamut,
    paint_cells: np.ndarray,
    cell_z_bed_mm: np.ndarray,
    layer_height_mm: float,
    *,
    roi_mask_cells: np.ndarray | None = None,
    roi_defined: bool = False,
    config: SmartHybridConfig | None = None,
    structural_idx: int = 0,
    compute_backend: str = "gpu_auto",
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    """Optimize filament states with explicit ROI protection & per-Z-layer background slot pruning."""
    cfg = config or SMART_HYBRID_CANDIDATES["SMART_BALANCED"]
    ch, cw, _ = target_cell.shape

    full_state, full_sim = match_image_to_gamut(
        target_cell,
        gamut,
        top_k_ciede2000=8,
        selective_dither_de_threshold=cfg.roi_dither_de,
        compute_backend=compute_backend,
    )

    if cfg.name == "P0_BASELINE" or (cfg.layer_prune_de_budget <= 0.0 and cfg.bg_swap_penalty_de <= 0.0 and not cfg.bg_direct_only):
        return full_state, full_sim, {
            "config_name": cfg.name,
            "roi_defined": bool(roi_defined),
            "pruned_bg_layer_slots": 0,
            "reassigned_bg_cells": 0,
        }

    if roi_defined and roi_mask_cells is not None:
        roi = roi_mask_cells.astype(bool) & paint_cells
    else:
        if (not cfg.bg_direct_only) and float(cfg.bg_swap_penalty_de) <= 1.25:
            # When NO explicit ROI is defined and user chose a quality-preserving profile (SMART_QUALITY),
            # never degrade 100% of the artwork by treating the whole surface as low-priority background.
            return full_state, full_sim, {
                "config_name": cfg.name,
                "optimization_method": "heuristic_surface_z_bucket_pruning",
                "roi_defined": False,
                "roi_mode_note": "no_roi_defined_preserving_full_surface_quality",
                "bg_cells": 0,
                "roi_cells": int(paint_cells.sum()),
                "pruned_bg_layer_slots": 0,
                "reassigned_bg_cells": 0,
                "top_bg_slots": [],
            }
        roi = np.zeros((ch, cw), dtype=bool)
    bg_cells = paint_cells & (~roi)

    if not np.any(bg_cells):
        return full_state, full_sim, {
            "config_name": cfg.name,
            "roi_defined": bool(roi_defined),
            "pruned_bg_layer_slots": 0,
            "reassigned_bg_cells": 0,
        }

    # Candidate background states (direct solid only or bounded top layers)
    layer_counts = np.round(gamut.top_mm / max(gamut.layer_height_mm, 1e-6)).astype(int)
    if cfg.bg_direct_only or cfg.bg_max_top_layers <= 0:
        bg_allowed = gamut.top_idx < 0
    else:
        bg_allowed = (gamut.top_idx < 0) | (layer_counts <= int(cfg.bg_max_top_layers))

    # Restrict global active filaments in background to top-N most frequent + structural core
    bg_flat = bg_cells.ravel()
    bg_target_lab = linear_rgb_to_lab(srgb_to_linear(np.clip(target_cell.reshape(-1, 3)[bg_flat], 0.0, 1.0)))
    allowed_ids = np.where(bg_allowed)[0]
    de00_bg = delta_e_2000(bg_target_lab[:, None, :], gamut.lab[allowed_ids][None, :, :])
    penalty = np.where(gamut.top_idx[allowed_ids] >= 0, cfg.bg_swap_penalty_de, 0.0)
    raw_choice = allowed_ids[np.argmin(de00_bg + penalty[None, :], axis=1)]

    # Count frequency of filament indices used in raw_choice
    fil_counts: dict[int, int] = {}
    for st in raw_choice:
        b_i = int(gamut.base_idx[st])
        t_i = int(gamut.top_idx[st])
        fil_counts[b_i] = fil_counts.get(b_i, 0) + 1
        if t_i >= 0:
            fil_counts[t_i] = fil_counts.get(t_i, 0) + 1
    top_bg_slots = {structural_idx}
    for f_i, _ in sorted(fil_counts.items(), key=lambda kv: -kv[1]):
        if len(top_bg_slots) >= max(1, int(cfg.bg_max_active_slots)):
            break
        top_bg_slots.add(f_i)

    # Also allow slots already present on each Z layer in ROI (no extra layer swap cost if background shares ROI slot!)
    state_grid = full_state.copy()
    z_valid = cell_z_bed_mm[paint_cells]
    z_lo = float(np.min(z_valid)) if len(z_valid) > 0 else 0.0
    lh = max(float(layer_height_mm), 0.02)
    cell_layer = np.floor((cell_z_bed_mm - z_lo) / lh).astype(np.int64)

    target_lab_grid = linear_rgb_to_lab(srgb_to_linear(np.clip(target_cell, 0.0, 1.0)))
    reassigned_count = 0
    pruned_slots_count = 0

    for k in np.unique(cell_layer[bg_cells]):
        layer_roi_mask = roi & (cell_layer == k)
        layer_bg_mask = bg_cells & (cell_layer == k)
        if not np.any(layer_bg_mask):
            continue

        roi_layer_slots = {structural_idx}
        if np.any(layer_roi_mask):
            for st in state_grid[layer_roi_mask]:
                roi_layer_slots.add(int(gamut.base_idx[st]))
                if int(gamut.top_idx[st]) >= 0:
                    roi_layer_slots.add(int(gamut.top_idx[st]))

        cand_slots_k = top_bg_slots | roi_layer_slots
        layer_allowed = bg_allowed & _state_uses_only_slots(gamut, cand_slots_k)
        if not np.any(layer_allowed):
            layer_allowed = gamut.top_idx < 0
        cand_ids_k = np.where(layer_allowed)[0]

        bg_lab_k = target_lab_grid[layer_bg_mask]
        de_k = delta_e_2000(bg_lab_k[:, None, :], gamut.lab[cand_ids_k][None, :, :])
        pen_k = np.where(gamut.top_idx[cand_ids_k] >= 0, cfg.bg_swap_penalty_de, 0.0)
        # Encourage reusing ROI slots already active on this layer
        uses_only_roi_k = _state_uses_only_slots(gamut, roi_layer_slots)[cand_ids_k]
        pen_k = np.where(uses_only_roi_k, 0.0, pen_k + 0.5 * cfg.bg_swap_penalty_de)
        best_idx = np.argmin(de_k + pen_k[None, :], axis=1)
        chosen_k = cand_ids_k[best_idx]
        cur_de_k = de_k[np.arange(len(bg_lab_k)), best_idx]

        # Iterative layer-slot pruning while keeping mean DeltaE increase within layer_prune_de_budget
        cur_slots_k = set(roi_layer_slots)
        bg_only_slots_k: set[int] = set()
        for st in chosen_k:
            for f_i in (int(gamut.base_idx[st]), int(gamut.top_idx[st])):
                if f_i >= 0:
                    cur_slots_k.add(f_i)
                    if f_i not in roi_layer_slots:
                        bg_only_slots_k.add(f_i)

        while bg_only_slots_k and cfg.layer_prune_de_budget > 0.0:
            best_drop: int | None = None
            best_drop_cost = float("inf")
            best_drop_states: np.ndarray | None = None
            best_drop_de: np.ndarray | None = None
            for s_drop in sorted(bg_only_slots_k):
                rem_slots = cur_slots_k - {s_drop}
                rem_mask = layer_allowed & _state_uses_only_slots(gamut, rem_slots)
                rem_ids = np.where(rem_mask)[0]
                if len(rem_ids) == 0:
                    continue
                de_rem = delta_e_2000(bg_lab_k[:, None, :], gamut.lab[rem_ids][None, :, :])
                b_pos = np.argmin(de_rem, axis=1)
                de_after = de_rem[np.arange(len(bg_lab_k)), b_pos]
                delta_mean = float(np.mean(de_after - cur_de_k))
                if delta_mean <= cfg.layer_prune_de_budget and delta_mean < best_drop_cost:
                    best_drop_cost = delta_mean
                    best_drop = s_drop
                    best_drop_states = rem_ids[b_pos]
                    best_drop_de = de_after
            if best_drop is None or best_drop_states is None or best_drop_de is None:
                break
            cur_slots_k.remove(best_drop)
            bg_only_slots_k.remove(best_drop)
            chosen_k = best_drop_states
            cur_de_k = best_drop_de
            pruned_slots_count += 1

        reassigned_count += int(np.sum(chosen_k != state_grid[layer_bg_mask]))
        state_grid[layer_bg_mask] = chosen_k

    sim_grid = gamut.srgb[state_grid]
    return state_grid, sim_grid, {
        "config_name": cfg.name,
        "optimization_method": "heuristic_surface_z_bucket_pruning",
        "optimization_honesty_note": "Euristico pre-booleano su bucket Z di superficie; il costo per sezioni piane esatte e' calcolato a posteriori sui solidi finali (stima, non ottimizzazione globale esatta).",
        "roi_defined": bool(roi_defined),
        "bg_cells": int(bg_cells.sum()),
        "roi_cells": int(roi.sum()),
        "pruned_bg_layer_slots": pruned_slots_count,
        "reassigned_bg_cells": reassigned_count,
        "top_bg_slots": sorted(top_bg_slots),
    }


def extract_pareto_nondominated(
    candidates: list[dict[str, Any]],
    objective_keys: tuple[str, ...] = ("roi_or_global_delta_e", "global_delta_e", "estimated_total_swaps"),
) -> list[dict[str, Any]]:
    """Mark every candidate explicitly with Pareto non-dominance (never assuming heuristic monotonicity).

    All ``objective_keys`` are treated as MINIMIZATION objectives.
    """
    out = [dict(c) for c in candidates]
    valid_idxs = [
        i for i, c in enumerate(out)
        if c.get("gate_passed", True) and all(c.get(k) is not None for k in objective_keys)
    ]
    for i, c in enumerate(out):
        if i not in valid_idxs:
            c["is_pareto_nondominated"] = False
            c["dominated_by"] = ["INVALID_OR_GATE_FAILED"]
            continue
        dom_by: list[str] = []
        vi = [float(c[k]) for k in objective_keys]
        for j in valid_idxs:
            if j == i:
                continue
            vj = [float(out[j][k]) for k in objective_keys]
            if all(b <= a + 1e-9 for a, b in zip(vi, vj)) and any(b < a - 1e-9 for a, b in zip(vi, vj)):
                dom_by.append(str(out[j].get("name", f"cand_{j}")))
        c["is_pareto_nondominated"] = len(dom_by) == 0
        c["dominated_by"] = dom_by
    return out


def run_smart_hybrid_pareto_benchmark(
    original_mesh: trimesh.Trimesh,
    image: Image.Image,
    filaments: list[Filament],
    *,
    paint_mask: Any,
    protected_mask: Any,
    roi_regions: list[Any] | None = None,
    roi_coord_space: str = "image",
    image_transform: tuple[tuple[float, float], float, float] | None = None,
    layer_height_mm: float = 0.12,
    nx: int = 72,
    ny: int = 56,
    orig_manifold: m3d.Manifold | None = None,
    candidates: list[SmartHybridConfig] | None = None,
    roi_mask_nodes: np.ndarray | None = None,
    roi_summary_override: dict[str, object] | None = None,
) -> dict[str, object]:
    """Compare P0_BASELINE and SMART HYBRID profiles on identical CAD/artwork/palette/layer/orientation."""
    from engine.geometry.nondestructive_engine import apply_nondestructive_surface_painting

    cands = candidates or [
        SMART_HYBRID_CANDIDATES["P0_BASELINE"],
        SMART_HYBRID_CANDIDATES["SMART_QUALITY"],
        SMART_HYBRID_CANDIDATES["SMART_BALANCED"],
        SMART_HYBRID_CANDIDATES["SMART_FAST"],
    ]
    results_rows: list[dict[str, Any]] = []
    for cfg in cands:
        mode = "hybrid" if cfg.name == "P0_BASELINE" else "smart_hybrid"
        res = apply_nondestructive_surface_painting(
            original_mesh,
            image,
            filaments,
            paint_mask=paint_mask,
            protected_mask=protected_mask,
            optical_model="kubelka_munk",
            matching_mode=mode,
            layer_height_mm=layer_height_mm,
            max_top_layers=5,
            selective_dither_de=cfg.roi_dither_de,
            nx=nx,
            ny=ny,
            roi_mask_nodes=roi_mask_nodes,
            roi_regions=None if roi_mask_nodes is not None else roi_regions,
            roi_coord_space=roi_coord_space,
            roi_summary_override=roi_summary_override,
            image_transform=image_transform,
            smart_hybrid_config=cfg,
            orig_manifold=orig_manifold,
        )
        pc = res.post_clamp_optics
        lc = res.layer_cost_estimate
        g_de = float(pc["global_valid_surface"]["mean_delta_e_2000"])
        roi_blk = pc.get("roi_post_clamp")
        roi_de = float(roi_blk["mean_delta_e_2000"]) if isinstance(roi_blk, dict) else g_de
        swaps = int(lc["estimated_total_swaps"])
        waste_g = float(lc["estimated_flush_waste_g"])
        swap_time_s = float(lc["estimated_swap_time_s"])
        results_rows.append({
            "name": cfg.name,
            "matching_mode": mode,
            "gate_passed": bool(res.gate_passed),
            "gate_failures": list(res.gate_failures),
            "roi_defined": bool(res.roi_summary.get("roi_defined", False)),
            "roi_or_global_delta_e": round(roi_de, 4),
            "roi_delta_e_2000": round(float(roi_blk["mean_delta_e_2000"]), 4) if isinstance(roi_blk, dict) else None,
            "global_delta_e": round(g_de, 4),
            "global_ssim": float(pc["global_valid_surface"]["ssim"]),
            "estimated_total_swaps": swaps,
            "estimated_intra_layer_swaps": int(lc["estimated_intra_layer_swaps"]),
            "estimated_inter_layer_swaps": int(lc["estimated_inter_layer_swaps"]),
            "estimated_flush_waste_g": waste_g,
            "estimated_swap_time_s": swap_time_s,
            "active_slots": list(lc["active_slots_overall"]),
            "solve_time_s": res.solve_time_s,
        })

    pareto_rows = extract_pareto_nondominated(
        results_rows,
        objective_keys=("roi_or_global_delta_e", "global_delta_e", "estimated_total_swaps"),
    )
    base = next((r for r in pareto_rows if r["name"] == "P0_BASELINE"), pareto_rows[0])
    for r in pareto_rows:
        r["delta_swaps_vs_p0"] = int(r["estimated_total_swaps"]) - int(base["estimated_total_swaps"])
        r["delta_waste_g_vs_p0"] = round(float(r["estimated_flush_waste_g"]) - float(base["estimated_flush_waste_g"]), 2)
        r["delta_roi_de_vs_p0"] = round(float(r["roi_or_global_delta_e"]) - float(base["roi_or_global_delta_e"]), 4)
        r["delta_global_de_vs_p0"] = round(float(r["global_delta_e"]) - float(base["global_delta_e"]), 4)

    return {
        "benchmark_kind": "SIMULATED_AND_ESTIMATED_POST_CLAMP",
        "calibration_source": "simulated_literature_prior_not_measured",
        "estimation_note": "Tempi/scarti stimati da sezioni layer Z esatte (NON misurati fisicamente)",
        "layer_height_mm": float(layer_height_mm),
        "grid_nx": int(nx),
        "grid_ny": int(ny),
        "roi_coord_space": roi_coord_space,
        "candidates": pareto_rows,
    }
