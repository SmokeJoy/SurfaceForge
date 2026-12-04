"""Post-clamp optical reconstruction computed directly from final exported CAD solids.

Instead of reporting ideal pre-clamp LUT expectations, casts rays against the final partitioned
3D solids (StructuralCore_F0 + Decor_F{k}), measures true perpendicular layer stacks along the
exterior ray direction, evaluates Kubelka-Munk / Beer-Lambert reflectance using ONLY literature-prior
(or explicitly calibrated) filament parameters, and separates valid, painted, protected, and excluded
thin-wall/steep regions.
"""

from __future__ import annotations

from collections import defaultdict
import numpy as np
import trimesh

from engine.geometry.raycast_accel import SharedMeshRaycaster
from engine.optics.beer_lambert import (
    Filament,
    linear_rgb_to_lab,
    linear_to_srgb,
    predict_stack_linear_rgb,
    srgb_to_linear,
)
from engine.optics.kubelka_munk import KMFilament, predict_stack_km
from engine.optics.metrics import delta_e_2000, evaluate_image_metrics


def _ray_basis_for_mode(mode: str) -> tuple[int, int, int, float]:
    table = {
        "+Z": (0, 1, 2, -1.0),
        "-Z": (0, 1, 2, 1.0),
        "+X": (1, 2, 0, -1.0),
        "-X": (1, 2, 0, 1.0),
        "+Y": (0, 2, 1, -1.0),
        "-Y": (0, 2, 1, 1.0),
    }
    if mode not in table:
        raise ValueError(f"Unsupported ray axis mode: {mode!r}")
    return table[mode]


def _masked_color_metrics(
    target_cells: np.ndarray,
    sim_cells: np.ndarray,
    mask: np.ndarray,
) -> dict[str, float] | None:
    """Compute CIEDE2000 (mean, p95) and masked SSIM over a non-empty 2D boolean mask."""
    if not np.any(mask):
        return None
    t_sel = np.clip(target_cells[mask], 0.0, 1.0)
    s_sel = np.clip(sim_cells[mask], 0.0, 1.0)
    t_lab = linear_rgb_to_lab(srgb_to_linear(t_sel))
    s_lab = linear_rgb_to_lab(srgb_to_linear(s_sel))
    de00 = delta_e_2000(t_lab, s_lab)

    # Full-grid SSIM inside bounding box of masked cells (setting unmasked to 0 consistently)
    ys, xs = np.where(mask)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    t_box = np.where(mask[y0:y1, x0:x1, None], target_cells[y0:y1, x0:x1], 0.0)
    s_box = np.where(mask[y0:y1, x0:x1, None], sim_cells[y0:y1, x0:x1], 0.0)
    ssim_val = float(evaluate_image_metrics(t_box, s_box, blur_sigma_px=1.0)["ssim"])

    return {
        "cell_count": int(mask.sum()),
        "mean_delta_e_2000": round(float(np.mean(de00)), 4),
        "p95_delta_e_2000": round(float(np.percentile(de00, 95)), 4),
        "ssim": round(ssim_val, 4),
    }


def _extract_material_segments_along_rays(
    mesh: trimesh.Trimesh,
    origins: np.ndarray,
    dirs: np.ndarray,
    mode: str,
    *,
    raycaster: SharedMeshRaycaster | None = None,
) -> dict[int, list[tuple[float, float]]]:
    """Ray-cast a watertight solid in bounded chunks and extract outside->inside depth segments."""
    if len(mesh.faces) == 0:
        return {}
    rc = raycaster or SharedMeshRaycaster(mesh, default_chunk_size=1024)
    locs, rids, tri_ids = rc.intersects_location_chunked(origins, dirs, multiple_hits=True, chunk_size=1024)
    buckets: dict[int, list[tuple[float, float, float]]] = defaultdict(list)
    for loc, rid, tid in zip(locs, rids, tri_ids):
        if mode == "cylindrical_radial":
            out_r = -dirs[int(rid)]
            proj_d = float(loc[0] * out_r[0] + loc[1] * out_r[1])
            if proj_d <= 0.0:
                continue
            dot_n = float(np.dot(mesh.face_normals[int(tid)], out_r))
            score = proj_d
        else:
            _, _, di, ray_sign = _ray_basis_for_mode(mode)
            proj_d = float(loc[di])
            dot_n = float(mesh.face_normals[int(tid)][di] * (-ray_sign))
            score = -proj_d * ray_sign
        buckets[int(rid)].append((score, proj_d, dot_n))

    segments_by_ray: dict[int, list[tuple[float, float]]] = {}
    for rid, items in buckets.items():
        items_s = sorted(items, key=lambda x: x[0], reverse=True)
        segs: list[tuple[float, float]] = []
        idx = 0
        while idx < len(items_s):
            if items_s[idx][2] > 1e-4:
                s_enter, d_enter, _ = items_s[idx]
                j = idx + 1
                while j < len(items_s) and items_s[j][2] >= -1e-4:
                    j += 1
                if j < len(items_s):
                    s_exit, d_exit, _ = items_s[j]
                    if (s_enter - s_exit) > 1e-4:
                        segs.append((float(s_enter), float(s_exit)))
                    idx = j + 1
                    continue
            idx += 1
        if segs:
            segments_by_ray[rid] = segs
    return segments_by_ray


def reconstruct_post_clamp_optics(
    core_mesh: trimesh.Trimesh,
    material_meshes: dict[int, trimesh.Trimesh],
    filaments: list[Filament],
    target_nodal: np.ndarray,
    u_grid: np.ndarray,
    v_grid: np.ndarray,
    d_outer_g: np.ndarray,
    ncos_g: np.ndarray,
    valid_nodes: np.ndarray,
    paint_cells: np.ndarray,
    prot_nodes: np.ndarray,
    direct_fb_cells: np.ndarray,
    unpaintable_thin_cells: np.ndarray,
    mode: str,
    *,
    optical_model: str = "kubelka_munk",
    roi_mask_cells: np.ndarray | None = None,
    roi_defined: bool = False,
    pre_clamp_sim_cell: np.ndarray | None = None,
    air_gap_tol_mm: float = 0.05,
    intended_core_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, object]]:
    """Reconstruct actual post-clamp simulated sRGB & regional metrics directly from final CAD solids."""
    ny, nx = u_grid.shape
    ch, cw = ny - 1, nx - 1
    u_mid = 0.25 * (u_grid[:-1, :-1] + u_grid[:-1, 1:] + u_grid[1:, :-1] + u_grid[1:, 1:])
    v_mid = 0.25 * (v_grid[:-1, :-1] + v_grid[:-1, 1:] + v_grid[1:, :-1] + v_grid[1:, 1:])
    ncos_cell = np.clip(
        0.25 * (ncos_g[:-1, :-1] + ncos_g[:-1, 1:] + ncos_g[1:, :-1] + ncos_g[1:, 1:]),
        0.0,
        1.0,
    )
    valid_cells = valid_nodes[:-1, :-1] & valid_nodes[:-1, 1:] & valid_nodes[1:, :-1] & valid_nodes[1:, 1:]
    prot_cells = valid_cells & (
        prot_nodes[:-1, :-1] | prot_nodes[:-1, 1:] | prot_nodes[1:, :-1] | prot_nodes[1:, 1:]
    )

    all_meshes = [core_mesh] + [m for m in material_meshes.values() if len(m.faces) > 0]
    bmin = np.min(np.stack([m.bounds[0] for m in all_meshes if len(m.faces) > 0]), axis=0)
    bmax = np.max(np.stack([m.bounds[1] for m in all_meshes if len(m.faces) > 0]), axis=0)

    n_rays = ch * cw
    if mode == "cylindrical_radial":
        r_max = float(np.max(np.hypot(core_mesh.vertices[:, 0], core_mesh.vertices[:, 1]))) + 10.0
        origins = np.column_stack([r_max * np.cos(u_mid.ravel()), r_max * np.sin(u_mid.ravel()), v_mid.ravel()])
        dirs = np.column_stack([-np.cos(u_mid.ravel()), -np.sin(u_mid.ravel()), np.zeros(n_rays)])
    else:
        ui, vi, di, ray_sign = _ray_basis_for_mode(mode)
        start_d = float(bmax[di]) + 15.0 if ray_sign < 0 else float(bmin[di]) - 15.0
        origins = np.zeros((n_rays, 3), dtype=np.float64)
        origins[:, ui] = u_mid.ravel()
        origins[:, vi] = v_mid.ravel()
        origins[:, di] = start_d
        dirs = np.zeros((n_rays, 3), dtype=np.float64)
        dirs[:, di] = ray_sign

    segs_by_mat: dict[int, dict[int, list[tuple[float, float]]]] = {
        0: _extract_material_segments_along_rays(core_mesh, origins, dirs, mode)
    }
    for f_idx, mat_mesh in sorted(material_meshes.items()):
        if f_idx == 0:
            # F0 can exist both in core and in carved Decor_F0 if ever passed; merge safely
            extra = _extract_material_segments_along_rays(mat_mesh, origins, dirs, mode)
            for rid, slist in extra.items():
                segs_by_mat[0].setdefault(rid, []).extend(slist)
        else:
            segs_by_mat[int(f_idx)] = _extract_material_segments_along_rays(mat_mesh, origins, dirs, mode)

    target_cell = 0.25 * (
        target_nodal[:-1, :-1] + target_nodal[:-1, 1:] + target_nodal[1:, :-1] + target_nodal[1:, 1:]
    )
    km_fils = [KMFilament.from_filament(f) for f in filaments]
    sim_lin_flat = np.tile(filaments[0].linear_rgb, (n_rays, 1))
    valid_flat = valid_cells.ravel()
    ncos_flat = np.clip(ncos_cell.ravel(), 0.20, 1.0)

    has_decor_flat = np.zeros(n_rays, dtype=bool)
    has_optical_stack_flat = np.zeros(n_rays, dtype=bool)
    exposed_core_only_flat = np.zeros(n_rays, dtype=bool)
    ray_no_hit_flat = np.zeros(n_rays, dtype=bool)
    air_gap_stopped_cells = 0

    for rid in np.where(valid_flat)[0]:
        ray_spans: list[tuple[float, float, int]] = []
        for f_idx, mat_rays in segs_by_mat.items():
            for s_enter, s_exit in mat_rays.get(int(rid), ()):
                ray_spans.append((s_enter, s_exit, f_idx))
        if not ray_spans:
            ray_no_hit_flat[rid] = True
            continue

        # Sort from exterior toward interior (descending score s_enter)
        ray_spans.sort(key=lambda x: x[0], reverse=True)
        outer_s = ray_spans[0][0]
        prev_s_exit: float | None = None
        local_layers: list[tuple[int, float]] = []
        for s_enter, s_exit, f_idx in ray_spans:
            # Stop optical stack at any internal air gap / hollow cavity (> air_gap_tol_mm)
            if prev_s_exit is not None and (prev_s_exit - s_enter) > float(air_gap_tol_mm):
                if (outer_s - s_enter) <= 3.5:
                    air_gap_stopped_cells += 1
                break
            if outer_s - s_enter > 2.5:
                break
            thick_perp = (s_enter - s_exit) * float(ncos_flat[rid])
            if thick_perp <= 1e-4:
                prev_s_exit = min(prev_s_exit, s_exit) if prev_s_exit is not None else s_exit
                continue
            prev_s_exit = s_exit
            if local_layers and local_layers[-1][0] == f_idx:
                prev_f, prev_t = local_layers[-1]
                local_layers[-1] = (prev_f, prev_t + thick_perp)
            else:
                local_layers.append((f_idx, thick_perp))
            if f_idx == 0 and (len(local_layers) >= 2 or thick_perp >= 0.80):
                break
            if len(local_layers) >= 3:
                break

        if not local_layers:
            ray_no_hit_flat[rid] = True
            continue

        if local_layers[0][0] == 0 and not any(f != 0 for f, _ in local_layers):
            exposed_core_only_flat[rid] = True
            sim_lin_flat[rid] = filaments[0].linear_rgb
            continue

        has_decor_flat[rid] = True
        if len(local_layers) == 1:
            sim_lin_flat[rid] = filaments[local_layers[0][0]].linear_rgb
            continue

        # Multi-layer optical stack: deepest layer is opaque substrate, outer layers are translucent overlays
        has_optical_stack_flat[rid] = True
        sub_idx = local_layers[-1][0]
        overlay_tuples = [(idx_f, float(t_mm)) for idx_f, t_mm in reversed(local_layers[:-1])]
        if optical_model == "kubelka_munk":
            ov_km = [(km_fils[idx_f], np.array([t_mm], dtype=np.float64)) for idx_f, t_mm in overlay_tuples]
            sim_lin_flat[rid] = predict_stack_km(ov_km, km_fils[sub_idx])[0]
        else:
            ov_bl = [(filaments[idx_f], np.array([t_mm], dtype=np.float64)) for idx_f, t_mm in overlay_tuples]
            sim_lin_flat[rid] = predict_stack_linear_rgb(ov_bl, filaments[sub_idx])[0]

    sim_cell = linear_to_srgb(sim_lin_flat.reshape(ch, cw, 3))
    sim_nodal = np.zeros_like(target_nodal)
    sim_nodal[:-1, :-1] = sim_cell
    sim_nodal[-1, :-1] = sim_cell[-1, :]
    sim_nodal[:-1, -1] = sim_cell[:, -1]
    sim_nodal[-1, -1] = sim_cell[-1, -1]

    # Disjoint per-cell classification over valid_cells, keeping no-hit rays and intentional F0 core color separate!
    ray_unavailable = valid_cells & ray_no_hit_flat.reshape(ch, cw)
    eval_valid_cells = valid_cells & (~ray_unavailable)
    has_decor = has_decor_flat.reshape(ch, cw) & eval_valid_cells
    has_opt_stack = has_optical_stack_flat.reshape(ch, cw) & has_decor
    exposed_core = eval_valid_cells & (~has_decor)

    intended_f0 = (
        eval_valid_cells & paint_cells & exposed_core & np.asarray(intended_core_mask, dtype=bool)
        if intended_core_mask is not None
        else np.zeros_like(exposed_core)
    )
    protected_or_unexplained = ((prot_cells & exposed_core) | (paint_cells & exposed_core)) & (~intended_f0)
    # Backwards-compatible protected_mask covers all exposed core inside valid/paint area while sub-metrics separate them
    protected_mask = protected_or_unexplained | intended_f0
    unpainted_mask = eval_valid_cells & (~has_decor) & (~protected_mask)
    painted_optical_mask = has_opt_stack
    painted_direct_mask = has_decor & (~has_opt_stack)
    painted_all_mask = painted_optical_mask | painted_direct_mask
    effective_matched_mask = painted_all_mask | intended_f0

    total_valid = max(int(valid_cells.sum()), 1)
    breakdown = {
        "valid_object_cells": int(valid_cells.sum()),
        "evaluated_cells": int(eval_valid_cells.sum()),
        "ray_no_hit_unavailable_cells": int(ray_unavailable.sum()),
        "air_gap_stopped_cells": int(air_gap_stopped_cells),
        "painted_total_cells": int(painted_all_mask.sum()),
        "painted_optical_stack_cells": int(painted_optical_mask.sum()),
        "painted_direct_solid_cells": int(painted_direct_mask.sum()),
        "direct_fallback_cells": int((direct_fb_cells & eval_valid_cells).sum()),
        "protected_core_exposed_cells": int(protected_mask.sum()),
        "intentional_core_color_cells": int(intended_f0.sum()),
        "unexplained_or_protected_core_cells": int(protected_or_unexplained.sum()),
        "effective_color_matched_cells": int(effective_matched_mask.sum()),
        "unpainted_thin_or_steep_cells": int(unpainted_mask.sum()),
        "painted_coverage_pct": round(100.0 * float(painted_all_mask.sum()) / total_valid, 2),
        "protected_area_pct": round(100.0 * float(protected_mask.sum()) / total_valid, 2),
        "intentional_core_color_pct": round(100.0 * float(intended_f0.sum()) / total_valid, 2),
        "unexplained_or_protected_core_pct": round(100.0 * float(protected_or_unexplained.sum()) / total_valid, 2),
        "effective_color_matched_pct": round(100.0 * float(effective_matched_mask.sum()) / total_valid, 2),
        "unpainted_area_pct": round(100.0 * float(unpainted_mask.sum()) / total_valid, 2),
        "unavailable_area_pct": round(100.0 * float(ray_unavailable.sum()) / total_valid, 2),
        "mask_definitions": {
            "painted_total_cells": "Cells covered by non-core decorative solids (Decor_F*).",
            "intentional_core_color_cells": "Paintable cells where the optical solver intentionally selected StructuralCore F0 solid color (zero carving).",
            "unexplained_or_protected_core_cells": "Cells where StructuralCore F0 is exposed due to protection boxes, thin-wall exclusion, or repair rollback.",
            "unpainted_thin_or_steep_cells": "Valid object cells excluded from painting due to steep normal angle or insufficient wall thickness.",
            "effective_color_matched_cells": "Disjoint union of painted_total_cells and intentional_core_color_cells.",
        },
    }

    global_metrics = _masked_color_metrics(target_cell, sim_cell, eval_valid_cells) or {
        "cell_count": 0,
        "mean_delta_e_2000": 0.0,
        "p95_delta_e_2000": 0.0,
        "ssim": 1.0,
    }
    painted_metrics = _masked_color_metrics(target_cell, sim_cell, painted_all_mask)
    effective_matched_metrics = _masked_color_metrics(target_cell, sim_cell, effective_matched_mask)

    roi_metrics = None
    bg_metrics = None
    if roi_defined and roi_mask_cells is not None:
        roi_valid = eval_valid_cells & roi_mask_cells.astype(bool)
        bg_valid = eval_valid_cells & (~roi_mask_cells.astype(bool))
        roi_metrics = _masked_color_metrics(target_cell, sim_cell, roi_valid)
        bg_metrics = _masked_color_metrics(target_cell, sim_cell, bg_valid)

    pre_vs_post_shift = None
    if pre_clamp_sim_cell is not None and np.any(eval_valid_cells):
        pre_lab = linear_rgb_to_lab(srgb_to_linear(np.clip(pre_clamp_sim_cell[eval_valid_cells], 0.0, 1.0)))
        post_lab = linear_rgb_to_lab(srgb_to_linear(np.clip(sim_cell[eval_valid_cells], 0.0, 1.0)))
        pre_vs_post_shift = round(float(np.mean(delta_e_2000(pre_lab, post_lab))), 4)

    report = {
        "reconstructed_from": "final_cad_solids_raycast",
        "optical_model": optical_model,
        "calibration_source": "simulated_literature_prior_not_measured",
        "air_gap_tolerance_mm": float(air_gap_tol_mm),
        "approximation_note": (
            "Valutazione 1D lungo il raggio per centro cella sui solidi finali (<= 3 strati entro 2.5 mm, "
            "interrotta su gap aria > air_gap_tol_mm); raggi senza hit marcati unavailable separatamente."
        ),
        "roi_defined": bool(roi_defined),
        "coverage_breakdown": breakdown,
        "global_valid_surface": global_metrics,
        "painted_region_only": painted_metrics,
        "effective_matched_region_metrics": effective_matched_metrics,
        "roi_post_clamp": roi_metrics,
        "background_post_clamp": bg_metrics,
        "pre_vs_post_clamp_mean_delta_e_shift": pre_vs_post_shift,
    }
    return sim_nodal, report
