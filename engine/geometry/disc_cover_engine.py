"""PS5 Disc-Side Cover (Cover_Disc_Inferiore + Superiore) conformal optical/geometry engine.

READ-ONLY on local CAD files in SURFACEFORGE_LOCAL_CAD_DIR.
Handles the ~7.58% non-heightfield zones (disc drive slot lip, steep bulge overhangs,
and rear clips) by forcing structural PLA Black (solid state 0) in functional protect masks
while applying normal-compensated optical stratification on all smooth exterior shell regions.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import time
import numpy as np
from PIL import Image
from scipy.ndimage import sobel
import trimesh

from engine.geometry.full_cover_engine import (
    DEFAULT_COVERS_DIR,
    FullCoverSample,
    _conservative_cleanup_mesh,
    build_module_3mf,
    render_3d_cover_preview,
    render_assembly_split_preview,
    simulate_nozzle_effective,
)
from engine.optics.beer_lambert import Filament
from engine.optics.metrics import evaluate_image_metrics
from engine.optics.multifilament import build_multifilament_gamut, match_image_adaptive_swap_budget, match_image_to_gamut
from engine.printability.plate_splitter import find_optimal_split_lines, verify_assembly_continuity


def load_assembled_disc_sample(
    covers_dir: Path = DEFAULT_COVERS_DIR,
    nx: int = 180,
    ny: int = 270,
) -> tuple[FullCoverSample, dict[str, object]]:
    """Load Cover_Disc_Inferiore + Superiore in read-only mode, clean fragments, and sample -X rays."""
    inf_path = covers_dir / "Cover_Disc_Inferiore_mm.obj"
    sup_path = covers_dir / "Cover_Disc_Superiore_mm.obj"
    if not inf_path.is_file() or not sup_path.is_file():
        raise FileNotFoundError(f"PS5 Cover_Disc OBJ files missing in {covers_dir}")

    inf_raw = trimesh.load(inf_path, force="mesh")
    sup_raw = trimesh.load(sup_path, force="mesh")
    inf_clean, rep_inf = _conservative_cleanup_mesh(inf_raw, min_component_faces=32)
    sup_clean, rep_sup = _conservative_cleanup_mesh(sup_raw, min_component_faces=32)

    assembled = trimesh.util.concatenate([inf_clean, sup_clean])
    bmin, bmax = assembled.bounds

    ys = np.linspace(float(bmin[1]) - 0.5, float(bmax[1]) + 0.5, nx, dtype=np.float64)
    zs = np.linspace(float(bmin[2]) - 0.5, float(bmax[2]) + 0.5, ny, dtype=np.float64)
    yy, zz = np.meshgrid(ys, zs)

    origins = np.column_stack([np.full(yy.size, float(bmax[0]) + 25.0), yy.ravel(), zz.ravel()])
    dirs = np.tile([-1.0, 0.0, 0.0], (yy.size, 1))
    locs, rids, _ = assembled.ray.intersects_location(origins, dirs, multiple_hits=True)

    ray_x: dict[int, list[float]] = defaultdict(list)
    for loc, rid in zip(locs, rids):
        ray_x[int(rid)].append(float(loc[0]))

    x_outer = np.full(yy.size, np.nan, dtype=np.float64)
    x_inner = np.full(yy.size, np.nan, dtype=np.float64)
    multi_hit = np.zeros(yy.size, dtype=bool)
    disc_lip_zone = np.zeros(yy.size, dtype=bool)

    for rid, xs_hit in ray_x.items():
        xs_s = sorted(xs_hit, reverse=True)
        x_outer[rid] = xs_s[0]
        if len(xs_s) >= 2:
            x_inner[rid] = xs_s[1]
        else:
            x_inner[rid] = xs_s[0] - 2.90
        if len(xs_s) > 2:
            multi_hit[rid] = True
            # True disc-slot / exterior overhang lip occurs only when front wall gap itself exceeds 5.5 mm
            if len(xs_s) >= 2 and (xs_s[0] - xs_s[1]) > 5.5:
                disc_lip_zone[rid] = True

    valid_nodes = np.isfinite(x_outer).reshape(ny, nx)
    x_outer_g = x_outer.reshape(ny, nx)
    x_inner_g = x_inner.reshape(ny, nx)
    wall_raw = np.where(valid_nodes, np.clip(x_outer_g - x_inner_g, 2.2, 4.8), 2.90)

    multi_nodes = multi_hit.reshape(ny, nx) & valid_nodes
    lip_nodes = disc_lip_zone.reshape(ny, nx) & valid_nodes
    valid_cells = valid_nodes[:-1, :-1] & valid_nodes[:-1, 1:] & valid_nodes[1:, :-1] & valid_nodes[1:, 1:]
    multi_cells = (multi_nodes[:-1, :-1] | multi_nodes[:-1, 1:] | multi_nodes[1:, :-1] | multi_nodes[1:, 1:]) & valid_cells
    lip_cells = (lip_nodes[:-1, :-1] | lip_nodes[:-1, 1:] | lip_nodes[1:, :-1] | lip_nodes[1:, 1:]) & valid_cells

    extents = tuple(round(float(v), 2) for v in (bmax - bmin))
    sample = FullCoverSample(
        name="Cover_Disc_Full",
        ys_mm=ys,
        zs_mm=zs,
        valid_nodes=valid_nodes,
        valid_cells=valid_cells,
        x_outer_mm=x_outer_g,
        x_inner_mm=x_inner_g,
        wall_thickness_mm=wall_raw,
        clip_mask_nodes=multi_nodes,
        clip_mask_cells=multi_cells,
        part_id_nodes=np.where(zz <= 204.998, 1, 2) * valid_nodes.astype(np.int32),
        seam_z_mm=204.998,
        extents_mm=(extents[0], extents[1], extents[2]),
        repair_summary={"inferiore": rep_inf, "superiore": rep_sup},
    )
    disc_meta = {
        "multi_hit_pct": round(100.0 * float(multi_nodes.sum()) / max(int(valid_nodes.sum()), 1), 2),
        "protected_slot_lip_cells": int(lip_cells.sum()),
        "lip_nodes_mask": lip_nodes,
        "lip_cells_mask": lip_cells,
    }
    return sample, disc_meta


def run_disc_cover_pipeline(
    artwork_img: Image.Image,
    filaments: list[Filament],
    out_dir: Path,
    *,
    covers_dir: Path = DEFAULT_COVERS_DIR,
    nx: int = 180,
    ny: int = 270,
    layer_height_mm: float = 0.12,
    max_top_layers: int = 6,
    roi_protect_mask: np.ndarray | None = None,
    export_modules: bool = True,
) -> dict[str, object]:
    """Run full PS5 Cover_Disc pipeline with non-heightfield lip/clip protection, Kobra 3 split, and 3MFs."""
    t0 = time.perf_counter()
    sample, disc_meta = load_assembled_disc_sample(covers_dir=covers_dir, nx=nx, ny=ny)
    ny_g, nx_g = sample.valid_nodes.shape
    lip_cells: np.ndarray = disc_meta["lip_cells_mask"]

    art_resized = artwork_img.convert("RGB").resize((nx_g, ny_g), Image.Resampling.LANCZOS)
    target_nodal = np.flipud(np.asarray(art_resized, dtype=np.float64) / 255.0)
    target_masked = np.where(sample.valid_nodes[..., None], target_nodal, 0.0)
    target_cell = 0.25 * (target_nodal[:-1, :-1] + target_nodal[:-1, 1:] + target_nodal[1:, :-1] + target_nodal[1:, 1:])

    gamut_dir = build_multifilament_gamut(filaments, model="beer_lambert", layer_height_mm=layer_height_mm, max_top_layers=0)
    _, sim_dir_cell = match_image_to_gamut(target_cell, gamut_dir, top_k_ciede2000=8, selective_dither_de_threshold=0.0)

    gamut_hyb = build_multifilament_gamut(filaments, model="kubelka_munk", layer_height_mm=layer_height_mm, max_top_layers=max_top_layers)
    roi_cell = (roi_protect_mask[:-1, :-1] | roi_protect_mask[1:, 1:]) if roi_protect_mask is not None else None
    state_hyb_cell, sim_hyb_cell, adapt_stats = match_image_adaptive_swap_budget(
        target_cell,
        gamut_hyb,
        roi_mask=roi_cell,
        roi_dither_de_threshold=4.0,
        bg_max_top_layers=4,
        bg_swap_budget_penalty=1.5,
        max_bg_active_states=30,
    )

    # Protect disc drive slot lip / severe overhang multi-hit zones by forcing solid PLA Black (state 0)
    solid_black_state = int(np.where(gamut_hyb.top_idx < 0)[0][0])
    state_hyb_cell = np.where(lip_cells, solid_black_state, state_hyb_cell)
    sim_hyb_cell = gamut_hyb.srgb[state_hyb_cell]

    def _cell_to_nodal(sc: np.ndarray) -> np.ndarray:
        sn = np.zeros((ny_g, nx_g, 3), dtype=np.float64)
        sn[:-1, :-1] = sc
        sn[-1, :-1] = sc[-1, :]
        sn[:-1, -1] = sc[:, -1]
        sn[-1, -1] = sc[-1, -1]
        return np.where(sample.valid_nodes[..., None], sn, 0.0)

    sim_dir_nodal = _cell_to_nodal(sim_dir_cell)
    sim_hyb_nodal = _cell_to_nodal(sim_hyb_cell)
    cell_pitch_mm = float(np.median(np.diff(sample.zs_mm)))
    nozzle_04_nodal = simulate_nozzle_effective(sim_hyb_nodal, sample.valid_nodes, cell_pitch_mm=cell_pitch_mm, nozzle_mm=0.4)

    lum = 0.2126 * target_nodal[..., 0] + 0.7152 * target_nodal[..., 1] + 0.0722 * target_nodal[..., 2]
    edge_map = np.hypot(sobel(lum, axis=0), sobel(lum, axis=1))[:-1, :-1]

    plans, split_summary = find_optimal_split_lines(
        sample.valid_cells,
        sample.ys_mm[:-1],
        sample.zs_mm[:-1],
        clip_mask_2d=sample.clip_mask_cells,
        artwork_edge_map=edge_map,
        roi_protect_mask=roi_cell,
        brim_mm=5.0,
        prime_tower_mm=(35.0, 35.0),
    )
    continuity = verify_assembly_continuity(sample.valid_cells, plans)

    out_dir.mkdir(parents=True, exist_ok=True)
    def _save_2d(arr: np.ndarray, fname: str) -> None:
        bg = np.array([24 / 255.0, 26 / 255.0, 32 / 255.0])[None, None, :]
        comp = np.where(sample.valid_nodes[..., None], arr, bg)
        u8 = np.round(np.flipud(np.clip(comp, 0.0, 1.0)) * 255.0).astype(np.uint8)
        Image.fromarray(u8, mode="RGB").save(out_dir / fname)

    _save_2d(target_masked, "01_leonida_artwork_original.png")
    _save_2d(sim_dir_nodal, "02_direct_8color.png")
    _save_2d(sim_hyb_nodal, "03_surfaceforge_hybrid.png")
    _save_2d(nozzle_04_nodal, "04_nozzle_effective_04mm.png")
    render_3d_cover_preview(sample, sim_hyb_nodal, out_dir / "05_render_3d_disc_cover.png", module_overlay=plans)
    render_assembly_split_preview(sample, sim_hyb_nodal, plans, out_dir / "06_disc_assembly_split.png")

    module_reports: list[dict[str, object]] = []
    if export_modules:
        for p in plans:
            mpath = out_dir / f"cover_disc_mod_{p.module_id}.3mf"
            mrep = build_module_3mf(sample, p, state_hyb_cell, gamut_hyb, filaments, mpath)
            mrep["plate_fit"] = {
                "fits": p.fit.fits,
                "angle_deg": p.fit.best_angle_deg,
                "rotated_span_xy_mm": list(p.fit.rotated_span_xy_mm),
                "prime_tower_slot_mm": list(p.fit.prime_tower_slot_mm) if p.fit.prime_tower_slot_mm else None,
                "min_clearance_mm": p.fit.min_clearance_mm,
                "clip_cells_inside": p.clip_cells_inside,
                "clip_cells_on_seam": p.clip_cells_on_seam,
            }
            module_reports.append(mrep)

    t_flat = target_nodal[sample.valid_nodes][None, :, :]
    d_flat = sim_dir_nodal[sample.valid_nodes][None, :, :]
    h_flat = sim_hyb_nodal[sample.valid_nodes][None, :, :]
    m_dir = evaluate_image_metrics(t_flat, d_flat, blur_sigma_px=1.0)
    m_hyb = evaluate_image_metrics(t_flat, h_flat, blur_sigma_px=1.0)
    m_dir["ssim"] = evaluate_image_metrics(target_masked, sim_dir_nodal, blur_sigma_px=1.5)["ssim"]
    m_hyb["ssim"] = evaluate_image_metrics(target_masked, sim_hyb_nodal, blur_sigma_px=1.5)["ssim"]

    return {
        "cover_extents_mm": list(sample.extents_mm),
        "multi_hit_pct": disc_meta["multi_hit_pct"],
        "protected_slot_lip_cells": disc_meta["protected_slot_lip_cells"],
        "repair_summary": sample.repair_summary,
        "metrics_direct_8color": {k: round(v, 4) for k, v in m_dir.items()},
        "metrics_surfaceforge_hybrid": {k: round(v, 4) for k, v in m_hyb.items()},
        "adaptive_stats": adapt_stats,
        "split_summary": split_summary,
        "assembly_continuity": continuity,
        "modules": module_reports,
        "total_pipeline_time_s": round(time.perf_counter() - t0, 2),
    }
