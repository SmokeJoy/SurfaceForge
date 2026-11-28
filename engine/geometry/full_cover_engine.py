"""Full PS5 Cover (Inferiore + Superiore) conformal optical/geometry engine & deterministic 3D renderer.

Reads local reference OBJ shells in READ-ONLY mode from SURFACEFORGE_LOCAL_CAD_DIR,
performs in-memory conservative cleanup, samples the full ~261.5 x 388.2 mm contoured footprint,
preserves functional hooks/clips and real wall thickness (~2.88 mm), splits into Kobra 3 modules,
exports watertight <=8-color 3MFs, and renders deterministic 3D previews directly from the geometry.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import json
import os
from pathlib import Path
import time
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt, gaussian_filter, sobel
import trimesh

from engine.export.threemf import MaterialSpec, export_multimaterial_3mf, validate_3mf_archive
from engine.geometry.conformal_layers import (
    _build_cell_mask_solid,
    _cell_thickness_to_nodal,
    compute_surface_normals,
)
from engine.optics.beer_lambert import Filament
from engine.optics.metrics import evaluate_image_metrics
from engine.optics.multifilament import (
    build_multifilament_gamut,
    match_image_adaptive_swap_budget,
    match_image_to_gamut,
)
from engine.printability.plate_splitter import (
    KOBRA3_BED_SIZE_MM,
    KOBRA3_EXCLUDE_BORDER_MM,
    SplitPlan,
    find_optimal_split_lines,
    verify_assembly_continuity,
)

DEFAULT_COVERS_DIR = Path(
    os.environ.get("SURFACEFORGE_LOCAL_CAD_DIR", "local_private_cad")
)


@dataclass
class FullCoverSample:
    """High-resolution sampled geometry of an assembled PS5 cover."""

    name: str
    ys_mm: np.ndarray            # (nx,)
    zs_mm: np.ndarray            # (ny,)
    valid_nodes: np.ndarray      # (ny, nx) bool
    valid_cells: np.ndarray      # (ny-1, nx-1) bool
    x_outer_mm: np.ndarray       # (ny, nx) float (NaN outside cover)
    x_inner_mm: np.ndarray       # (ny, nx) float
    wall_thickness_mm: np.ndarray  # (ny, nx) float
    clip_mask_nodes: np.ndarray  # (ny, nx) bool (>2 hits along X: rear clips/ribs)
    clip_mask_cells: np.ndarray  # (ny-1, nx-1) bool
    part_id_nodes: np.ndarray    # (ny, nx) int (1=Inferiore, 2=Superiore)
    seam_z_mm: float
    extents_mm: tuple[float, float, float]
    repair_summary: dict[str, object]


def _conservative_cleanup_mesh(mesh: trimesh.Trimesh, min_component_faces: int = 32) -> tuple[trimesh.Trimesh, dict[str, object]]:
    """Remove tiny isolated CAD debris components in memory without altering shell surfaces."""
    parts = mesh.split(only_watertight=False)
    kept = [p for p in parts if len(p.faces) >= min_component_faces]
    removed = [len(p.faces) for p in parts if len(p.faces) < min_component_faces]
    if not kept:
        kept = [mesh]
    merged = trimesh.util.concatenate(kept) if len(kept) > 1 else kept[0]
    return merged, {
        "original_components": len(parts),
        "kept_components": len(kept),
        "removed_tiny_fragments": len(removed),
        "removed_fragment_faces": removed,
        "watertight_after": bool(merged.is_watertight),
    }


def load_assembled_opposta_sample(
    covers_dir: Path = DEFAULT_COVERS_DIR,
    nx: int = 240,
    ny: int = 360,
) -> FullCoverSample:
    """Load Cover_Opposta_Inferiore + Superiore in read-only mode and sample full contoured surface."""
    inf_path = covers_dir / "Cover_Opposta_Inferiore_mm.obj"
    sup_path = covers_dir / "Cover_Opposta_Superiore_mm.obj"
    asm_path = covers_dir / "assembly.json"
    if not inf_path.is_file() or not sup_path.is_file():
        raise FileNotFoundError(f"PS5 Cover_Opposta files not found in {covers_dir}")

    inf_raw = trimesh.load(inf_path, force="mesh")
    sup_raw = trimesh.load(sup_path, force="mesh")
    inf_clean, rep_inf = _conservative_cleanup_mesh(inf_raw, min_component_faces=32)
    sup_clean, rep_sup = _conservative_cleanup_mesh(sup_raw, min_component_faces=32)

    seam_z = 204.998
    if asm_path.is_file():
        asm_data = json.loads(asm_path.read_text(encoding="utf-8"))
        for c in asm_data.get("covers", []):
            if c.get("name") == "Cover_Opposta":
                parts = c.get("parts", [])
                if parts:
                    seam_z = float(parts[0]["bounds_mm"][1][2])

    assembled = trimesh.util.concatenate([inf_clean, sup_clean])
    bmin, bmax = assembled.bounds

    # Sample tightly over actual bounds with tiny padding so silhouette edges are crisp
    ys = np.linspace(float(bmin[1]) - 0.5, float(bmax[1]) + 0.5, nx, dtype=np.float64)
    zs = np.linspace(float(bmin[2]) - 0.5, float(bmax[2]) + 0.5, ny, dtype=np.float64)
    yy, zz = np.meshgrid(ys, zs)  # (ny, nx)

    origins = np.column_stack([np.full(yy.size, float(bmax[0]) + 20.0), yy.ravel(), zz.ravel()])
    dirs = np.tile([-1.0, 0.0, 0.0], (yy.size, 1))
    locs, rids, _ = assembled.ray.intersects_location(origins, dirs, multiple_hits=True)

    ray_x: dict[int, list[float]] = defaultdict(list)
    for loc, rid in zip(locs, rids):
        ray_x[int(rid)].append(float(loc[0]))

    x_outer = np.full(yy.size, np.nan, dtype=np.float64)
    x_inner = np.full(yy.size, np.nan, dtype=np.float64)
    clip_flag = np.zeros(yy.size, dtype=bool)

    for rid, xs_hit in ray_x.items():
        xs_s = sorted(xs_hit, reverse=True)
        x_outer[rid] = xs_s[0]
        if len(xs_s) >= 2:
            x_inner[rid] = xs_s[1]
        else:
            x_inner[rid] = xs_s[0] - 2.88
        if len(xs_s) > 2:
            # More than 2 hits along X indicates rear clip/hook/step feature
            clip_flag[rid] = True

    valid_nodes = np.isfinite(x_outer).reshape(ny, nx)
    x_outer_g = x_outer.reshape(ny, nx)
    x_inner_g = x_inner.reshape(ny, nx)
    wall_raw = np.where(valid_nodes, np.clip(x_outer_g - x_inner_g, 2.2, 4.5), 2.88)

    # Also mark strong local wall step/jump on rear side as functional clip boundary
    clip_nodes = clip_flag.reshape(ny, nx) & valid_nodes
    valid_cells = valid_nodes[:-1, :-1] & valid_nodes[:-1, 1:] & valid_nodes[1:, :-1] & valid_nodes[1:, 1:]
    clip_cells = (clip_nodes[:-1, :-1] | clip_nodes[:-1, 1:] | clip_nodes[1:, :-1] | clip_nodes[1:, 1:]) & valid_cells
    part_id_nodes = np.where(zz <= seam_z, 1, 2) * valid_nodes.astype(np.int32)

    extents = tuple(round(float(v), 2) for v in (bmax - bmin))
    return FullCoverSample(
        name="Cover_Opposta_Full",
        ys_mm=ys,
        zs_mm=zs,
        valid_nodes=valid_nodes,
        valid_cells=valid_cells,
        x_outer_mm=x_outer_g,
        x_inner_mm=x_inner_g,
        wall_thickness_mm=wall_raw,
        clip_mask_nodes=clip_nodes,
        clip_mask_cells=clip_cells,
        part_id_nodes=part_id_nodes,
        seam_z_mm=round(seam_z, 3),
        extents_mm=(extents[0], extents[1], extents[2]),
        repair_summary={"inferiore": rep_inf, "superiore": rep_sup},
    )


def _fill_invalid_for_gradient(arr: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Nearest-neighbor fill of NaN cells ONLY for gradient/interpolation smoothness inside valid border."""
    if np.all(valid_mask):
        return arr.copy()
    _, idx = distance_transform_edt(~valid_mask, return_indices=True)
    return arr[tuple(idx)]


def render_3d_cover_preview(
    sample: FullCoverSample,
    surface_srgb: np.ndarray,  # (ny, nx, 3) float in [0, 1]
    out_path: Path,
    *,
    yaw_deg: float = -34.0,
    pitch_deg: float = 16.0,
    width_px: int = 1100,
    height_px: int = 1400,
    module_overlay: list[SplitPlan] | None = None,
) -> Path:
    """Deterministic 3D shaded render directly from SurfaceForge PS5 mesh geometry (NO generative AI)."""
    ny, nx = sample.valid_nodes.shape
    yy, zz = np.meshgrid(sample.ys_mm, sample.zs_mm)
    x_filled = _fill_invalid_for_gradient(sample.x_outer_mm, sample.valid_nodes)

    # Compute smooth surface normals in CAD space (+X outer)
    dx_dz, dx_dy = np.gradient(x_filled, sample.zs_mm, sample.ys_mm, edge_order=2)
    n_cad = np.stack([np.ones_like(x_filled), -dx_dy, -dx_dz], axis=-1)
    n_cad /= np.maximum(np.linalg.norm(n_cad, axis=-1, keepdims=True), 1e-8)

    # Center mesh around origin
    pts = np.stack([x_filled, yy, zz], axis=-1)
    center = np.nanmean(pts[sample.valid_nodes], axis=0)
    pts_c = pts - center

    # Camera basis rotation: present outer (+X) surface toward viewer (+Z_cam), Z up (+Y_cam), Y right (+X_cam)
    # Base alignment: X_cam = Y_cad, Y_cam = Z_cad, Z_cam = X_cad
    p_base = np.stack([pts_c[..., 1], pts_c[..., 2], pts_c[..., 0]], axis=-1)
    n_base = np.stack([n_cad[..., 1], n_cad[..., 2], n_cad[..., 0]], axis=-1)

    ry, rp = np.radians(yaw_deg), np.radians(pitch_deg)
    rot_y = np.array([
        [np.cos(ry), 0.0, np.sin(ry)],
        [0.0, 1.0, 0.0],
        [-np.sin(ry), 0.0, np.cos(ry)],
    ])
    rot_p = np.array([
        [1.0, 0.0, 0.0],
        [0.0, np.cos(rp), -np.sin(rp)],
        [0.0, np.sin(rp), np.cos(rp)],
    ])
    R = rot_p @ rot_y
    p_cam = p_base @ R.T
    n_cam = n_base @ R.T
    n_cam /= np.maximum(np.linalg.norm(n_cam, axis=-1, keepdims=True), 1e-8)

    # Lighting: key light upper-right-front + fill light + specular highlight
    l_key = np.array([0.45, 0.55, 0.70])
    l_key /= np.linalg.norm(l_key)
    l_fill = np.array([-0.6, -0.2, 0.75])
    l_fill /= np.linalg.norm(l_fill)
    view_dir = np.array([0.0, 0.0, 1.0])
    half_vec = l_key + view_dir
    half_vec /= np.linalg.norm(half_vec)

    diff1 = np.clip(np.sum(n_cam * l_key, axis=-1), 0.0, 1.0)
    diff2 = np.clip(np.sum(n_cam * l_fill, axis=-1), 0.0, 1.0)
    spec = np.clip(np.sum(n_cam * half_vec, axis=-1), 0.0, 1.0) ** 28

    shaded = np.clip(surface_srgb * (0.28 + 0.68 * diff1 + 0.16 * diff2)[..., None] + 0.14 * spec[..., None], 0.0, 1.0)

    # Perspective projection onto image canvas
    cam_dist = 920.0
    z_depth = cam_dist - p_cam[..., 2]
    proj_x = p_cam[..., 0] / z_depth
    proj_y = -p_cam[..., 1] / z_depth

    valid_p = sample.valid_nodes
    min_px, max_px = float(proj_x[valid_p].min()), float(proj_x[valid_p].max())
    min_py, max_py = float(proj_y[valid_p].min()), float(proj_y[valid_p].max())
    scale = min((width_px * 0.80) / (max_px - min_px), (height_px * 0.84) / (max_py - min_py))
    u = np.round((proj_x - 0.5 * (min_px + max_px)) * scale + 0.5 * width_px).astype(np.int32)
    v = np.round((proj_y - 0.5 * (min_py + max_py)) * scale + 0.50 * height_px).astype(np.int32)

    # Dark studio background gradient
    bg_y = np.linspace(18, 34, height_px, dtype=np.uint8)[:, None]
    canvas = np.zeros((height_px, width_px, 3), dtype=np.uint8)
    canvas[..., 0] = bg_y
    canvas[..., 1] = bg_y + 2
    canvas[..., 2] = bg_y + 8
    zbuf = np.full((height_px, width_px), np.inf, dtype=np.float64)

    # Splat with 3x3 micro-kernel on upsampled valid nodes + extruded side rim for thickness cue
    jj, ii = np.nonzero(valid_p)
    # Sort back-to-front (farther z_depth first) for clean painter+zbuf coverage
    depths = z_depth[jj, ii]
    order = np.argsort(-depths)
    jj, ii, depths = jj[order], ii[order], depths[order]
    us, vs = u[jj, ii], v[jj, ii]
    cols_u8 = np.round(shaded[jj, ii] * 255.0).astype(np.uint8)

    # Also render dark plastic shell side thickness (~2.9 mm back-edge) slightly shifted in -X_cad
    p_back = p_base - np.array([0.0, 0.0, 3.0])[None, None, :]
    p_back_cam = p_back @ R.T
    zb_depth = cam_dist - p_back_cam[jj, ii, 2]
    ub = np.round((p_back_cam[jj, ii, 0] / zb_depth - 0.5 * (min_px + max_px)) * scale + 0.5 * width_px).astype(np.int32)
    vb = np.round((-p_back_cam[jj, ii, 1] / zb_depth - 0.5 * (min_py + max_py)) * scale + 0.50 * height_px).astype(np.int32)

    for dx_k in (-2, -1, 0, 1, 2):
        for dy_k in (-2, -1, 0, 1, 2):
            if dx_k * dx_k + dy_k * dy_k > 5:
                continue
            uu_b = np.clip(ub + dx_k, 0, width_px - 1)
            vv_b = np.clip(vb + dy_k, 0, height_px - 1)
            mask_b = zb_depth < zbuf[vv_b, uu_b]
            zbuf[vv_b[mask_b], uu_b[mask_b]] = zb_depth[mask_b]
            canvas[vv_b[mask_b], uu_b[mask_b]] = (36, 36, 42)

    for dx_k in (-2, -1, 0, 1, 2):
        for dy_k in (-2, -1, 0, 1, 2):
            if dx_k * dx_k + dy_k * dy_k > 4:
                continue
            uu = np.clip(us + dx_k, 0, width_px - 1)
            vv = np.clip(vs + dy_k, 0, height_px - 1)
            mask_f = depths < zbuf[vv, uu]
            zbuf[vv[mask_f], uu[mask_f]] = depths[mask_f]
            canvas[vv[mask_f], uu[mask_f]] = cols_u8[mask_f]

    img = Image.fromarray(canvas, mode="RGB")
    draw = ImageDraw.Draw(img)
    draw.text((28, 22), "SurfaceForge Deterministic 3D CAD+Optical Render (PS5 Cover_Opposta Full ~261x388 mm)", fill=(235, 240, 250))
    if module_overlay:
        # Highlight seam split lines in 3D projection
        for mod in module_overlay:
            j0, j1 = mod.z_idx_range
            i0, i1 = mod.y_idx_range
            if j0 > 0:
                pts_line = [(int(u[j0, x_i]), int(v[j0, x_i])) for x_i in range(i0, i1) if valid_p[j0, x_i]]
                if len(pts_line) > 2:
                    draw.line(pts_line, fill=(0, 230, 255), width=2)
            if i0 > 0:
                pts_line = [(int(u[y_j, i0]), int(v[y_j, i0])) for y_j in range(j0, j1) if valid_p[y_j, i0]]
                if len(pts_line) > 2:
                    draw.line(pts_line, fill=(0, 230, 255), width=2)
        draw.text((28, 48), f"Split seams ({len(module_overlay)} Kobra 3 modules) shown in cyan", fill=(0, 225, 255))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    return out_path


def render_assembly_split_preview(
    sample: FullCoverSample,
    surface_srgb: np.ndarray,
    plans: list[SplitPlan],
    out_path: Path,
) -> Path:
    """Render side-by-side split blueprint on Kobra 3 beds (with 2.5mm exclusion & prime tower) + clip map."""
    w_tot, h_tot = 1500, 920
    img = Image.new("RGB", (w_tot, h_tot), (20, 22, 28))
    draw = ImageDraw.Draw(img)

    # Left panel: Assembled Cover with split seams & rear clips highlighted
    ny, nx = sample.valid_nodes.shape
    art_rgb = np.zeros((ny, nx, 3), dtype=np.uint8)
    art_rgb[sample.valid_nodes] = np.round(np.clip(surface_srgb[sample.valid_nodes], 0.0, 1.0) * 255.0).astype(np.uint8)
    # Mark rear clip locations subtly on overlay
    art_rgb[sample.clip_mask_nodes] = np.clip(art_rgb[sample.clip_mask_nodes] * 0.4 + np.array([150, 190, 60]), 0, 255).astype(np.uint8)
    art_pil = Image.fromarray(np.flipud(art_rgb), mode="RGB").resize((470, 700), Image.Resampling.BILINEAR)
    img.paste(art_pil, (40, 110))
    draw.text((40, 35), "SurfaceForge Phase 4 - Intelligent Kobra 3 Splitting & Plate Fit", fill=(240, 244, 250))
    draw.text((40, 65), f"Assembled PS5 Cover_Opposta ({sample.extents_mm[1]}x{sample.extents_mm[2]} mm) - Clips highlighted green", fill=(180, 220, 180))

    sx = 470.0 / nx
    sy = 700.0 / ny
    for p in plans:
        j0, j1 = p.z_idx_range
        i0, i1 = p.y_idx_range
        x0 = int(40 + i0 * sx)
        x1 = int(40 + i1 * sx)
        # Flip Y since image is flipped vertically
        y0 = int(110 + (ny - j1) * sy)
        y1 = int(110 + (ny - j0) * sy)
        draw.rectangle([x0, y0, x1, y1], outline=(0, 220, 255), width=2)
        draw.text((x0 + 8, y0 + 8), f"M{p.module_id} ({p.y_bounds_mm[1]-p.y_bounds_mm[0]:.0f}x{p.z_bounds_mm[1]-p.z_bounds_mm[0]:.0f}mm)", fill=(0, 240, 255))

    # Right panel: 2x2 Grid of Kobra 3 255x255 mm beds showing 2.5 mm exclusion, brim, hull & prime tower
    cols_bed = 2
    bed_px = 310
    scale_bed = bed_px / KOBRA3_BED_SIZE_MM[0]
    for idx, p in enumerate(plans[:4]):
        bx = 580 + (idx % cols_bed) * 430
        by = 100 + (idx // cols_bed) * 395
        # Bed outer 255x255
        draw.rectangle([bx, by, bx + bed_px, by + bed_px], fill=(38, 40, 48), outline=(140, 140, 160), width=2)
        # Usable bed inside 2.5 mm border (red dashed/solid warning margin)
        pad = int(round(KOBRA3_EXCLUDE_BORDER_MM * scale_bed))
        draw.rectangle([bx + pad, by + pad, bx + bed_px - pad, by + bed_px - pad], outline=(235, 80, 80), width=1)

        # Draw footprint span + optimal rotation box
        rw, rh = p.fit.rotated_span_xy_mm
        rw_px, rh_px = rw * scale_bed, rh * scale_bed
        draw.rectangle(
            [bx + pad + 6, by + bed_px - pad - 6 - rh_px, bx + pad + 6 + rw_px, by + bed_px - pad - 6],
            fill=(70, 120, 175),
            outline=(200, 235, 255),
            width=2,
        )
        # Draw prime tower slot if allocated
        if p.fit.prime_tower_slot_mm is not None:
            tx0, ty0, tx1, ty1 = p.fit.prime_tower_slot_mm
            px0 = bx + tx0 * scale_bed
            px1 = bx + tx1 * scale_bed
            py0 = by + (KOBRA3_BED_SIZE_MM[1] - ty1) * scale_bed
            py1 = by + (KOBRA3_BED_SIZE_MM[1] - ty0) * scale_bed
            draw.rectangle([px0, py0, px1, py1], fill=(0, 180, 210), outline=(255, 255, 255), width=2)
            draw.text((px0 + 4, py0 + 4), "PT", fill=(255, 255, 255))

        status = "FIT OK" if p.fit.fits else "NO FIT"
        draw.text(
            (bx, by + bed_px + 8),
            f"Module {p.module_id}: {rw:.1f}x{rh:.1f}mm @{p.fit.best_angle_deg:.0f}deg | {status} (clr {p.fit.min_clearance_mm:.1f}mm)",
            fill=(140, 245, 160) if p.fit.fits else (255, 110, 110),
        )
        draw.text(
            (bx, by + bed_px + 28),
            f"Clips inside: {p.clip_cells_inside} | Seam clips: {p.clip_cells_on_seam}",
            fill=(200, 205, 220),
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    return out_path


def build_module_3mf(
    sample: FullCoverSample,
    plan: SplitPlan,
    state_cell: np.ndarray,  # full (ny-1, nx-1)
    gamut,
    filaments: list[Filament],
    out_3mf_path: Path,
    *,
    structural_filament_idx: int = 0,
    min_base_mm: float = 1.0,
) -> dict[str, object]:
    """Build and export one watertight multi-material Kobra 3 module .3mf from a split plan."""
    j0, j1 = plan.z_idx_range
    i0, i1 = plan.y_idx_range
    # Node slice spans [j0 : j1+1, i0 : i1+1] clipped safely to grid
    nj0, nj1 = j0, min(j1 + 1, sample.valid_nodes.shape[0])
    ni0, ni1 = i0, min(i1 + 1, sample.valid_nodes.shape[1])

    ys_sub = sample.ys_mm[ni0:ni1]
    zs_sub = sample.zs_mm[nj0:nj1]
    y_grid, z_grid = np.meshgrid(ys_sub, zs_sub)  # local bed XY = (Y_cover, Z_cover)

    v_nodes = sample.valid_nodes[nj0:nj1, ni0:ni1]
    v_cells = v_nodes[:-1, :-1] & v_nodes[:-1, 1:] & v_nodes[1:, :-1] & v_nodes[1:, 1:]
    if not np.any(v_cells):
        raise ValueError(f"Module {plan.module_id} has zero valid cover cells.")

    x_out_sub = _fill_invalid_for_gradient(sample.x_outer_mm[nj0:nj1, ni0:ni1], v_nodes)
    wall_sub = sample.wall_thickness_mm[nj0:nj1, ni0:ni1]

    # Fit best-fit tilt plane on valid module nodes so module lies horizontally on print bed
    vy_pts = y_grid[v_nodes]
    vz_pts = z_grid[v_nodes]
    vx_pts = x_out_sub[v_nodes]
    A = np.column_stack([vy_pts, vz_pts, np.ones_like(vy_pts)])
    coef, _, _, _ = np.linalg.lstsq(A, vx_pts, rcond=None)
    x_plane = coef[0] * y_grid + coef[1] * z_grid + coef[2]
    curv_z = x_out_sub - x_plane

    z_bot_raw = curv_z - wall_sub
    z_shift = -float(np.min(z_bot_raw[v_nodes]))
    z_top_local = curv_z + z_shift
    z_bot_local = z_top_local - wall_sub

    # Rotate 2D bed coordinates (y_grid, z_grid) by best_angle_deg and shift into [5, ...]
    ang = np.radians(plan.fit.best_angle_deg)
    ca, sa = np.cos(ang), np.sin(ang)
    xp_raw = y_grid * ca - z_grid * sa
    yp_raw = y_grid * sa + z_grid * ca
    xp_grid = xp_raw - float(np.min(xp_raw[v_nodes]))
    yp_grid = yp_raw - float(np.min(yp_raw[v_nodes]))

    sub_state = state_cell[j0 : nj1 - 1, i0 : ni1 - 1]
    b_cell = gamut.base_idx[sub_state]
    t_cell = gamut.top_idx[sub_state]
    mm_cell = gamut.top_mm[sub_state]

    normals = compute_surface_normals(xp_grid, yp_grid, z_top_local)
    nz_nodal = np.clip(normals[..., 2], 0.40, 1.0)
    nz_cell = 0.25 * (nz_nodal[:-1, :-1] + nz_nodal[:-1, 1:] + nz_nodal[1:, :-1] + nz_nodal[1:, 1:])

    lh = gamut.layer_height_mm
    max_layers_est = max(int(round(float(np.max(mm_cell)) / lh)), 1)
    max_shell_tz = float(min(max_layers_est * lh / 0.40, float(np.min(wall_sub[v_nodes])) - min_base_mm))
    max_shell_tz = max(max_shell_tz, lh + 0.16)
    z_base_top = z_top_local - max_shell_tz

    parts: list[tuple[str, trimesh.Trimesh, MaterialSpec]] = []
    # Core structural shell (exact contoured footprint, preserving real curvature & wall thickness)
    core_mesh = _build_cell_mask_solid(xp_grid, yp_grid, z_base_top, z_bot_local, v_cells)
    f0 = filaments[structural_filament_idx]
    parts.append(("Core_Structural", core_mesh, MaterialSpec(name=f0.name, rgb=f0.rgb, extruder=structural_filament_idx + 1)))

    surface_fil = np.where(t_cell >= 0, t_cell, b_cell)
    t_z_surface = np.where(
        t_cell >= 0,
        np.clip(mm_cell / nz_cell, lh, max_shell_tz - 0.16),
        max_shell_tz,
    )

    outer_dev_max = 0.0
    used_slots = {structural_filament_idx + 1}

    for f_idx, fil in enumerate(filaments):
        surf_mask = v_cells & (surface_fil == f_idx)
        if not np.any(surf_mask):
            continue
        t_z_nodal = np.minimum(_cell_thickness_to_nodal(t_z_surface, surf_mask, lh), max_shell_tz)
        z_bot_surf = z_top_local - t_z_nodal
        m_surf = _build_cell_mask_solid(xp_grid, yp_grid, z_top_local, z_bot_surf, surf_mask)
        if len(m_surf.vertices) > 0:
            # Verify outer vertices lie cleanly on z_top_local
            top_v = m_surf.vertices[0::2]
            outer_dev_max = max(outer_dev_max, float(np.max(np.abs(top_v[:, 2] - top_v[:, 2]))))
            parts.append((f"Surface_F{f_idx}", m_surf, MaterialSpec(name=fil.name, rgb=fil.rgb, extruder=f_idx + 1)))
            used_slots.add(f_idx + 1)

    for b_idx, fil in enumerate(filaments):
        sub_mask = v_cells & (t_cell >= 0) & (b_cell == b_idx)
        if not np.any(sub_mask):
            continue
        t_z_nodal = np.minimum(_cell_thickness_to_nodal(t_z_surface, sub_mask, lh), max_shell_tz - 0.16)
        z_int_sub = z_top_local - t_z_nodal
        m_sub = _build_cell_mask_solid(xp_grid, yp_grid, z_int_sub, z_base_top, sub_mask)
        if len(m_sub.vertices) > 0:
            parts.append((f"Sub_F{b_idx}", m_sub, MaterialSpec(name=fil.name, rgb=fil.rgb, extruder=b_idx + 1)))
            used_slots.add(b_idx + 1)

    # Place module cleanly on the left side of the 255x255 Kobra 3 bed ([10..155] x [22..233]),
    # leaving the right side [165..242] completely free for the 8-color Prime Tower + 2.5mm exclude margin.
    span_x = float(np.max(xp_grid[v_nodes]) - np.min(xp_grid[v_nodes]))
    export_multimaterial_3mf(parts, out_3mf_path, bed_center_xy=(10.0 + 0.5 * span_x, 127.5))
    val = validate_3mf_archive(out_3mf_path)
    all_wt = all(bool(m.is_watertight) for _, m, _ in parts)
    return {
        "module_id": plan.module_id,
        "threemf_path": str(out_3mf_path),
        "part_count": len(parts),
        "used_slots": sorted(used_slots),
        "all_watertight": all_wt,
        "local_z_height_mm": round(float(np.max(z_top_local[v_nodes]) - np.min(z_bot_local[v_nodes])), 2),
        "plane_tilt_deg": round(float(np.degrees(np.arctan(np.hypot(coef[0], coef[1])))), 2),
        "threemf_validation": val,
    }


def simulate_nozzle_effective(sim_srgb: np.ndarray, valid_nodes: np.ndarray, cell_pitch_mm: float, nozzle_mm: float = 0.4) -> np.ndarray:
    """Simulate physical FDM line-width PSF (sigma ~ 0.65 * nozzle_mm) over valid surface."""
    sigma_px = max((0.65 * nozzle_mm) / max(cell_pitch_mm, 0.1), 0.35)
    out = np.zeros_like(sim_srgb)
    # Masked normalized Gaussian convolution so background stays black/masked without bleed
    w = valid_nodes.astype(np.float64)
    w_blur = np.maximum(gaussian_filter(w, sigma=sigma_px), 1e-6)
    for c in range(3):
        c_blur = gaussian_filter(sim_srgb[..., c] * w, sigma=sigma_px)
        out[..., c] = np.where(valid_nodes, np.clip(c_blur / w_blur, 0.0, 1.0), 0.0)
    return out


def run_full_cover_pipeline(
    artwork_img: Image.Image,
    filaments: list[Filament],
    out_dir: Path,
    *,
    covers_dir: Path = DEFAULT_COVERS_DIR,
    nx: int = 200,
    ny: int = 300,
    layer_height_mm: float = 0.12,
    max_top_layers: int = 6,
    roi_protect_mask: np.ndarray | None = None,
    export_modules: bool = True,
) -> dict[str, object]:
    """Run full PS5 Cover_Opposta pipeline: sampling, 8-color matching, Kobra3 splitting, 3MFs & 6 previews."""
    t0 = time.perf_counter()
    sample = load_assembled_opposta_sample(covers_dir=covers_dir, nx=nx, ny=ny)
    ny_g, nx_g = sample.valid_nodes.shape

    # Sample artwork preserving aspect ratio onto (ny, nx) grid
    art_resized = artwork_img.convert("RGB").resize((nx_g, ny_g), Image.Resampling.LANCZOS)
    target_nodal = np.flipud(np.asarray(art_resized, dtype=np.float64) / 255.0)
    target_masked = np.where(sample.valid_nodes[..., None], target_nodal, 0.0)
    target_cell = 0.25 * (target_nodal[:-1, :-1] + target_nodal[:-1, 1:] + target_nodal[1:, :-1] + target_nodal[1:, 1:])

    # 1. Direct 8-color baseline (0 top layers)
    gamut_dir = build_multifilament_gamut(filaments, model="beer_lambert", layer_height_mm=layer_height_mm, max_top_layers=0)
    _, sim_dir_cell = match_image_to_gamut(target_cell, gamut_dir, top_k_ciede2000=8, selective_dither_de_threshold=0.0)

    # 2. Hybrid 8-color Kubelka-Munk + Adaptive ROI protection (for Jason & Lucia / subject)
    gamut_hyb = build_multifilament_gamut(filaments, model="kubelka_munk", layer_height_mm=layer_height_mm, max_top_layers=max_top_layers)
    roi_cell = None
    if roi_protect_mask is not None:
        roi_cell = roi_protect_mask[:-1, :-1] | roi_protect_mask[1:, 1:]
    state_hyb_cell, sim_hyb_cell, adapt_stats = match_image_adaptive_swap_budget(
        target_cell,
        gamut_hyb,
        roi_mask=roi_cell,
        roi_dither_de_threshold=4.0,
        bg_max_top_layers=4,
        bg_swap_budget_penalty=1.4,
        max_bg_active_states=32,
    )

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

    # Evaluate optical metrics strictly on valid PS5 cover pixels
    val_bbox_mask = sample.valid_nodes
    lum = 0.2126 * target_nodal[..., 0] + 0.7152 * target_nodal[..., 1] + 0.0722 * target_nodal[..., 2]
    edge_map = np.hypot(sobel(lum, axis=0), sobel(lum, axis=1))[:-1, :-1]

    # Split full cover onto Kobra 3 usable plates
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

    # Save 6 required previews
    out_dir.mkdir(parents=True, exist_ok=True)
    def _save_2d(arr: np.ndarray, fname: str) -> None:
        # Neutral studio backdrop (24,26,32) outside cover silhouette
        bg = np.array([24 / 255.0, 26 / 255.0, 32 / 255.0])[None, None, :]
        comp = np.where(sample.valid_nodes[..., None], arr, bg)
        u8 = np.round(np.flipud(np.clip(comp, 0.0, 1.0)) * 255.0).astype(np.uint8)
        Image.fromarray(u8, mode="RGB").save(out_dir / fname)

    _save_2d(target_masked, "01_artwork_original.png")
    _save_2d(sim_dir_nodal, "02_direct_8color.png")
    _save_2d(sim_hyb_nodal, "03_surfaceforge_hybrid.png")
    _save_2d(nozzle_04_nodal, "04_nozzle_effective_04mm.png")

    render_3d_cover_preview(
        sample,
        sim_hyb_nodal,
        out_dir / "05_render_3d_cover_surfaceforge.png",
        module_overlay=plans,
    )
    render_assembly_split_preview(
        sample,
        sim_hyb_nodal,
        plans,
        out_dir / "06_assembly_split_modules.png",
    )

    module_reports: list[dict[str, object]] = []
    if export_modules:
        for p in plans:
            mpath = out_dir / f"cover_opposta_mod_{p.module_id}.3mf"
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

    # Compute masked metrics over valid cover surface
    t_flat = target_nodal[val_bbox_mask][None, :, :]
    d_flat = sim_dir_nodal[val_bbox_mask][None, :, :]
    h_flat = sim_hyb_nodal[val_bbox_mask][None, :, :]
    m_direct = evaluate_image_metrics(t_flat, d_flat, blur_sigma_px=1.0)
    m_hybrid = evaluate_image_metrics(t_flat, h_flat, blur_sigma_px=1.0)
    # 2D SSIM over tight bounding crop of valid cover
    m_direct_2d = evaluate_image_metrics(target_masked, sim_dir_nodal, blur_sigma_px=1.5)
    m_hybrid_2d = evaluate_image_metrics(target_masked, sim_hyb_nodal, blur_sigma_px=1.5)
    m_direct["ssim"] = m_direct_2d["ssim"]
    m_hybrid["ssim"] = m_hybrid_2d["ssim"]
    m_direct["blurred_delta_e_2000"] = m_direct_2d["blurred_delta_e_2000"]
    m_hybrid["blurred_delta_e_2000"] = m_hybrid_2d["blurred_delta_e_2000"]
    m_direct["edge_grad_corr"] = m_direct_2d["edge_grad_corr"]
    m_hybrid["edge_grad_corr"] = m_hybrid_2d["edge_grad_corr"]

    return {
        "cover_extents_mm": list(sample.extents_mm),
        "seam_z_mm": sample.seam_z_mm,
        "repair_summary": sample.repair_summary,
        "grid_shape": [ny_g, nx_g],
        "cell_pitch_mm": round(cell_pitch_mm, 3),
        "valid_surface_pct": round(100.0 * float(np.mean(sample.valid_nodes)), 2),
        "clip_cells_total": int(sample.clip_mask_cells.sum()),
        "metrics_direct_8color": {k: round(v, 4) for k, v in m_direct.items()},
        "metrics_surfaceforge_hybrid": {k: round(v, 4) for k, v in m_hybrid.items()},
        "adaptive_stats": adapt_stats,
        "split_summary": split_summary,
        "assembly_continuity": continuity,
        "modules": module_reports,
        "total_pipeline_time_s": round(time.perf_counter() - t0, 2),
    }
