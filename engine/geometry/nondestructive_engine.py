"""Non-Destructive Surface Engine (Phase 6 Priority 1 & 2).

Core principle: NEVER reconstruct the entire object via heightfield.
Keep the original 3D CAD mesh intact as the load-bearing structure, subtract ONLY
the local decorative pocket (respecting ProtectedGeometryMask & MinimumStructuralWall)
via exact topological boolean operations (manifold3d), and intersect multi-material
optical volumes directly with the original CAD mesh so:
  - Exterior contours, holes, fillets, and curvature match the CAD mesh 100%;
  - Rear clips, hooks, ribs, undercuts, internal walls, and slots stay 100% intact;
  - StructuralCore and Surface/Sub materials are mathematically complementary (0 overlap).
Supports arbitrary meshes (planar/curved along +X/-X/+Y/-Y/+Z/-Z AND cylindrical radial).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import time
import manifold3d as m3d
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
import trimesh

from engine.export.threemf import MaterialSpec, export_multimaterial_3mf, validate_3mf_archive
from engine.geometry.conformal_layers import _build_cell_mask_solid, _cell_thickness_to_nodal, compute_surface_normals
from engine.geometry.full_cover_engine import _conservative_cleanup_mesh
from engine.optics.beer_lambert import Filament
from engine.optics.metrics import evaluate_image_metrics
from engine.optics.multifilament import (
    build_multifilament_gamut,
    match_image_adaptive_swap_budget,
    match_image_direct_bg_optical_roi,
    match_image_to_gamut,
)


@dataclass
class ProtectedGeometryMask:
    """Regions where the original CAD geometry MUST remain untouched by decoration."""

    protected_boxes_min_max: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = field(default_factory=list)
    min_structural_wall_mm: float = 1.60
    protect_multi_hit_rear: bool = True
    protect_low_thickness_fallback: str = "direct_color"  # "direct_color" | "exclude"


@dataclass
class PaintableSurfaceMask:
    """Defines which exterior surface of an arbitrary mesh receives optical decoration."""

    mode: str = "+Z"  # "+Z" | "-Z" | "+X" | "-X" | "+Y" | "-Y" | "cylindrical_radial"
    min_normal_cos: float = 0.25
    uv_bounds: tuple[float, float, float, float] | None = None  # optional clip (u0, u1, v0, v1) in [0,1]


@dataclass
class NonDestructiveResult:
    """Complete verified output of Non-Destructive Surface Painting."""

    original_manifold: m3d.Manifold
    core_manifold: m3d.Manifold
    material_manifolds: dict[int, m3d.Manifold]  # 0-based filament idx -> Manifold
    meshes: dict[str, tuple[trimesh.Trimesh, int]]  # part_name -> (trimesh, 0-based filament idx)
    simulated_srgb: np.ndarray
    target_srgb: np.ndarray
    metrics: dict[str, float]
    collision_audit: dict[str, object]
    thickness_audit: dict[str, object]
    used_filament_indices: list[int]
    solve_time_s: float


def trimesh_to_manifold(mesh: trimesh.Trimesh, allow_repair: bool = True) -> m3d.Manifold:
    """Convert a Trimesh to an exact Manifold3D solid."""
    m = mesh
    if allow_repair and not m.is_watertight:
        m, _ = _conservative_cleanup_mesh(m, min_component_faces=32)
    mesh_obj = m3d.Mesh(
        vert_properties=np.asarray(m.vertices, dtype=np.float32),
        tri_verts=np.asarray(m.faces, dtype=np.uint32),
    )
    mesh_obj.merge()
    mf = m3d.Manifold(mesh_obj)
    if mf.status() != m3d.Error.NoError:
        # Attempt gentle winding/hole repair only if raw conversion failed
        c = m.copy()
        trimesh.repair.fix_inversion(c)
        trimesh.repair.fix_winding(c)
        c.fill_holes()
        mesh_obj2 = m3d.Mesh(
            vert_properties=np.asarray(c.vertices, dtype=np.float32),
            tri_verts=np.asarray(c.faces, dtype=np.uint32),
        )
        mesh_obj2.merge()
        mf = m3d.Manifold(mesh_obj2)
        if mf.status() != m3d.Error.NoError:
            raise ValueError(f"Mesh could not form a valid manifold solid: status={mf.status()}")
    return mf


def manifold_to_trimesh(mf: m3d.Manifold) -> trimesh.Trimesh:
    """Convert a Manifold3D solid back into a clean Trimesh."""
    if mf.is_empty():
        return trimesh.Trimesh()
    mesh_obj = mf.to_mesh()
    verts = np.asarray(mesh_obj.vert_properties[:, :3], dtype=np.float64)
    faces = np.asarray(mesh_obj.tri_verts, dtype=np.int64)
    return trimesh.Trimesh(vertices=verts, faces=faces, process=False)


def _axis_basis(mode: str) -> tuple[int, int, int, float]:
    """Return (u_idx, v_idx, depth_idx, ray_sign) for planar/curved projection axes."""
    mapping = {
        "+Z": (0, 1, 2, -1.0),
        "-Z": (0, 1, 2, 1.0),
        "+X": (1, 2, 0, -1.0),
        "-X": (1, 2, 0, 1.0),
        "+Y": (0, 2, 1, -1.0),
        "-Y": (0, 2, 1, 1.0),
    }
    if mode not in mapping:
        raise ValueError(f"Unsupported surface mode {mode!r}")
    return mapping[mode]


def _lift_local_grid_to_cad(
    u_grid: np.ndarray,
    v_grid: np.ndarray,
    depth_grid: np.ndarray,
    mode: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map local (u, v, depth) grid back to global (X, Y, Z) CAD coordinates."""
    if mode == "cylindrical_radial":
        # u = theta (rad), v = z (mm), depth = radius r (mm)
        x = depth_grid * np.cos(u_grid)
        y = depth_grid * np.sin(u_grid)
        z = v_grid
        return x, y, z
    ui, vi, di, _ = _axis_basis(mode)
    coords = [None, None, None]
    coords[ui] = u_grid
    coords[vi] = v_grid
    coords[di] = depth_grid
    return coords[0], coords[1], coords[2]  # type: ignore[return-value]


def _build_masked_grid_solid_cad(
    u_grid: np.ndarray,
    v_grid: np.ndarray,
    d_outer: np.ndarray,
    d_inner: np.ndarray,
    mask: np.ndarray,
    mode: str,
) -> trimesh.Trimesh:
    """Build watertight solid in CAD coords from local (u, v, d_outer, d_inner) surfaces."""
    if mode != "cylindrical_radial":
        # Reuse proven saddle-safe _build_cell_mask_solid in local (u, v, d) space, then permute axes to CAD (X,Y,Z)!
        sign = _axis_basis(mode)[3]
        if sign < 0:
            z_top, z_bot = d_outer, d_inner
        else:
            z_top, z_bot = -d_outer, -d_inner
        m_local = _build_cell_mask_solid(u_grid, v_grid, z_top, z_bot, mask)
        if len(m_local.vertices) == 0:
            return m_local
        verts_local = m_local.vertices
        ui, vi, di, ray_sign = _axis_basis(mode)
        d_vals = verts_local[:, 2] if ray_sign < 0 else -verts_local[:, 2]
        cad_verts = np.zeros_like(verts_local)
        cad_verts[:, ui] = verts_local[:, 0]
        cad_verts[:, vi] = verts_local[:, 1]
        cad_verts[:, di] = d_vals
        out = trimesh.Trimesh(vertices=cad_verts, faces=m_local.faces.copy(), process=False)
        out.fix_normals()
        return out

    # Cylindrical radial sector solid: u = theta, v = z, outer r > inner r
    m_local = _build_cell_mask_solid(u_grid, v_grid, d_outer, d_inner, mask)
    if len(m_local.vertices) == 0:
        return m_local
    th = m_local.vertices[:, 0]
    zv = m_local.vertices[:, 1]
    rv = m_local.vertices[:, 2]
    cad_verts = np.column_stack([rv * np.cos(th), rv * np.sin(th), zv])
    out = trimesh.Trimesh(vertices=cad_verts, faces=m_local.faces.copy(), process=False)
    out.fix_normals()
    return out


def verify_nondestructive_complementary(
    orig_mf: m3d.Manifold,
    core_mf: m3d.Manifold,
    material_mfs: dict[int, m3d.Manifold],
    protected_boxes: list[tuple[tuple[float, float, float], tuple[float, float, float]]] | None = None,
) -> dict[str, object]:
    """Verify 100% volumetric complementarity, zero material overlap, and exact protected-zone retention."""
    orig_vol = float(orig_mf.volume())
    core_vol = float(core_mf.volume())
    mat_vols = {idx: float(mf.volume()) for idx, mf in material_mfs.items() if not mf.is_empty()}
    total_mat_vol = sum(mat_vols.values())
    combined_vol = core_vol + total_mat_vol
    vol_diff_pct = 100.0 * abs(combined_vol - orig_vol) / max(orig_vol, 1e-6)

    max_core_mat_overlap = 0.0
    for idx, mf in material_mfs.items():
        if mf.is_empty():
            continue
        inter = core_mf ^ mf
        if not inter.is_empty():
            max_core_mat_overlap = max(max_core_mat_overlap, float(inter.volume()))

    max_mat_mat_overlap = 0.0
    keys = sorted(k for k, m in material_mfs.items() if not m.is_empty())
    for i, k1 in enumerate(keys):
        for k2 in keys[i + 1 :]:
            inter = material_mfs[k1] ^ material_mfs[k2]
            if not inter.is_empty():
                max_mat_mat_overlap = max(max_mat_mat_overlap, float(inter.volume()))

    protected_retention: list[dict[str, object]] = []
    min_retention_pct = 100.0
    if protected_boxes:
        for b_idx, (bmin, bmax) in enumerate(protected_boxes):
            ext = np.array(bmax) - np.array(bmin)
            cen = 0.5 * (np.array(bmax) + np.array(bmin))
            box_mf = m3d.Manifold.cube(ext.tolist(), center=True).translate(cen.tolist())
            orig_in_box = float((orig_mf ^ box_mf).volume())
            core_in_box = float((core_mf ^ box_mf).volume())
            pct = 100.0 * core_in_box / max(orig_in_box, 1e-6) if orig_in_box > 1e-6 else 100.0
            min_retention_pct = min(min_retention_pct, pct)
            protected_retention.append({
                "region_id": b_idx,
                "orig_volume_mm3": round(orig_in_box, 3),
                "core_volume_mm3": round(core_in_box, 3),
                "retained_pct": round(pct, 3),
            })

    all_clean = (
        max_core_mat_overlap < max(0.05, 1e-4 * orig_vol)
        and max_mat_mat_overlap < max(0.05, 1e-4 * orig_vol)
        and vol_diff_pct < 0.25
    )

    return {
        "original_volume_cm3": round(orig_vol / 1000.0, 4),
        "structural_core_volume_cm3": round(core_vol / 1000.0, 4),
        "decorative_materials_volume_cm3": round(total_mat_vol / 1000.0, 4),
        "volume_conservation_error_pct": round(vol_diff_pct, 4),
        "max_core_material_overlap_mm3": round(max_core_mat_overlap, 5),
        "max_material_material_overlap_mm3": round(max_mat_mat_overlap, 5),
        "min_protected_region_retention_pct": round(min_retention_pct, 3),
        "protected_regions": protected_retention,
        "collision_free_and_complementary": bool(all_clean),
    }


def apply_nondestructive_surface_painting(
    original_mesh: trimesh.Trimesh,
    image: Image.Image,
    filaments: list[Filament],
    *,
    paint_mask: PaintableSurfaceMask = PaintableSurfaceMask(),
    protected_mask: ProtectedGeometryMask = ProtectedGeometryMask(),
    optical_model: str = "kubelka_munk",
    matching_mode: str = "hybrid_adaptive_roi",  # direct | optical_conformal | hybrid | hybrid_adaptive_roi | direct_bg_optical_roi
    layer_height_mm: float = 0.12,
    max_top_layers: int = 5,
    selective_dither_de: float = 3.5,
    nx: int = 120,
    ny: int = 120,
    roi_mask_nodes: np.ndarray | None = None,
    orig_manifold: m3d.Manifold | None = None,
) -> NonDestructiveResult:
    """Apply conformal 1..8 filament decoration non-destructively onto any arbitrary CAD mesh."""
    t0 = time.perf_counter()
    orig_mf = orig_manifold if orig_manifold is not None else trimesh_to_manifold(original_mesh)
    mesh_for_ray = manifold_to_trimesh(orig_mf) if not original_mesh.is_watertight else original_mesh
    bmin, bmax = mesh_for_ray.bounds

    # 1. Sample rays across surface bounds (planar/curved or cylindrical radial)
    if paint_mask.mode == "cylindrical_radial":
        r_max = float(np.max(np.hypot(mesh_for_ray.vertices[:, :2][:, 0], mesh_for_ray.vertices[:, :2][:, 1]))) + 10.0
        us = np.linspace(-np.pi * 0.96, np.pi * 0.96, nx, dtype=np.float64)
        vs = np.linspace(float(bmin[2]) - 0.2, float(bmax[2]) + 0.2, ny, dtype=np.float64)
        u_grid, v_grid = np.meshgrid(us, vs)
        origins = np.column_stack([r_max * np.cos(u_grid.ravel()), r_max * np.sin(u_grid.ravel()), v_grid.ravel()])
        dirs = np.column_stack([-np.cos(u_grid.ravel()), -np.sin(u_grid.ravel()), np.zeros(u_grid.size)])
    else:
        ui, vi, di, ray_sign = _axis_basis(paint_mask.mode)
        u0_b, u1_b = float(bmin[ui]), float(bmax[ui])
        v0_b, v1_b = float(bmin[vi]), float(bmax[vi])
        if paint_mask.uv_bounds is not None:
            fu0, fu1, fv0, fv1 = paint_mask.uv_bounds
            u0, u1 = u0_b + fu0 * (u1_b - u0_b), u0_b + fu1 * (u1_b - u0_b)
            v0, v1 = v0_b + fv0 * (v1_b - v0_b), v0_b + fv1 * (v1_b - v0_b)
        else:
            u0, u1, v0, v1 = u0_b - 0.5, u1_b + 0.5, v0_b - 0.5, v1_b + 0.5
        us = np.linspace(u0, u1, nx, dtype=np.float64)
        vs = np.linspace(v0, v1, ny, dtype=np.float64)
        u_grid, v_grid = np.meshgrid(us, vs)

        start_d = float(bmax[di]) + 15.0 if ray_sign < 0 else float(bmin[di]) - 15.0
        origins = np.zeros((u_grid.size, 3), dtype=np.float64)
        origins[:, ui] = u_grid.ravel()
        origins[:, vi] = v_grid.ravel()
        origins[:, di] = start_d
        dirs = np.zeros((u_grid.size, 3), dtype=np.float64)
        dirs[:, di] = ray_sign

    locs, rids, tri_ids = mesh_for_ray.ray.intersects_location(origins, dirs, multiple_hits=True)
    buckets: dict[int, list[tuple[float, np.ndarray, np.ndarray]]] = defaultdict(list)
    for loc, rid, tid in zip(locs, rids, tri_ids):
        if paint_mask.mode == "cylindrical_radial":
            proj_d = float(np.hypot(loc[0], loc[1]))
            out_dir = np.array([loc[0], loc[1], 0.0]) / max(proj_d, 1e-8)
            dot_n = float(np.dot(mesh_for_ray.face_normals[int(tid)], out_dir))
            score = proj_d
        else:
            ui, vi, di, ray_sign = _axis_basis(paint_mask.mode)
            proj_d = float(loc[di])
            dot_n = float(mesh_for_ray.face_normals[int(tid)][di] * (-ray_sign))
            score = -proj_d * ray_sign  # largest along outward surface normal
        buckets[int(rid)].append((score, proj_d, dot_n, loc))

    d_outer = np.full(u_grid.size, np.nan, dtype=np.float64)
    d_inner = np.full(u_grid.size, np.nan, dtype=np.float64)
    normal_cos = np.zeros(u_grid.size, dtype=np.float64)
    outer_pts = np.full((u_grid.size, 3), np.nan, dtype=np.float64)
    hit_counts = np.zeros(u_grid.size, dtype=np.int32)

    for rid, items in buckets.items():
        items_s = sorted(items, key=lambda x: x[0], reverse=True)
        hit_counts[rid] = len(items_s)
        d_outer[rid] = items_s[0][1]
        normal_cos[rid] = max(0.0, items_s[0][2])
        outer_pts[rid] = items_s[0][3]
        d_inner[rid] = items_s[1][1] if len(items_s) >= 2 else items_s[0][1] - 3.0

    valid_nodes = np.isfinite(d_outer).reshape(ny, nx)
    d_outer_g = d_outer.reshape(ny, nx)
    d_inner_g = d_inner.reshape(ny, nx)
    wall_g = np.where(valid_nodes, np.abs(d_outer_g - d_inner_g), 0.0)
    ncos_g = normal_cos.reshape(ny, nx)

    # 2. Protected Geometry Mask evaluation on CAD points
    prot_nodes = np.zeros((ny, nx), dtype=bool)
    if protected_mask.protected_boxes_min_max:
        pts_flat = outer_pts.reshape(ny, nx, 3)
        for pmin, pmax in protected_mask.protected_boxes_min_max:
            inside = (
                valid_nodes
                & (pts_flat[..., 0] >= pmin[0]) & (pts_flat[..., 0] <= pmax[0])
                & (pts_flat[..., 1] >= pmin[1]) & (pts_flat[..., 1] <= pmax[1])
                & (pts_flat[..., 2] >= pmin[2]) & (pts_flat[..., 2] <= pmax[2])
            )
            prot_nodes |= inside

    # Steep overhangs below min_normal_cos also stay unprotected from fragile cutting -> protected
    paint_nodes = valid_nodes & (~prot_nodes) & (ncos_g >= paint_mask.min_normal_cos)
    # 3. Local Thickness Analysis & Minimum Structural Wall Check
    req_opt_depth = min(max_top_layers * layer_height_mm / 0.55, 1.25)
    min_wall = protected_mask.min_structural_wall_mm
    thin_nodes = paint_nodes & (wall_g < (min_wall + 0.24))
    moderate_thin_nodes = paint_nodes & (~thin_nodes) & (wall_g < (min_wall + req_opt_depth))
    if protected_mask.protect_low_thickness_fallback == "exclude":
        paint_nodes = paint_nodes & (~thin_nodes)

    paint_cells = paint_nodes[:-1, :-1] & paint_nodes[:-1, 1:] & paint_nodes[1:, :-1] & paint_nodes[1:, 1:]
    direct_fb_cells = (
        (thin_nodes[:-1, :-1] | thin_nodes[:-1, 1:] | thin_nodes[1:, :-1] | thin_nodes[1:, 1:]
         | moderate_thin_nodes[:-1, :-1] | moderate_thin_nodes[:-1, 1:] | moderate_thin_nodes[1:, :-1] | moderate_thin_nodes[1:, 1:])
        & paint_cells
    )

    # Fill NaN exterior depths solely so adjacent valid edge triangles interpolate cleanly (boolean clip cuts exact CAD contour!)
    if np.any(valid_nodes) and not np.all(valid_nodes):
        _, idx = distance_transform_edt(~valid_nodes, return_indices=True)
        d_outer_f = d_outer_g[tuple(idx)]
        wall_f = wall_g[tuple(idx)]
    else:
        d_outer_f = np.nan_to_num(d_outer_g, nan=0.0)
        wall_f = np.nan_to_num(wall_g, nan=min_wall + req_opt_depth)

    # 4. Optical color matching
    rgb_img = image.convert("RGB").resize((nx, ny), Image.Resampling.LANCZOS)
    target_nodal = np.flipud(np.asarray(rgb_img, dtype=np.float64) / 255.0)
    target_cell = 0.25 * (target_nodal[:-1, :-1] + target_nodal[:-1, 1:] + target_nodal[1:, :-1] + target_nodal[1:, 1:])

    eff_layers = 0 if matching_mode == "direct" else max_top_layers
    eff_model = "beer_lambert" if matching_mode in {"direct", "optical_conformal"} else optical_model
    gamut = build_multifilament_gamut(filaments, model=eff_model, layer_height_mm=layer_height_mm, max_top_layers=eff_layers)

    if matching_mode == "hybrid_adaptive_roi" and roi_mask_nodes is not None:
        roi_cell = roi_mask_nodes[:-1, :-1] | roi_mask_nodes[1:, 1:]
        state_cell, sim_cell, _ = match_image_adaptive_swap_budget(target_cell, gamut, roi_mask=roi_cell, roi_dither_de_threshold=selective_dither_de)
    elif matching_mode == "direct_bg_optical_roi" and roi_mask_nodes is not None:
        roi_cell = roi_mask_nodes[:-1, :-1] | roi_mask_nodes[1:, 1:]
        state_cell, sim_cell, _ = match_image_direct_bg_optical_roi(target_cell, gamut, roi_mask=roi_cell, roi_dither_de_threshold=selective_dither_de)
    else:
        dither = selective_dither_de if matching_mode in {"hybrid", "hybrid_adaptive_roi"} else 0.0
        state_cell, sim_cell = match_image_to_gamut(target_cell, gamut, selective_dither_de_threshold=dither)

    # Apply direct-color fallback on thin wall regions that cannot safely hold deep optical pockets
    if np.any(direct_fb_cells) and protected_mask.protect_low_thickness_fallback == "direct_color":
        # Direct Lab nearest solid base assignment for thin walls
        from engine.optics.metrics import delta_e_2000
        solid_ids = np.where(gamut.top_idx < 0)[0]
        from engine.optics.beer_lambert import linear_rgb_to_lab, srgb_to_linear
        fb_lab = linear_rgb_to_lab(srgb_to_linear(target_cell[direct_fb_cells]))
        de_s = delta_e_2000(fb_lab[:, None, :], gamut.lab[solid_ids][None, :, :])
        fb_solids = solid_ids[np.argmin(de_s, axis=1)]
        st_flat = state_cell.copy()
        st_flat[direct_fb_cells] = fb_solids
        state_cell = st_flat
        sim_cell = gamut.srgb[state_cell]

    b_cell = gamut.base_idx[state_cell]
    t_cell = gamut.top_idx[state_cell]
    mm_cell = gamut.top_mm[state_cell]

    # 5. Construct exact pocket & material volumes extending slightly (+0.8 mm) OUTSIDE CAD outer surface
    # so BooleanIntersection(Vol, orig_mf) trims seamlessly onto original CAD faces, holes & borders!
    sign = 1.0 if paint_mask.mode == "cylindrical_radial" else (-_axis_basis(paint_mask.mode)[3])
    overshoot = 0.80

    # Local max available depth per node without ever piercing minimum structural wall
    avail_depth_g = np.maximum(wall_f - min_wall, 0.24)
    pocket_depth_g = np.minimum(avail_depth_g, req_opt_depth)
    d_outside = d_outer_f + sign * overshoot
    d_pocket_bot = d_outer_f - sign * pocket_depth_g

    pocket_raw_trimesh = _build_masked_grid_solid_cad(u_grid, v_grid, d_outside, d_pocket_bot, paint_cells, paint_mask.mode)
    pocket_raw_mf = trimesh_to_manifold(pocket_raw_trimesh, allow_repair=False) if len(pocket_raw_trimesh.faces) > 0 else m3d.Manifold()

    # Exact Non-Destructive Boolean Subtraction -> Core preserves 100% of clips, ribs, undercuts, holes!
    core_mf = orig_mf - pocket_raw_mf

    # Build Surface and Substrate material partitions inside pocket_raw_mf and intersect with orig_mf
    surface_fil = np.where(t_cell >= 0, t_cell, b_cell)
    ncos_cell = 0.25 * (ncos_g[:-1, :-1] + ncos_g[:-1, 1:] + ncos_g[1:, :-1] + ncos_g[1:, 1:])
    ncos_cell = np.clip(ncos_cell, 0.40, 1.0)
    avail_cell = np.minimum(0.25 * (avail_depth_g[:-1, :-1] + avail_depth_g[:-1, 1:] + avail_depth_g[1:, :-1] + avail_depth_g[1:, 1:]), req_opt_depth)
    t_surf_cell = np.where(
        t_cell >= 0,
        np.clip(mm_cell / ncos_cell, layer_height_mm, np.maximum(avail_cell - 0.12, layer_height_mm)),
        avail_cell,
    )

    mat_raw: dict[int, list[m3d.Manifold]] = defaultdict(list)
    # Also track any uncovered pocket residuals due to slight nodal smoothing -> assign to base filament 0
    assigned_pocket_union = m3d.Manifold()

    for f_idx in range(len(filaments)):
        sm = paint_cells & (surface_fil == f_idx)
        if np.any(sm):
            tz_n = np.minimum(_cell_thickness_to_nodal(t_surf_cell, sm, layer_height_mm), pocket_depth_g)
            d_surf_bot = d_outer_f - sign * tz_n
            m_s = _build_masked_grid_solid_cad(u_grid, v_grid, d_outside, d_surf_bot, sm, paint_mask.mode)
            if len(m_s.faces) > 0:
                mf_s = trimesh_to_manifold(m_s, allow_repair=False) ^ orig_mf
                if not mf_s.is_empty():
                    mat_raw[f_idx].append(mf_s)
                    assigned_pocket_union += mf_s

    for b_idx in range(len(filaments)):
        bm = paint_cells & (t_cell >= 0) & (b_cell == b_idx)
        if np.any(bm):
            tz_n = np.minimum(_cell_thickness_to_nodal(t_surf_cell, bm, layer_height_mm), np.maximum(pocket_depth_g - 0.12, 0.08))
            d_int = d_outer_f - sign * tz_n
            m_b = _build_masked_grid_solid_cad(u_grid, v_grid, d_int, d_pocket_bot, bm, paint_mask.mode)
            if len(m_b.faces) > 0:
                mf_b = trimesh_to_manifold(m_b, allow_repair=False) ^ orig_mf
                # Subtract already assigned upper surface parts to guarantee 0.0 overlap
                if not mf_b.is_empty():
                    mf_b = mf_b - assigned_pocket_union
                if not mf_b.is_empty():
                    mat_raw[b_idx].append(mf_b)
                    assigned_pocket_union += mf_b

    # Any microscopic gap between pocket_raw_mf and assigned_pocket_union stays cleanly in Core
    pocket_inside_cad = pocket_raw_mf ^ orig_mf
    leftover = pocket_inside_cad - assigned_pocket_union
    if not leftover.is_empty():
        core_mf = core_mf + leftover

    material_manifolds: dict[int, m3d.Manifold] = {}
    meshes: dict[str, tuple[trimesh.Trimesh, int]] = {}
    meshes["StructuralCore_F0"] = (manifold_to_trimesh(core_mf), 0)
    used_fils = {0}

    for f_idx, mlist in sorted(mat_raw.items()):
        comb = mlist[0]
        for extra in mlist[1:]:
            comb = comb + extra
        # Ensure strict mutual exclusion against StructuralCore
        comb = comb - core_mf
        if not comb.is_empty() and float(comb.volume()) > 1e-4:
            material_manifolds[f_idx] = comb
            meshes[f"Decor_F{f_idx}"] = (manifold_to_trimesh(comb), f_idx)
            used_fils.add(f_idx)

    collision_audit = verify_nondestructive_complementary(
        orig_mf, core_mf, material_manifolds, protected_boxes=protected_mask.protected_boxes_min_max
    )

    sim_nodal = np.zeros_like(target_nodal)
    sim_nodal[:-1, :-1] = sim_cell
    sim_nodal[-1, :-1] = sim_cell[-1, :]
    sim_nodal[:-1, -1] = sim_cell[:, -1]
    sim_nodal[-1, -1] = sim_cell[-1, -1]
    t_val = target_nodal[paint_nodes][None, :, :] if np.any(paint_nodes) else target_nodal
    s_val = sim_nodal[paint_nodes][None, :, :] if np.any(paint_nodes) else sim_nodal
    metrics = evaluate_image_metrics(t_val, s_val, blur_sigma_px=1.0)
    metrics["ssim"] = evaluate_image_metrics(
        np.where(paint_nodes[..., None], target_nodal, 0.0),
        np.where(paint_nodes[..., None], sim_nodal, 0.0),
        blur_sigma_px=1.5,
    )["ssim"]

    thickness_audit = {
        "valid_surface_cells": int(paint_cells.sum()),
        "thin_wall_fallback_cells": int(direct_fb_cells.sum()),
        "thin_wall_excluded_cells": int((thin_nodes & valid_nodes).sum()) if protected_mask.protect_low_thickness_fallback == "exclude" else 0,
        "fallback_mode": protected_mask.protect_low_thickness_fallback,
        "min_structural_wall_mm": min_wall,
        "wall_thickness_median_mm": round(float(np.median(wall_g[valid_nodes])), 3) if np.any(valid_nodes) else 0.0,
    }

    return NonDestructiveResult(
        original_manifold=orig_mf,
        core_manifold=core_mf,
        material_manifolds=material_manifolds,
        meshes=meshes,
        simulated_srgb=sim_nodal,
        target_srgb=target_nodal,
        metrics={k: round(v, 4) for k, v in metrics.items()},
        collision_audit=collision_audit,
        thickness_audit=thickness_audit,
        used_filament_indices=sorted(used_fils),
        solve_time_s=round(time.perf_counter() - t0, 3),
    )


def split_nondestructive_module_to_bed(
    result: NonDestructiveResult,
    filaments: list[Filament],
    y_bounds_mm: tuple[float, float],
    z_bounds_mm: tuple[float, float],
    out_3mf_path: Path,
    *,
    prune_unused_slots: bool = True,
) -> dict[str, object]:
    """Boolean-clip a full Non-Destructive assembly into one Kobra-3-printable module .3mf.

    Preserves 100% of rear clips/hooks/ribs inside (y_bounds, z_bounds), removes best-fit
    tilt plane so the module prints flattest on bed (Z up), and compacts slots if requested.
    """
    core_mesh_all = manifold_to_trimesh(result.core_manifold)
    bmin, bmax = core_mesh_all.bounds
    y0, y1 = y_bounds_mm
    z0, z1 = z_bounds_mm
    ext = (float(bmax[0] - bmin[0]) + 40.0, float(y1 - y0), float(z1 - z0))
    cen = (0.5 * float(bmin[0] + bmax[0]), 0.5 * (y0 + y1), 0.5 * (z0 + z1))
    clip_box = m3d.Manifold.cube(list(ext), center=True).translate(list(cen))

    mod_core_mf = result.core_manifold ^ clip_box
    mod_core_mesh = manifold_to_trimesh(mod_core_mf)

    # Fit tilt plane on exterior (+X) face vertices inside this tile so module sits horizontally on bed
    v = mod_core_mesh.vertices
    x_top_est = float(np.percentile(v[:, 0], 92))
    front_v = v[v[:, 0] >= x_top_est - 2.0]
    if len(front_v) < 6:
        front_v = v
    A = np.column_stack([front_v[:, 1], front_v[:, 2], np.ones(len(front_v))])
    coef, _, _, _ = np.linalg.lstsq(A, front_v[:, 0], rcond=None)
    tilt_rad = float(np.arctan(np.hypot(coef[0], coef[1])))

    # Rigidly rotate/orient module so best-fit outward surface normal points along +Z_bed without scaling/shearing!
    n_out = np.array([1.0, -coef[0], -coef[1]], dtype=np.float64)
    n_out /= np.linalg.norm(n_out)
    rot_mat = trimesh.geometry.align_vectors(n_out, np.array([0.0, 0.0, 1.0]))

    def _orient_mesh(m: trimesh.Trimesh) -> trimesh.Trimesh:
        mc = m.copy()
        mc.apply_transform(rot_mat)
        return mc

    core_oriented = _orient_mesh(mod_core_mesh)
    mat_oriented: list[tuple[str, trimesh.Trimesh, int]] = []
    used_indices = {0}
    for f_idx, mf in sorted(result.material_manifolds.items()):
        m_sub_mf = mf ^ clip_box
        if not m_sub_mf.is_empty() and float(m_sub_mf.volume()) > 1e-4:
            mat_oriented.append((f"Decor_F{f_idx}", _orient_mesh(manifold_to_trimesh(m_sub_mf)), f_idx))
            used_indices.add(f_idx)

    # Shift all parts together so min Z = 0 and min X/Y start near (0, 0)
    all_verts = [core_oriented.vertices] + [m.vertices for _, m, _ in mat_oriented]
    vmin = np.vstack(all_verts).min(axis=0)
    vmax = np.vstack(all_verts).max(axis=0)
    shift = np.array([-vmin[0], -vmin[1], -vmin[2]])
    core_oriented.apply_translation(shift)
    for _, m, _ in mat_oriented:
        m.apply_translation(shift)

    sorted_used = sorted(used_indices)
    remap = {orig: (i + 1 if prune_unused_slots else orig + 1) for i, orig in enumerate(sorted_used)}

    parts: list[tuple[str, trimesh.Trimesh, MaterialSpec]] = [
        ("StructuralCore_F0", core_oriented, MaterialSpec(filaments[0].name, filaments[0].rgb, remap[0]))
    ]
    for pname, m, f_idx in mat_oriented:
        fil = filaments[f_idx]
        parts.append((pname, m, MaterialSpec(fil.name, fil.rgb, remap[f_idx])))

    span_x = float(vmax[0] - vmin[0])
    span_y = float(vmax[1] - vmin[1])
    # Place module toward front-center of 250x250 bed so top-back corner remains clear for WipeTower
    bed_cy = min(125.0, 14.0 + 0.5 * span_y) if span_y <= 155.0 else 125.0
    export_multimaterial_3mf(parts, out_3mf_path, bed_center_xy=(125.0, bed_cy))
    val = validate_3mf_archive(out_3mf_path)
    return {
        "threemf_path": str(out_3mf_path),
        "part_count": len(parts),
        "active_colors": len(sorted_used),
        "used_orig_slots": [i + 1 for i in sorted_used],
        "tilt_deg": round(float(np.degrees(tilt_rad)), 2),
        "bed_bounds_mm": [round(float(vmax[0] - vmin[0]), 2), round(float(vmax[1] - vmin[1]), 2), round(float(vmax[2] - vmin[2]), 2)],
        "all_watertight": all(bool(m.is_watertight) for _, m, _ in parts),
        "threemf_validation": val,
    }
