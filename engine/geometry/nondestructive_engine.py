"""Non-Destructive Surface Engine (Phase 6 -> Phase 7 P0 Hardened).

Core invariants (P0 Gate P7-R1):
1. NEVER reconstruct the CAD object as a heightfield; preserve original CAD as StructuralCore.
2. NEVER invent wall thickness on single-hit / ambiguous rays.
3. Enforce true perpendicular structural wall thickness >= min_structural_wall_mm
   (no forced 0.24 mm carving floor when margin <= 0).
4. Subtract 3D protected_boxes volumes geometrically before any pocket subtraction.
5. Partition pocket & material solids deterministically with zero mutual overlap
   and verify unrounded symmetric difference, overlaps, protected retention, residual wall,
   and post-3MF roundtrip integrity.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import gc
import json
import logging
from pathlib import Path
import shutil
import time
import uuid
import xml.etree.ElementTree as ET
import zipfile

import manifold3d as m3d
import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, distance_transform_edt, minimum_filter
import trimesh

from engine.export.threemf import (
    MaterialSpec,
    _compact_mesh_integrity_stats,
    export_multimaterial_3mf,
    stream_parse_3mf_model,
    validate_3mf_archive,
)
from engine.geometry.conformal_layers import (
    _build_cell_mask_solid,
    _cell_thickness_to_nodal,
    compute_surface_normals,
)
from engine.geometry.full_cover_engine import _conservative_cleanup_mesh
from engine.geometry.raycast_accel import SharedMeshRaycaster
from engine.optics.beer_lambert import Filament
from engine.optics.metrics import evaluate_image_metrics
from engine.optics.multifilament import (
    build_multifilament_gamut,
    match_image_adaptive_swap_budget,
    match_image_direct_bg_optical_roi,
    match_image_to_gamut,
)
from engine.printability.plate_splitter import (
    KOBRA3_MAX_Z_MM,
    KOBRA3_USABLE_MAX_MM,
    KOBRA3_USABLE_MIN_MM,
    evaluate_plate_fit,
    verify_bed_layout_and_tower_clearance,
)
from engine.printability.printer_profile import PrinterProfile, get_printer_profile

LOGGER = logging.getLogger("surfaceforge.nondestructive")

# Strict absolute tolerances used unrounded for pass/fail geometry gates
MAX_OVERLAP_ABS_MM3: float = 1e-3
MAX_SYMMETRIC_DIFF_ABS_MM3: float = 1e-2
MAX_ROUNDTRIP_SYMMETRIC_DIFF_ABS_MM3: float = MAX_SYMMETRIC_DIFF_ABS_MM3
MIN_PROTECTED_RETENTION_PCT: float = 99.9
RESIDUAL_WALL_TOL_MM: float = 0.05
SIGNED_VOLUME_ARTIFACT_TOL_MM3: float = 1e-3


def _sanitize_signed_volume_mm3(
    raw_vol: float,
    label: str,
    *,
    neg_tol_mm3: float = SIGNED_VOLUME_ARTIFACT_TOL_MM3,
    failures: list[str] | None = None,
) -> float:
    """Clamp tiny floating-point negative manifold volumes in [-neg_tol_mm3, 0) to 0.0; fail-closed below."""
    val = float(raw_vol)
    if not np.isfinite(val):
        msg = f"{label} produced non-finite signed volume {val!r} mm3."
        if failures is not None:
            failures.append(msg)
            return val
        raise GeometryGateError(msg)
    if val < -neg_tol_mm3:
        msg = (
            f"{label} produced invalid negative signed volume {val:.6f} mm3 "
            f"< -{neg_tol_mm3} mm3 (corrupt/inverted manifold)."
        )
        if failures is not None:
            failures.append(msg)
            return val
        raise GeometryGateError(msg)
    if val < 0.0:
        return 0.0
    return val


def _check_signed_volume_constituent(
    raw_vol: float,
    label: str,
    *,
    neg_tol_mm3: float = SIGNED_VOLUME_ARTIFACT_TOL_MM3,
    failures: list[str] | None = None,
) -> tuple[float | None, bool]:
    """Validate one signed volume constituent; never let an invalid negative volume cancel another positive term."""
    val = float(raw_vol)
    if not np.isfinite(val):
        msg = f"{label} produced non-finite signed volume {val!r} mm3."
        if failures is not None:
            failures.append(msg)
        return None, False
    if val < -neg_tol_mm3:
        msg = (
            f"{label} produced invalid negative signed volume {val:.6f} mm3 "
            f"< -{neg_tol_mm3} mm3 (corrupt/inverted manifold)."
        )
        if failures is not None:
            failures.append(msg)
        return None, False
    if val < 0.0:
        return 0.0, True
    return val, True


def _combine_sym_diff_constituents(
    raw_a: float,
    raw_b: float,
    label_a: str,
    label_b: str,
    *,
    label_sum: str = "symmetric_diff",
    neg_tol_mm3: float = SIGNED_VOLUME_ARTIFACT_TOL_MM3,
    failures: list[str] | None = None,
) -> tuple[float | None, float | None, float | None, bool]:
    """Combine two non-negative difference constituents; return (val_a, val_b, sym_diff, is_valid)."""
    va, ok_a = _check_signed_volume_constituent(raw_a, label_a, neg_tol_mm3=neg_tol_mm3, failures=failures)
    vb, ok_b = _check_signed_volume_constituent(raw_b, label_b, neg_tol_mm3=neg_tol_mm3, failures=failures)
    if not (ok_a and ok_b) or va is None or vb is None:
        if failures is not None:
            failures.append(
                f"{label_sum} INVALID because one or more constituents had invalid signed volume "
                f"({label_a}={float(raw_a):.6f} mm3, {label_b}={float(raw_b):.6f} mm3)."
            )
        return va, vb, None, False
    return va, vb, float(va + vb), True


def validate_ace_physical_slots(slots: list[int]) -> list[int]:
    """Validate explicit 1-based physical Anycubic ACE Pro bay indices (1..8, unique integers)."""
    if not slots:
        raise ValueError("ACE physical slots list cannot be empty.")
    out: list[int] = []
    seen: set[int] = set()
    for raw in slots:
        if isinstance(raw, bool) or not isinstance(raw, int):
            raise TypeError(f"ACE physical slot must be an integer in 1..8, got {raw!r}")
        if raw < 1 or raw > 8:
            raise ValueError(f"ACE physical slot {raw} out of valid range 1..8.")
        if raw in seen:
            raise ValueError(f"Duplicate ACE physical slot {raw} in {slots!r}.")
        seen.add(raw)
        out.append(raw)
    return out


class GeometryGateError(RuntimeError):
    """Raised when a mandatory geometry, wall-thickness, split, or 3MF roundtrip gate fails."""


@dataclass
class ProtectedGeometryMask:
    """Regions where original CAD geometry MUST remain untouched by optical decoration."""

    protected_boxes_min_max: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = field(default_factory=list)
    min_structural_wall_mm: float = 1.60
    protect_multi_hit_rear: bool = True
    protect_low_thickness_fallback: str = "direct_color"  # "direct_color" | "exclude"


@dataclass
class PaintableSurfaceMask:
    """Defines which exterior surface of an arbitrary mesh receives optical decoration."""

    mode: str = "+Z"  # "+Z" | "-Z" | "+X" | "-X" | "+Y" | "-Y" | "cylindrical_radial" | "selected_faces"
    min_normal_cos: float = 0.25
    uv_bounds: tuple[float, float, float, float] | None = None
    selected_face_ids: list[int] | None = None
    projection_mode: str = "auto"  # "auto" | "planar_local" | "cylindrical_local"
    resolution_mm_per_px: float | None = None
    max_grid_cells: int | None = None
    ram_budget_mb: int = 2048
    tile_size_cells: int = 64
    image_fit_mode: str = "contain"  # "contain" | "cover" | "stretch"
    image_crop_uv: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)


@dataclass
class DecorRegionSpec:
    """Independent surface region + artwork configuration for universal multi-region decoration."""

    name: str
    face_ids: list[int]
    image: Image.Image
    offset_xy: tuple[float, float] = (0.0, 0.0)
    scale: float = 1.0
    rotation_deg: float = 0.0
    fit_mode: str = "contain"
    crop_uv: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)
    projection_mode: str = "auto"
    min_normal_cos: float = 0.25
    roi_regions: list[dict[str, object]] = field(default_factory=list)
    roi_coord_space: str = "image"
    priority: int = 1
    enabled: bool = True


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
    pre_repair_audit: dict[str, object] = field(default_factory=dict)
    gate_passed: bool = False
    gate_failures: list[str] = field(default_factory=list)
    post_clamp_optics: dict[str, object] = field(default_factory=dict)
    layer_cost_estimate: dict[str, object] = field(default_factory=dict)
    roi_summary: dict[str, object] = field(default_factory=dict)
    smart_hybrid_stats: dict[str, object] = field(default_factory=dict)
    region_audit: list[dict[str, object]] = field(default_factory=list)
    unselected_faces_intact: bool = True
    material_export_parts: list[tuple[str, m3d.Manifold, int]] = field(default_factory=list)


def _rotation_matrix_to_z_up(paint_axis: str) -> np.ndarray:
    """Return 4x4 rotation bringing outward paint surface toward bed +Z."""
    if paint_axis == "+Z":
        return np.eye(4, dtype=np.float64)
    if paint_axis == "-Z":
        return trimesh.transformations.rotation_matrix(np.pi, [1.0, 0.0, 0.0])
    if paint_axis == "+X":
        return trimesh.geometry.align_vectors([1.0, 0.0, 0.0], [0.0, 0.0, 1.0])
    if paint_axis == "-X":
        return trimesh.geometry.align_vectors([-1.0, 0.0, 0.0], [0.0, 0.0, 1.0])
    if paint_axis == "+Y":
        return trimesh.geometry.align_vectors([0.0, 1.0, 0.0], [0.0, 0.0, 1.0])
    if paint_axis == "-Y":
        return trimesh.geometry.align_vectors([0.0, -1.0, 0.0], [0.0, 0.0, 1.0])
    return np.eye(4, dtype=np.float64)


def _mesh_topology_snapshot(mesh: trimesh.Trimesh) -> dict[str, object]:
    """Compact O(F) edge/topology snapshot avoiding heavy 2D np.unique(edges_sorted, axis=0) copies."""
    n_v = int(len(mesh.vertices))
    n_f = int(len(mesh.faces))
    b_edges, nm_edges = 0, 0
    is_wt = False
    is_wind = False
    euler_no = 0
    if n_f > 0 and n_v > 0:
        faces = np.asarray(mesh.faces, dtype=np.int64)
        e0 = faces[:, [0, 1, 2]].ravel()
        e1 = faces[:, [1, 2, 0]].ravel()
        lo = np.minimum(e0, e1)
        hi = np.maximum(e0, e1)
        stride = n_v + 1
        keys = lo * stride + hi
        keys.sort()
        neq = np.empty(len(keys), dtype=bool)
        neq[0] = True
        neq[1:] = keys[1:] != keys[:-1]
        uniq_idx = np.flatnonzero(neq)
        counts = np.diff(np.append(uniq_idx, len(keys)))
        b_edges = int(np.sum(counts == 1))
        nm_edges = int(np.sum(counts > 2))
        n_edges = int(len(counts))
        is_wt = (b_edges == 0) and (nm_edges == 0)
        euler_no = n_v - n_edges + n_f
        fwd = e0 < e1
        fk = (lo[fwd] * stride + hi[fwd])
        rk = (lo[~fwd] * stride + hi[~fwd])
        if len(fk) == len(rk):
            fk.sort()
            rk.sort()
            is_wind = bool(np.array_equal(fk, rk))
    return {
        "vertices": n_v,
        "faces": n_f,
        "is_watertight": bool(is_wt),
        "is_winding_consistent": bool(is_wind),
        "boundary_edges": b_edges,
        "non_manifold_edges": nm_edges,
        "euler_number": int(euler_no),
    }


def trimesh_to_manifold_audited(
    mesh: trimesh.Trimesh,
    allow_repair: bool = True,
) -> tuple[m3d.Manifold, dict[str, object]]:
    """Convert Trimesh to exact Manifold3D solid while auditing pre/post cleanup state."""
    if len(mesh.faces) == 0 or len(mesh.vertices) == 0:
        raise ValueError("Input mesh contains zero vertices or faces.")

    pre_snap = _mesh_topology_snapshot(mesh)
    m = mesh
    cleanup_stats: dict[str, object] = {"removed_tiny_fragments": 0}
    repair_applied = False

    if allow_repair and not bool(pre_snap["is_watertight"]):
        m, cleanup_stats = _conservative_cleanup_mesh(m, min_component_faces=32)
        if int(cleanup_stats.get("removed_tiny_fragments", 0)) > 0:
            repair_applied = True

    MeshCls = m3d.Mesh64 if hasattr(m3d, "Mesh64") else m3d.Mesh
    vdtype = np.float64 if MeshCls is m3d.Mesh64 else np.float32
    idtype = np.uint64 if MeshCls is m3d.Mesh64 else np.uint32
    mesh_obj = MeshCls(
        vert_properties=np.array(m.vertices, dtype=vdtype, order="C", copy=True, subok=False),
        tri_verts=np.array(m.faces, dtype=idtype, order="C", copy=True, subok=False),
    )
    mesh_obj.merge()
    mf = m3d.Manifold(mesh_obj)

    if mf.status() != m3d.Error.NoError:
        if not allow_repair:
            raise ValueError(f"Mesh could not form a valid manifold solid without repair: status={mf.status()}")
        c = m.copy()
        trimesh.repair.fix_inversion(c)
        trimesh.repair.fix_winding(c)
        c.fill_holes()
        repair_applied = True
        mesh_obj2 = MeshCls(
            vert_properties=np.array(c.vertices, dtype=vdtype, order="C", copy=True, subok=False),
            tri_verts=np.array(c.faces, dtype=idtype, order="C", copy=True, subok=False),
        )
        mesh_obj2.merge()
        mf = m3d.Manifold(mesh_obj2)
        if mf.status() != m3d.Error.NoError:
            raise ValueError(f"Mesh could not form a valid manifold solid: status={mf.status()}")

    dev_mean_mm = 0.0
    dev_max_mm = 0.0
    if repair_applied:
        post_mesh = manifold_to_trimesh(mf)
        post_snap = _mesh_topology_snapshot(post_mesh)
        if len(mesh.faces) > 0 and len(post_mesh.faces) > 0:
            pts = mesh.sample(min(1500, max(200, len(mesh.faces))))
            _, d, _ = trimesh.proximity.closest_point(post_mesh, pts)
            dev_mean_mm = float(d.mean())
            dev_max_mm = float(d.max())
        del post_mesh
    else:
        post_snap = {
            "vertices": int(mf.num_vert()),
            "faces": int(mf.num_tri()),
            "is_watertight": True,
            "is_winding_consistent": True,
            "boundary_edges": 0,
            "non_manifold_edges": 0,
            "euler_number": int(2 - 2 * mf.genus()),
        }

    audit = {
        "pre_repair": pre_snap,
        "post_repair": post_snap,
        "repair_applied": repair_applied,
        "cleanup_stats": cleanup_stats,
        "post_manifold_status": str(mf.status()),
        "post_manifold_volume_mm3": float(mf.volume()),
        "repair_surface_dev_mean_mm": dev_mean_mm,
        "repair_surface_dev_max_mm": dev_max_mm,
    }
    return mf, audit


def trimesh_to_manifold(mesh: trimesh.Trimesh, allow_repair: bool = True) -> m3d.Manifold:
    """Convert a Trimesh to an exact Manifold3D solid."""
    mf, _ = trimesh_to_manifold_audited(mesh, allow_repair=allow_repair)
    return mf


def manifold_to_trimesh(mf: m3d.Manifold) -> trimesh.Trimesh:
    """Convert a Manifold3D solid back into an exact Trimesh without shifting shared boundaries."""
    if mf.is_empty():
        return trimesh.Trimesh()
    mesh_obj = mf.to_mesh64() if hasattr(mf, "to_mesh64") else mf.to_mesh()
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


def _build_exact_grid_manifold(
    u_grid: np.ndarray,
    v_grid: np.ndarray,
    d_outer: np.ndarray,
    d_inner: np.ndarray,
    mask: np.ndarray,
    mode: str,
) -> m3d.Manifold:
    """Build exact, zero-saddle-offset watertight Manifold3D solid via 4 stride-2 isolated subgrids.

    All 6 quad faces use deterministic shared diagonals so adjacent hexahedra share exact
    coincident faces without pinch vertices, diamond pinholes, or float32 boundary drift.
    """
    if not np.any(mask):
        return m3d.Manifold()

    MeshCls = m3d.Mesh64 if hasattr(m3d, "Mesh64") else m3d.Mesh
    vdtype = np.float64 if MeshCls is m3d.Mesh64 else np.float32
    idtype = np.uint64 if MeshCls is m3d.Mesh64 else np.uint32

    tri_tmpl = np.array(
        [
            [0, 1, 2], [0, 2, 3],
            [4, 6, 5], [4, 7, 6],
            [0, 4, 5], [0, 5, 1],
            [3, 2, 6], [3, 6, 7],
            [0, 3, 7], [0, 7, 4],
            [1, 5, 6], [1, 6, 2],
        ],
        dtype=np.int64,
    )
    sub_mfs: list[m3d.Manifold] = []
    for r0 in (0, 1):
        for c0 in (0, 1):
            sub = np.zeros_like(mask, dtype=bool)
            sub[r0::2, c0::2] = mask[r0::2, c0::2]
            js, is_ = np.where(sub)
            if len(js) == 0:
                continue

            u00, u10, u11, u01 = u_grid[js, is_], u_grid[js, is_ + 1], u_grid[js + 1, is_ + 1], u_grid[js + 1, is_]
            v00, v10, v11, v01 = v_grid[js, is_], v_grid[js, is_ + 1], v_grid[js + 1, is_ + 1], v_grid[js + 1, is_]
            dt00, dt10, dt11, dt01 = d_outer[js, is_], d_outer[js, is_ + 1], d_outer[js + 1, is_ + 1], d_outer[js + 1, is_]
            db00, db10, db11, db01 = d_inner[js, is_], d_inner[js, is_ + 1], d_inner[js + 1, is_ + 1], d_inner[js + 1, is_]

            us_all = np.stack([u00, u10, u11, u01, u00, u10, u11, u01], axis=1)
            vs_all = np.stack([v00, v10, v11, v01, v00, v10, v11, v01], axis=1)
            ds_all = np.stack([dt00, dt10, dt11, dt01, db00, db10, db11, db01], axis=1)

            n = len(js)
            if mode == "cylindrical_radial":
                verts_hex = np.stack([ds_all * np.cos(us_all), ds_all * np.sin(us_all), vs_all], axis=2)
            else:
                ui, vi, di, _ = _axis_basis(mode)
                verts_hex = np.zeros((n, 8, 3), dtype=np.float64)
                verts_hex[:, :, ui] = us_all
                verts_hex[:, :, vi] = vs_all
                verts_hex[:, :, di] = ds_all

            # Compute per-cell signed 6*volume and enforce positive outward winding
            a = verts_hex[:, tri_tmpl[:, 0], :]
            b = verts_hex[:, tri_tmpl[:, 1], :]
            c = verts_hex[:, tri_tmpl[:, 2], :]
            vol6 = np.sum(np.einsum("ijk,ijk->ij", a, np.cross(b, c)), axis=1)
            keep = np.abs(vol6) > 1e-12
            if not np.any(keep):
                continue
            verts_hex = verts_hex[keep]
            vol6 = vol6[keep]
            n_keep = len(vol6)
            faces_cell = np.broadcast_to(tri_tmpl[None, :, :], (n_keep, 12, 3)).copy()
            neg = vol6 < 0.0
            if np.any(neg):
                faces_cell[neg] = faces_cell[neg][:, :, [0, 2, 1]]

            base = (np.arange(n_keep, dtype=np.int64) * 8)[:, None, None]
            verts = verts_hex.reshape(-1, 3)
            faces = (base + faces_cell).reshape(-1, 3)
            mo = MeshCls(
                vert_properties=np.array(verts, dtype=vdtype, order="C", copy=True, subok=False),
                tri_verts=np.array(faces, dtype=idtype, order="C", copy=True, subok=False),
            )
            mf = m3d.Manifold(mo)
            if not mf.is_empty():
                sub_mfs.append(mf)

    if not sub_mfs:
        return m3d.Manifold()
    return m3d.Manifold.batch_boolean(sub_mfs, m3d.OpType.Add) if len(sub_mfs) > 1 else sub_mfs[0]


def _classify_ray_column(
    items_sorted_desc: list[tuple[float, float, float, np.ndarray]],
) -> tuple[bool, float, float, bool]:
    """Validate ray intersections and extract (valid, d_outer, d_inner, is_multi_hit).

    Never invents wall thickness when hits are fewer than 2, odd-count, grazing, or degenerate.
    """
    n_hits = len(items_sorted_desc)
    if n_hits < 2 or (n_hits % 2) != 0:
        return False, float("nan"), float("nan"), False
    _, d_out, dot_out, _ = items_sorted_desc[0]
    _, d_in, _, _ = items_sorted_desc[1]
    if dot_out <= 0.0 or abs(d_out - d_in) <= 1e-4:
        return False, float("nan"), float("nan"), False
    return True, float(d_out), float(d_in), (n_hits > 2)


def _protected_union_from_boxes(
    protected_boxes: list[tuple[tuple[float, float, float], tuple[float, float, float]]] | None,
) -> m3d.Manifold:
    """Build exact 3D Manifold solid from axis-aligned protected boxes."""
    union_mf = m3d.Manifold()
    if not protected_boxes:
        return union_mf
    for bmin, bmax in protected_boxes:
        ext = np.array(bmax, dtype=np.float64) - np.array(bmin, dtype=np.float64)
        if np.any(ext <= 0.0):
            continue
        cen = 0.5 * (np.array(bmax, dtype=np.float64) + np.array(bmin, dtype=np.float64))
        cube = m3d.Manifold.cube(ext.tolist(), center=True).translate(cen.tolist())
        union_mf = union_mf + cube
    return union_mf


def _union_core_and_parts(mfs: list[m3d.Manifold]) -> m3d.Manifold:
    """Two-level complementary union: batch-union small solids first, then add to largest solid."""
    non_empty = [m for m in mfs if not m.is_empty()]
    if not non_empty:
        return m3d.Manifold()
    if len(non_empty) == 1:
        return non_empty[0]
    if len(non_empty) == 2:
        return m3d.Manifold.batch_boolean(non_empty, m3d.OpType.Add)
    largest_idx = max(range(len(non_empty)), key=lambda idx: int(non_empty[idx].num_tri()))
    largest = non_empty[largest_idx]
    others = [m for idx, m in enumerate(non_empty) if idx != largest_idx]
    others_union = m3d.Manifold.batch_boolean(others, m3d.OpType.Add) if len(others) > 1 else others[0]
    if others_union.status() != m3d.Error.NoError:
        return others_union
    return largest + others_union


def _manifold_mesh64_reload_drift_mm3(mf: m3d.Manifold) -> float:
    """Measure volume drift when roundtripping a Manifold through merged Mesh64 arrays."""
    if mf.is_empty():
        return 0.0
    MeshCls = m3d.Mesh64 if hasattr(m3d, "Mesh64") else m3d.Mesh
    vdtype = np.float64 if MeshCls is m3d.Mesh64 else np.float32
    idtype = np.uint64 if MeshCls is m3d.Mesh64 else np.uint32
    em = mf.to_mesh64() if hasattr(mf, "to_mesh64") else mf.to_mesh()
    verts = np.array(em.vert_properties[:, :3], dtype=vdtype, order="C", copy=True, subok=False)
    faces = np.array(em.tri_verts, dtype=idtype, order="C", copy=True, subok=False)
    mo = MeshCls(vert_properties=verts, tri_verts=faces)
    mo.merge()
    reloaded = m3d.Manifold(mo)
    if reloaded.status() != m3d.Error.NoError or reloaded.is_empty():
        return float("inf")
    return abs(float(reloaded.volume()) - float(mf.volume()))


def _safe_bbox(mf: object) -> tuple[float, ...] | None:
    if mf is None or not hasattr(mf, "bounding_box") or not hasattr(mf, "is_empty"):
        return None
    if mf.is_empty():  # type: ignore[union-attr]
        return None
    return tuple(float(v) for v in mf.bounding_box())  # type: ignore[union-attr]


def _aabbs_disjoint(bb_a: tuple[float, ...] | np.ndarray | None, bb_b: tuple[float, ...] | np.ndarray | None, eps: float = 1e-4) -> bool:
    """Return True if two axis-aligned bounding boxes (x0,y0,z0,x1,y1,z1) are strictly separated by > eps."""
    if bb_a is None or bb_b is None:
        return False
    return bool(
        float(bb_a[3]) < float(bb_b[0]) - eps
        or float(bb_b[3]) < float(bb_a[0]) - eps
        or float(bb_a[4]) < float(bb_b[1]) - eps
        or float(bb_b[4]) < float(bb_a[1]) - eps
        or float(bb_a[5]) < float(bb_b[2]) - eps
        or float(bb_b[5]) < float(bb_a[2]) - eps
    )


def _resolve_compose_scaling_artifacts(
    by_fil_tier_quad_constituents: dict[tuple[int, str, int], list[tuple[m3d.Manifold, tuple[float, ...] | None]]],
    by_fil_tier_quads: dict[int, dict[str, dict[int, m3d.Manifold]]],
) -> tuple[set[tuple[int, str, int]], list[dict[str, object]]]:
    """Detect composed multi-tile buckets whose false-positive overlap vanishes at constituent tile scale.

    When Manifold.compose merges distant tiles into one multi-component Manifold, the larger bounding box
    coarsens Manifold's grid tolerance and can synthesize degenerate coplanar overlap tetrahedra between
    different layers/slots even though every constituent tile pair is disjoint (<= 1e-6 mm3).
    Only uncomposes buckets proven disjoint at constituent-tile scale; real overlaps fail closed.
    """
    uncompose_buckets: set[tuple[int, str, int]] = set()
    compose_unmerged_audit: list[dict[str, object]] = []
    bucket_keys = sorted(by_fil_tier_quad_constituents.keys())

    def _bucket_label(k: tuple[int, str, int]) -> str:
        f_i, n_tag, q_c = k
        return f"F{f_i}_{n_tag}_q{q_c}"

    for idx_a, k_a in enumerate(bucket_keys):
        const_a = by_fil_tier_quad_constituents[k_a]
        subs_a = [bb for _, bb in const_a if bb is not None]
        umf_a = by_fil_tier_quads[k_a[0]][k_a[1]][k_a[2]]
        for k_b in bucket_keys[idx_a + 1 :]:
            const_b = by_fil_tier_quad_constituents[k_b]
            if len(const_a) <= 1 and len(const_b) <= 1:
                continue
            subs_b = [bb for _, bb in const_b if bb is not None]
            if subs_a and subs_b and all(_aabbs_disjoint(ba, bb) for ba in subs_a for bb in subs_b):
                continue
            umf_b = by_fil_tier_quads[k_b[0]][k_b[1]][k_b[2]]
            ov_comp = umf_a ^ umf_b
            comp_valid = ov_comp.status() == m3d.Error.NoError
            if comp_valid:
                comp_abs = abs(float(ov_comp.volume())) if not ov_comp.is_empty() else 0.0
                if comp_abs <= 1e-4:
                    continue
            else:
                comp_abs = 1e6

            const_max_abs = 0.0
            const_all_valid = True
            for mf_ai, bb_ai in const_a:
                for mf_bj, bb_bj in const_b:
                    if bb_ai is not None and bb_bj is not None and _aabbs_disjoint(bb_ai, bb_bj):
                        continue
                    ov_ij = mf_ai ^ mf_bj
                    if ov_ij.status() != m3d.Error.NoError:
                        const_all_valid = False
                        const_max_abs = max(const_max_abs, 1e6)
                        break
                    if not ov_ij.is_empty():
                        const_max_abs = max(const_max_abs, abs(float(ov_ij.volume())))
                if not const_all_valid:
                    break

            if const_all_valid and const_max_abs <= 1e-6:
                if len(const_a) > 1:
                    uncompose_buckets.add(k_a)
                if len(const_b) > 1:
                    uncompose_buckets.add(k_b)
                reason = "compose_bbox_scaling_artifact"
            else:
                reason = "real_constituent_overlap_fail_closed"

            compose_unmerged_audit.append({
                "bucket_a": _bucket_label(k_a),
                "bucket_b": _bucket_label(k_b),
                "composed_valid": bool(comp_valid),
                "composed_overlap_mm3": round(float(comp_abs), 6) if comp_valid else None,
                "constituent_valid": bool(const_all_valid),
                "constituent_max_overlap_mm3": round(float(const_max_abs), 8) if const_all_valid else None,
                "tiles_a": len(const_a),
                "tiles_b": len(const_b),
                "uncomposed_a": len(const_a) > 1 and reason == "compose_bbox_scaling_artifact",
                "uncomposed_b": len(const_b) > 1 and reason == "compose_bbox_scaling_artifact",
                "reason": reason,
            })

    return uncompose_buckets, compose_unmerged_audit


def verify_nondestructive_complementary(
    orig_mf: m3d.Manifold,
    core_mf: m3d.Manifold,
    material_mfs: dict[int, m3d.Manifold],
    protected_boxes: list[tuple[tuple[float, float, float], tuple[float, float, float]]] | None = None,
    residual_wall_failures: list[str] | None = None,
    *,
    export_parts: list[tuple[str, m3d.Manifold, int]] | None = None,
    part_sub_aabbs: dict[str, list[tuple[float, ...]]] | None = None,
    stage_timings_s: dict[str, float] | None = None,
) -> dict[str, object]:
    """Verify strict volumetric complementarity via symmetric difference, pairwise overlaps,
    watertightness, and Core retention of protected 3D regions using UNROUNDED thresholds.
    """
    t_union0 = time.perf_counter()
    orig_vol = float(orig_mf.volume())
    core_vol = float(core_mf.volume())
    if export_parts:
        named_mats: list[tuple[str, m3d.Manifold]] = [
            (str(pname), mf) for pname, mf, _ in export_parts if not mf.is_empty()
        ]
    else:
        non_empty_mats = {idx: mf for idx, mf in material_mfs.items() if not mf.is_empty()}
        named_mats = [(f"Decor_F{k}", non_empty_mats[k]) for k in sorted(non_empty_mats.keys())]
    total_mat_vol = sum(float(mf.volume()) for _, mf in named_mats)
    combined_vol = core_vol + total_mat_vol
    vol_diff_pct = 100.0 * abs(combined_vol - orig_vol) / max(orig_vol, 1e-9)

    if named_mats:
        mats_union_mf = (
            _balanced_union_manifolds([mf for _, mf in named_mats])
            if len(named_mats) > 1
            else named_mats[0][1]
        )
        if mats_union_mf.status() != m3d.Error.NoError:
            union_mf = mats_union_mf
        else:
            union_mf = core_mf + mats_union_mf
    else:
        union_mf = core_mf
    union_status = union_mf.status()
    failures: list[str] = []
    union_sym_failures: list[str] = []
    if union_status != m3d.Error.NoError:
        union_sym_failures.append(f"Union of Core + materials returned non-NoError manifold status: {union_status}.")
        raw_missing_mm3 = 0.0
        raw_excess_mm3 = 0.0
        missing_mm3: float | None = None
        excess_mm3: float | None = None
        sym_diff_mm3: float | None = None
        sym_diff_valid = False
    else:
        missing_mf = orig_mf - union_mf
        excess_mf = union_mf - orig_mf
        if missing_mf.status() != m3d.Error.NoError or excess_mf.status() != m3d.Error.NoError:
            union_sym_failures.append(
                f"Symmetric difference constituents returned invalid status "
                f"(missing={missing_mf.status()}, excess={excess_mf.status()})."
            )
            raw_missing_mm3 = 0.0
            raw_excess_mm3 = 0.0
            missing_mm3 = None
            excess_mm3 = None
            sym_diff_mm3 = None
            sym_diff_valid = False
        else:
            raw_missing_mm3 = float(missing_mf.volume()) if not missing_mf.is_empty() else 0.0
            raw_excess_mm3 = float(excess_mf.volume()) if not excess_mf.is_empty() else 0.0
            missing_mm3, excess_mm3, sym_diff_mm3, sym_diff_valid = _combine_sym_diff_constituents(
                raw_missing_mm3,
                raw_excess_mm3,
                "missing_from_orig",
                "excess_outside_orig",
                label_sum="Symmetric difference vs CAD",
                failures=union_sym_failures,
            )
    if stage_timings_s is not None:
        stage_timings_s["verify_complementary_union"] = round(time.perf_counter() - t_union0, 4)
    sym_diff_status = "VALID" if sym_diff_valid else "INVALID_SIGNED_VOLUME_CONSTITUENT"
    raw_union_sym_diff_mm3 = sym_diff_mm3 if sym_diff_valid else None
    sym_diff_method = "direct_union"
    measure_bound_sym_diff_mm3: float | None = None
    volume_delta_abs_mm3 = abs(combined_vol - orig_vol)

    t_ov0 = time.perf_counter()
    pairwise_overlaps_valid = True
    pairwise_overlap_pairs: list[dict[str, object]] = []
    min_raw_pairwise_overlap = 0.0
    core_bb = _safe_bbox(core_mf)
    mat_bbs = [_safe_bbox(mf_m) for _, mf_m in named_mats]

    def _sub_aabbs_disjoint(p1_name: str, p2_name: str) -> bool:
        if not part_sub_aabbs:
            return False
        subs_a = part_sub_aabbs.get(p1_name)
        subs_b = part_sub_aabbs.get(p2_name)
        if not subs_a or not subs_b:
            return False
        return all(_aabbs_disjoint(ba, bb) for ba in subs_a for bb in subs_b)

    def _audit_overlap_pair(
        pair_label: str,
        mf_a: m3d.Manifold,
        mf_b: m3d.Manifold,
        bb_a: tuple[float, ...] | None = None,
        bb_b: tuple[float, ...] | None = None,
        *,
        name_a: str | None = None,
        name_b: str | None = None,
    ) -> tuple[float, float, bool]:
        nonlocal pairwise_overlaps_valid, min_raw_pairwise_overlap
        if bb_a is not None and bb_b is not None and _aabbs_disjoint(bb_a, bb_b):
            return 0.0, 0.0, True
        if name_a is not None and name_b is not None and _sub_aabbs_disjoint(name_a, name_b):
            return 0.0, 0.0, True
        inter = mf_a ^ mf_b
        st = inter.status()
        if st != m3d.Error.NoError:
            pairwise_overlaps_valid = False
            failures.append(f"pairwise_overlap_{pair_label} returned invalid manifold status: {st}.")
            inv_entry: dict[str, object] = {
                "pair": pair_label,
                "status": str(st),
                "raw_vol_mm3": None,
                "sanitized_vol_mm3": None,
                "valid": False,
                "triangles": int(inter.num_tri()) if not inter.is_empty() else 0,
            }
            if not inter.is_empty():
                bb_inv = _safe_bbox(inter)
                if bb_inv is not None:
                    inv_entry["bbox"] = [round(float(x), 4) for x in bb_inv]
                try:
                    inv_entry["components"] = int(len(inter.decompose()))
                except Exception:
                    pass
            pairwise_overlap_pairs.append(inv_entry)
            return 0.0, 0.0, False
        if inter.is_empty():
            return 0.0, 0.0, True
        raw_v = float(inter.volume())
        if raw_v < min_raw_pairwise_overlap:
            min_raw_pairwise_overlap = raw_v
        san_v, ok_v = _check_signed_volume_constituent(
            raw_v,
            f"pairwise_overlap_{pair_label}",
            failures=failures,
        )
        if not ok_v or san_v is None:
            pairwise_overlaps_valid = False
            bad_entry: dict[str, object] = {
                "pair": pair_label,
                "status": str(st),
                "raw_vol_mm3": raw_v,
                "sanitized_vol_mm3": None,
                "valid": False,
                "triangles": int(inter.num_tri()),
            }
            bb_bad = _safe_bbox(inter)
            if bb_bad is not None:
                bad_entry["bbox"] = [round(float(x), 4) for x in bb_bad]
            try:
                bad_entry["components"] = int(len(inter.decompose()))
            except Exception:
                pass
            pairwise_overlap_pairs.append(bad_entry)
            return raw_v, 0.0, False
        if abs(raw_v) > 1e-9 or int(inter.num_tri()) > 0:
            ok_entry: dict[str, object] = {
                "pair": pair_label,
                "status": str(st),
                "raw_vol_mm3": raw_v,
                "sanitized_vol_mm3": san_v,
                "valid": True,
                "triangles": int(inter.num_tri()),
            }
            if abs(raw_v) > 1e-6:
                bb_ok = _safe_bbox(inter)
                if bb_ok is not None:
                    ok_entry["bbox"] = [round(float(x), 4) for x in bb_ok]
                try:
                    ok_entry["components"] = int(len(inter.decompose()))
                except Exception:
                    pass
            pairwise_overlap_pairs.append(ok_entry)
        return raw_v, san_v, True

    max_core_mat_overlap = 0.0
    total_core_mat_overlap = 0.0
    raw_total_core_mat_overlap = 0.0
    for idx_m, (pname, mf_m) in enumerate(named_mats):
        raw_v, san_v, ok_v = _audit_overlap_pair(f"Core^{pname}", core_mf, mf_m, core_bb, mat_bbs[idx_m])
        raw_total_core_mat_overlap += raw_v
        if ok_v:
            total_core_mat_overlap += san_v
            if san_v > max_core_mat_overlap:
                max_core_mat_overlap = san_v

    max_mat_mat_overlap = 0.0
    total_mat_mat_overlap = 0.0
    raw_total_mat_mat_overlap = 0.0
    for i, (p1, m1) in enumerate(named_mats):
        bb1 = mat_bbs[i]
        for j in range(i + 1, len(named_mats)):
            p2, m2 = named_mats[j]
            raw_v, san_v, ok_v = _audit_overlap_pair(
                f"{p1}^{p2}", m1, m2, bb1, mat_bbs[j], name_a=p1, name_b=p2
            )
            raw_total_mat_mat_overlap += raw_v
            if ok_v:
                total_mat_mat_overlap += san_v
                if san_v > max_mat_mat_overlap:
                    max_mat_mat_overlap = san_v

    if stage_timings_s is not None:
        stage_timings_s["verify_complementary_overlaps"] = round(time.perf_counter() - t_ov0, 4)

    raw_total_pairwise_overlap = raw_total_core_mat_overlap + raw_total_mat_mat_overlap
    sanitized_total_pairwise_overlap: float | None = (
        (total_core_mat_overlap + total_mat_mat_overlap) if pairwise_overlaps_valid else None
    )
    if not pairwise_overlaps_valid:
        failures.append(
            f"Pairwise overlap audit INVALID due to negative/corrupt intersection constituent "
            f"(min_raw_overlap={min_raw_pairwise_overlap:.6f} mm3)."
        )

    t_wt0 = time.perf_counter()
    all_mfs = [("StructuralCore_F0", core_mf)] + list(named_mats)
    all_watertight = True
    for _, mf in all_mfs:
        if mf.status() != m3d.Error.NoError:
            all_watertight = False
            break
        if hasattr(mf, "to_mesh64") or hasattr(mf, "to_mesh"):
            m_wt = mf.to_mesh64() if hasattr(mf, "to_mesh64") else mf.to_mesh()
            wt_ok, _, _ = _compact_mesh_integrity_stats(
                np.asarray(m_wt.vert_properties[:, :3], dtype=np.float64),
                np.asarray(m_wt.tri_verts, dtype=np.int64),
            )
            del m_wt
        else:
            wt_ok = bool(manifold_to_trimesh(mf).is_watertight)
        if not wt_ok:
            all_watertight = False
            break
    if stage_timings_s is not None:
        stage_timings_s["verify_complementary_watertight"] = round(time.perf_counter() - t_wt0, 4)

    # If direct CSG union dropped coplanar boundary slivers (> 0.01 mm3) across disjoint parts,
    # apply the exact Lebesgue measure-theoretic bound against untouched orig_mf when parts are clean.
    t_mb0 = time.perf_counter()
    if not (sym_diff_valid and sym_diff_mm3 is not None and sym_diff_mm3 <= MAX_SYMMETRIC_DIFF_ABS_MM3):
        if (
            all_watertight
            and pairwise_overlaps_valid
            and max_core_mat_overlap <= MAX_OVERLAP_ABS_MM3
            and max_mat_mat_overlap <= MAX_OVERLAP_ABS_MM3
        ):
            exc_fails: list[str] = []
            exc_vals: list[float] = []
            exc_ok = True
            for pname_k, pmf_k in all_mfs:
                if pmf_k.is_empty():
                    exc_vals.append(0.0)
                    continue
                diff_k = pmf_k - orig_mf
                if diff_k.status() != m3d.Error.NoError:
                    exc_ok = False
                    exc_fails.append(f"part_{pname_k}_excess_vs_orig returned invalid status {diff_k.status()}.")
                    continue
                raw_ex = float(diff_k.volume()) if not diff_k.is_empty() else 0.0
                ex_v, ok_ex = _check_signed_volume_constituent(
                    raw_ex, f"part_{pname_k}_excess_vs_orig", failures=exc_fails
                )
                if not ok_ex or ex_v is None:
                    exc_ok = False
                else:
                    exc_vals.append(max(0.0, float(ex_v)))
            if exc_ok:
                tot_excess = float(sum(exc_vals))
                s_ov = float(sanitized_total_pairwise_overlap or 0.0)
                m_bound = volume_delta_abs_mm3 + s_ov + 2.0 * tot_excess
                measure_bound_sym_diff_mm3 = m_bound
                if m_bound <= MAX_SYMMETRIC_DIFF_ABS_MM3:
                    sym_diff_mm3 = m_bound
                    sym_diff_valid = True
                    sym_diff_status = "VALID_MEASURE_THEORETIC_BOUND"
                    missing_mm3 = max(0.0, orig_vol - combined_vol + s_ov) + tot_excess
                    excess_mm3 = tot_excess
                    sym_diff_method = "measure_theoretic_bound_over_disjoint_parts"
                else:
                    failures.extend(union_sym_failures)
                    failures.extend(exc_fails)
            else:
                failures.extend(union_sym_failures)
                failures.extend(exc_fails)
        else:
            failures.extend(union_sym_failures)
    else:
        failures.extend(union_sym_failures)

    if stage_timings_s is not None:
        stage_timings_s["verify_complementary_measure_bound"] = round(time.perf_counter() - t_mb0, 4)

    protected_retention: list[dict[str, object]] = []
    min_retention_pct = 100.0
    if protected_boxes:
        for b_idx, (bmin, bmax) in enumerate(protected_boxes):
            ext = np.array(bmax, dtype=np.float64) - np.array(bmin, dtype=np.float64)
            if np.any(ext <= 0.0):
                continue
            cen = 0.5 * (np.array(bmax, dtype=np.float64) + np.array(bmin, dtype=np.float64))
            box_mf = m3d.Manifold.cube(ext.tolist(), center=True).translate(cen.tolist())
            orig_in_box = float((orig_mf ^ box_mf).volume())
            core_in_box = float((core_mf ^ box_mf).volume())
            pct = (100.0 * core_in_box / orig_in_box) if orig_in_box > 1e-6 else 100.0
            if pct < min_retention_pct:
                min_retention_pct = pct
            protected_retention.append({
                "region_id": b_idx,
                "orig_volume_mm3": orig_in_box,
                "core_volume_mm3": core_in_box,
                "retained_pct": pct,
            })

    if not all_watertight:
        failures.append("One or more output solids failed watertight/manifold integrity.")
    if max_core_mat_overlap > MAX_OVERLAP_ABS_MM3:
        failures.append(f"Core-material overlap {max_core_mat_overlap:.6f} mm3 exceeds {MAX_OVERLAP_ABS_MM3} mm3.")
    if max_mat_mat_overlap > MAX_OVERLAP_ABS_MM3:
        failures.append(f"Material-material overlap {max_mat_mat_overlap:.6f} mm3 exceeds {MAX_OVERLAP_ABS_MM3} mm3.")
    if sym_diff_valid and sym_diff_mm3 is not None and sym_diff_mm3 > MAX_SYMMETRIC_DIFF_ABS_MM3:
        failures.append(
            f"Symmetric difference vs CAD ({sym_diff_mm3:.6f} mm3: missing={missing_mm3:.6f}, excess={excess_mm3:.6f}) exceeds {MAX_SYMMETRIC_DIFF_ABS_MM3} mm3."
        )
    if min_retention_pct < MIN_PROTECTED_RETENTION_PCT:
        failures.append(f"Protected region Core retention {min_retention_pct:.4f}% < {MIN_PROTECTED_RETENTION_PCT}%.")
    if residual_wall_failures:
        failures.extend(residual_wall_failures)

    gate_passed = len(failures) == 0

    offending_pairs = [
        p
        for p in pairwise_overlap_pairs
        if (not bool(p.get("valid", True))) or abs(float(p.get("raw_vol_mm3") or 0.0)) > 1e-6
    ]
    offending_pairs.sort(
        key=lambda p: (bool(p.get("valid", True)), -abs(float(p.get("raw_vol_mm3") or 0.0)))
    )
    info_pairs = [
        p
        for p in pairwise_overlap_pairs
        if bool(p.get("valid", True)) and abs(float(p.get("raw_vol_mm3") or 0.0)) <= 1e-6
    ]
    retained_overlap_pairs = offending_pairs + info_pairs[: max(0, 64 - len(offending_pairs))]

    return {
        "original_volume_cm3": round(orig_vol / 1000.0, 4),
        "structural_core_volume_cm3": round(core_vol / 1000.0, 4),
        "decorative_materials_volume_cm3": round(total_mat_vol / 1000.0, 4),
        "volume_conservation_error_pct": round(vol_diff_pct, 4),
        "volume_delta_abs_mm3": round(volume_delta_abs_mm3, 6),
        "raw_missing_from_orig_mm3": raw_missing_mm3,
        "raw_excess_outside_orig_mm3": raw_excess_mm3,
        "missing_from_orig_mm3": missing_mm3,
        "excess_outside_orig_mm3": excess_mm3,
        "symmetric_diff_mm3": sym_diff_mm3,
        "symmetric_diff_valid": sym_diff_valid,
        "symmetric_diff_status": sym_diff_status,
        "symmetric_diff_verification_method": sym_diff_method,
        "raw_union_symmetric_diff_mm3": raw_union_sym_diff_mm3,
        "measure_bound_symmetric_diff_mm3": measure_bound_sym_diff_mm3,
        "union_status": str(union_status),
        "manifold_statuses": {
            "original": str(orig_mf.status()),
            "core": str(core_mf.status()),
            "materials": {pname: str(mf_m.status()) for pname, mf_m in named_mats},
        },
        "pairwise_overlaps_valid": pairwise_overlaps_valid,
        "pairwise_overlap_status": "VALID" if pairwise_overlaps_valid else "INVALID_SIGNED_OVERLAP",
        "max_core_material_overlap_mm3": max_core_mat_overlap,
        "max_material_material_overlap_mm3": max_mat_mat_overlap,
        "total_pairwise_overlap_mm3": sanitized_total_pairwise_overlap,
        "raw_total_core_material_overlap_mm3": raw_total_core_mat_overlap,
        "raw_total_material_material_overlap_mm3": raw_total_mat_mat_overlap,
        "raw_total_pairwise_overlap_mm3": raw_total_pairwise_overlap,
        "min_raw_pairwise_overlap_mm3": min_raw_pairwise_overlap,
        "pairwise_overlap_pairs": retained_overlap_pairs,
        "min_protected_region_retention_pct": min_retention_pct,
        "protected_regions": protected_retention,
        "all_watertight": all_watertight,
        "gate_passed": gate_passed,
        "gate_failures": failures,
        "collision_free_and_complementary": gate_passed,
        "signed_volume_artifact_tol_mm3": SIGNED_VOLUME_ARTIFACT_TOL_MM3,
    }


def verify_residual_wall_thickness(
    core_mf: m3d.Manifold,
    orig_mesh_ray: trimesh.Trimesh | None,
    u_grid: np.ndarray,
    v_grid: np.ndarray,
    d_orig_outer: np.ndarray,
    orig_wall_perp: np.ndarray,
    ncos_g: np.ndarray,
    paint_cells: np.ndarray,
    min_wall_mm: float,
    mode: str,
    *,
    core_world_mesh: trimesh.Trimesh | None = None,
    core_world_raycaster: SharedMeshRaycaster | None = None,
    local_to_world_4x4: np.ndarray | None = None,
    world_to_local_4x4: np.ndarray | None = None,
    cylinder_center_xz_mm: tuple[float, float] | None = None,
    cylinder_radius_mm: float | None = None,
) -> tuple[dict[str, object], list[str]]:
    """Measure post-boolean residual perpendicular Core wall thickness at cell centers (away from stair edges)."""
    total_paint_cells = int(np.sum(paint_cells))
    if not np.any(paint_cells):
        return {
            "total_paint_cells": 0,
            "checked_carved_cells": 0,
            "checked_shallow_or_uncarved_cells": 0,
            "checked_total_paint_cells": 0,
            "unprobed_ray_cells": 0,
            "min_residual_perp_wall_mm": None,
            "violations": 0,
            "violating_cells": [],
            "verification_status": "SOLID_RAY_VERIFIED",
        }, []

    if mode == "cylindrical_local_y" and (
        cylinder_center_xz_mm is None or cylinder_radius_mm is None or local_to_world_4x4 is None or world_to_local_4x4 is None
    ):
        return {
            "total_paint_cells": total_paint_cells,
            "checked_carved_cells": 0,
            "checked_shallow_or_uncarved_cells": 0,
            "checked_total_paint_cells": 0,
            "unprobed_ray_cells": total_paint_cells,
            "min_residual_perp_wall_mm": None,
            "violations": total_paint_cells,
            "violating_cells": [],
            "verification_status": "UNKNOWN_UNVERIFIED",
        }, [
            "Residual Core wall verification missing cylindrical parameterization frames (fail-closed UNKNOWN_UNVERIFIED)."
        ]

    use_world_ray = bool(
        local_to_world_4x4 is not None
        and world_to_local_4x4 is not None
        and mode != "cylindrical_radial"
        and (core_world_mesh is not None or core_mf is not None)
    )
    core_mesh = core_world_mesh if (use_world_ray and core_world_mesh is not None) else manifold_to_trimesh(core_mf)
    if core_mesh is None or len(core_mesh.faces) == 0:
        return {
            "total_paint_cells": total_paint_cells,
            "checked_carved_cells": 0,
            "checked_shallow_or_uncarved_cells": 0,
            "checked_total_paint_cells": 0,
            "unprobed_ray_cells": total_paint_cells,
            "min_residual_perp_wall_mm": 0.0,
            "violations": total_paint_cells,
            "violating_cells": [],
            "verification_status": "SOLID_RAY_VERIFIED",
        }, ["StructuralCore became empty after carving."]

    # Probe strictly inside each quad away from edges/diagonals so raycaster avoids shared-edge grazing artifacts
    u_c = 0.63 * u_grid[:-1, :-1] + 0.37 * u_grid[1:, 1:]
    v_c = 0.59 * v_grid[:-1, :-1] + 0.41 * v_grid[1:, 1:]
    d_orig_c = 0.25 * (d_orig_outer[:-1, :-1] + d_orig_outer[:-1, 1:] + d_orig_outer[1:, :-1] + d_orig_outer[1:, 1:])
    orig_w_c = 0.25 * (orig_wall_perp[:-1, :-1] + orig_wall_perp[:-1, 1:] + orig_wall_perp[1:, :-1] + orig_wall_perp[1:, 1:])
    ncos_c = 0.25 * (ncos_g[:-1, :-1] + ncos_g[:-1, 1:] + ncos_g[1:, :-1] + ncos_g[1:, 1:])

    jj_sel, ii_sel = np.nonzero(paint_cells)
    uc, vc = u_c[paint_cells], v_c[paint_cells]
    if mode == "cylindrical_radial":
        ref_bounds_mesh = orig_mesh_ray if orig_mesh_ray is not None else core_mesh
        r_max = float(np.max(np.hypot(ref_bounds_mesh.vertices[:, 0], ref_bounds_mesh.vertices[:, 1]))) + 10.0
        origins = np.column_stack([r_max * np.cos(uc), r_max * np.sin(uc), vc])
        dirs = np.column_stack([-np.cos(uc), -np.sin(uc), np.zeros_like(uc)])
    elif mode == "cylindrical_local_y":
        assert cylinder_center_xz_mm is not None and cylinder_radius_mm is not None and world_to_local_4x4 is not None
        ca, cz = float(cylinder_center_xz_mm[0]), float(cylinder_center_xz_mm[1])
        rad_c = max(float(cylinder_radius_mm), 1.0)
        wbmin, wbmax = core_mesh.bounds
        cw = np.array(
            [[x, y, z] for x in (wbmin[0], wbmax[0]) for y in (wbmin[1], wbmax[1]) for z in (wbmin[2], wbmax[2])],
            dtype=np.float64,
        )
        cl = trimesh.transformations.transform_points(cw, world_to_local_4x4)
        thetas = uc / rad_c
        r_start = max(rad_c, float(np.max(np.hypot(cl[:, 0] - ca, cl[:, 2] - cz)))) + 15.0
        origins = np.column_stack([ca + r_start * np.sin(thetas), vc, cz + r_start * np.cos(thetas)])
        dirs = np.column_stack([-np.sin(thetas), np.zeros_like(thetas), -np.cos(thetas)])
    else:
        if use_world_ray and world_to_local_4x4 is not None:
            wbmin, wbmax = core_mesh.bounds
            cw = np.array(
                [[x, y, z] for x in (wbmin[0], wbmax[0]) for y in (wbmin[1], wbmax[1]) for z in (wbmin[2], wbmax[2])],
                dtype=np.float64,
            )
            cl = trimesh.transformations.transform_points(cw, world_to_local_4x4)
            bmin, bmax = np.min(cl, axis=0), np.max(cl, axis=0)
        else:
            ref_b = orig_mesh_ray if orig_mesh_ray is not None else core_mesh
            bmin, bmax = ref_b.bounds
        ui, vi, di, ray_sign = _axis_basis(mode)
        start_d = float(bmax[di]) + 15.0 if ray_sign < 0 else float(bmin[di]) - 15.0
        origins = np.zeros((len(uc), 3), dtype=np.float64)
        origins[:, ui] = uc
        origins[:, vi] = vc
        origins[:, di] = start_d
        dirs = np.zeros((len(uc), 3), dtype=np.float64)
        dirs[:, di] = ray_sign

    rc_core = (
        core_world_raycaster
        if (use_world_ray and core_world_raycaster is not None)
        else SharedMeshRaycaster(core_mesh, default_chunk_size=1024)
    )
    if use_world_ray and local_to_world_4x4 is not None and world_to_local_4x4 is not None:
        origins_q, dirs_q = SharedMeshRaycaster.transform_rays(origins, dirs, local_to_world_4x4)
        locs_q, rids, tri_ids = rc_core.intersects_location_chunked(origins_q, dirs_q, multiple_hits=True, chunk_size=1024)
        w2l_rot = np.asarray(world_to_local_4x4[:3, :3], dtype=np.float64)
        locs = trimesh.transformations.transform_points(locs_q, world_to_local_4x4) if len(locs_q) > 0 else locs_q
        hit_norms_loc = (
            np.asarray(core_mesh.face_normals[tri_ids], dtype=np.float64) @ w2l_rot.T
            if len(tri_ids) > 0
            else np.zeros((0, 3), dtype=np.float64)
        )
    else:
        locs, rids, tri_ids = rc_core.intersects_location_chunked(origins, dirs, multiple_hits=True, chunk_size=1024)
        locs_q = locs
        hit_norms_loc = np.asarray(core_mesh.face_normals[tri_ids], dtype=np.float64) if len(tri_ids) > 0 else np.zeros((0, 3), dtype=np.float64)

    buckets: dict[int, list[tuple[float, float, float, np.ndarray, np.ndarray]]] = defaultdict(list)
    if len(locs) > 0:
        if mode == "cylindrical_radial":
            for loc, loc_w, rid, n_l in zip(locs, locs_q, rids, hit_norms_loc):
                r_i = int(rid)
                out_r = -dirs[r_i]
                signed_r = float(loc[0] * out_r[0] + loc[1] * out_r[1])
                if signed_r <= 0.0:
                    continue
                dot_n = float(np.dot(n_l, out_r))
                buckets[r_i].append((signed_r, signed_r, dot_n, loc, loc_w))
        elif mode == "cylindrical_local_y":
            assert cylinder_center_xz_mm is not None
            ca, cz = float(cylinder_center_xz_mm[0]), float(cylinder_center_xz_mm[1])
            center_xz = np.array([ca, 0.0, cz], dtype=np.float64)
            for loc, loc_w, rid, n_l in zip(locs, locs_q, rids, hit_norms_loc):
                r_i = int(rid)
                out_r = -dirs[r_i]
                proj_d = float(np.dot(loc - center_xz, out_r))
                dot_n = float(np.dot(n_l, out_r))
                buckets[r_i].append((proj_d, proj_d, dot_n, loc, loc_w))
        else:
            ui, vi, di, ray_sign = _axis_basis(mode)
            proj_ds = locs[:, di]
            dot_ns = hit_norms_loc[:, di] * (-ray_sign)
            scores = -proj_ds * ray_sign
            for r_i, sc, pd, dn, loc_l, loc_w in zip(rids.tolist(), scores.tolist(), proj_ds.tolist(), dot_ns.tolist(), locs, locs_q):
                buckets[int(r_i)].append((sc, pd, dn, loc_l, loc_w))

    d_orig_sel = d_orig_c[paint_cells]
    orig_w_sel = orig_w_c[paint_cells]
    ncos_sel = ncos_c[paint_cells]

    min_res = float("inf")
    violations = 0
    carved_checked = 0
    shallow_checked = 0
    unprobed_ray_cells = 0
    violating_cells: list[dict[str, object]] = []
    for idx_pt in range(len(d_orig_sel)):
        items = sorted(buckets.get(idx_pt, []), key=lambda x: x[0], reverse=True)
        # Pair first entry face (dot_n > 0) with first genuine backface exit (dot_n < 0) deeper by > 1e-4 mm
        entries = [it for it in items if it[2] > 1e-4]
        if not entries:
            unprobed_ray_cells += 1
            continue
        entry = entries[0]
        exits = [it for it in items if it[2] < -1e-4 and (entry[0] - it[0]) > 1e-4]
        if not exits:
            unprobed_ray_cells += 1
            continue
        d_out_c, d_in_c = entry[1], exits[0][1]
        carve_amt = abs(float(d_orig_sel[idx_pt]) - d_out_c)
        if carve_amt > 1e-3:
            carved_checked += 1
        else:
            shallow_checked += 1
        res_ray = abs(d_out_c - d_in_c)
        ncos_u = float(np.clip(ncos_sel[idx_pt], 0.0, 1.0))
        res_perp = res_ray * ncos_u
        if res_perp < min_res:
            min_res = res_perp
        if float(orig_w_sel[idx_pt]) >= min_wall_mm - 1e-4 and res_perp < (min_wall_mm - RESIDUAL_WALL_TOL_MM):
            violations += 1
            wxyz = entry[4]
            violating_cells.append({
                "j": int(jj_sel[idx_pt]),
                "i": int(ii_sel[idx_pt]),
                "u": round(float(uc[idx_pt]), 4),
                "v": round(float(vc[idx_pt]), 4),
                "res_perp_mm": round(float(res_perp), 4),
                "res_ray_mm": round(float(res_ray), 4),
                "deficit_mm": round(float(min_wall_mm - res_perp), 4),
                "ncos_used": round(ncos_u, 4),
                "orig_w_mm": round(float(orig_w_sel[idx_pt]), 4),
                "world_xyz": [round(float(wxyz[0]), 3), round(float(wxyz[1]), 3), round(float(wxyz[2]), 3)],
            })

    checked_total = carved_checked + shallow_checked
    failures: list[str] = []
    if violations > 0:
        failures.append(
            f"Residual Core wall check failed at {violations}/{checked_total} checked paint cells (carved={carved_checked}, shallow={shallow_checked}, min={min_res:.3f} mm < {min_wall_mm - RESIDUAL_WALL_TOL_MM:.3f} mm)."
        )
    return {
        "total_paint_cells": total_paint_cells,
        "checked_carved_cells": carved_checked,
        "checked_shallow_or_uncarved_cells": shallow_checked,
        "checked_total_paint_cells": checked_total,
        "unprobed_ray_cells": unprobed_ray_cells,
        "min_residual_perp_wall_mm": round(min_res, 4) if checked_total > 0 else None,
        "violations": violations,
        "violating_cells": violating_cells,
        "verification_status": "SOLID_RAY_VERIFIED",
    }, failures


def _parse_3mf_affine_4x4(transform_str: str | None) -> np.ndarray:
    """Parse 3MF 12-float row-major affine string into a rigid 4x4 matrix (row-vector convention)."""
    if not transform_str:
        return np.eye(4, dtype=np.float64)
    vals = [float(x) for x in transform_str.split()]
    if len(vals) != 12 or not np.all(np.isfinite(vals)):
        raise ValueError(f"Malformed 3MF transform attribute: {transform_str!r}")
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = np.array(vals[:9], dtype=np.float64).reshape(3, 3)
    mat[3, :3] = np.array(vals[9:12], dtype=np.float64)
    det = float(np.linalg.det(mat[:3, :3]))
    if det <= 0.0 or abs(det - 1.0) > 1e-4:
        raise ValueError(f"Non-rigid or inverted 3MF transform matrix (det={det:.6f}).")
    return mat


def _verify_manifold_geometric_equivalence(
    mf_a: m3d.Manifold,
    mf_b: m3d.Manifold,
    *,
    max_sym_diff_mm3: float = 1e-4,
    max_bbox_disp_mm: float = 1e-5,
) -> tuple[bool, float, float, str]:
    """Verify two manifolds are geometrically equivalent (not merely equal in volume)."""
    if mf_a.is_empty() and mf_b.is_empty():
        return True, 0.0, 0.0, "both_empty"
    if mf_a.is_empty() or mf_b.is_empty():
        return False, float("inf"), float("inf"), "one_empty"
    if mf_a.status() != m3d.Error.NoError or mf_b.status() != m3d.Error.NoError:
        return False, float("inf"), float("inf"), "invalid_status"
    try:
        bb_a = np.asarray(mf_a.bounding_box(), dtype=np.float64).reshape(6)
        bb_b = np.asarray(mf_b.bounding_box(), dtype=np.float64).reshape(6)
        bbox_disp = float(np.max(np.abs(bb_a - bb_b)))
    except Exception:
        return False, float("inf"), float("inf"), "bbox_error"
    if not np.isfinite(bbox_disp) or bbox_disp > float(max_bbox_disp_mm):
        return False, float("inf"), bbox_disp, f"bbox_disp_exceeded:{bbox_disp:.6g}"
    try:
        da = float((mf_a - mf_b).volume())
        db = float((mf_b - mf_a).volume())
    except Exception:
        return False, float("inf"), bbox_disp, "diff_error"
    if (
        not np.isfinite(da)
        or not np.isfinite(db)
        or da < -float(SIGNED_VOLUME_ARTIFACT_TOL_MM3)
        or db < -float(SIGNED_VOLUME_ARTIFACT_TOL_MM3)
    ):
        return False, float("inf"), bbox_disp, "invalid_signed_diff"
    sym_diff_eq = max(0.0, da) + max(0.0, db)
    if sym_diff_eq > float(max_sym_diff_mm3):
        return False, sym_diff_eq, bbox_disp, f"sym_diff_exceeded:{sym_diff_eq:.6g}"
    return True, sym_diff_eq, bbox_disp, "ok"


def _load_and_audit_3mf_parts(
    threemf_path: str | Path,
    provenance_parts: dict[str, tuple[m3d.Manifold, int]] | None = None,
) -> dict[str, object]:
    """Parse 3MF once, validate archive/metadata/transforms, reload manifolds, match pre-XML provenance,
    and run the full N(N-1)/2 pairwise overlap audit.
    """
    val = validate_3mf_archive(threemf_path)
    p = Path(threemf_path)
    base_failures: list[str] = []

    with zipfile.ZipFile(p, "r") as zf:
        if "Metadata/model_settings.config" not in zf.namelist():
            base_failures.append("3MF missing required Metadata/model_settings.config extruder mapping.")
            cfg_root = None
        else:
            cfg_root = ET.fromstring(zf.read("Metadata/model_settings.config"))

    parsed_model = stream_parse_3mf_model(p)
    if parsed_model["unit"] != "millimeter":
        base_failures.append(f"Unsupported 3MF unit {parsed_model['unit']!r}; expected 'millimeter'.")

    base_mats: dict[str, list[dict[str, str]]] = parsed_model["basematerials"]  # type: ignore[assignment]
    obj_map: dict[str, dict[str, object]] = parsed_model["objects"]  # type: ignore[assignment]
    resource_mesh_ids: set[str] = {oid for oid, rec in obj_map.items() if rec["has_mesh"]}

    part_slot_by_id: dict[str, int] = {}
    part_name_by_id: dict[str, str] = {}
    if cfg_root is not None:
        for part in cfg_root.findall(".//part"):
            pid_attr = part.attrib.get("id")
            if not pid_attr:
                continue
            ext_el = part.find("./metadata[@key='extruder']")
            name_el = part.find("./metadata[@key='name']")
            if ext_el is not None:
                try:
                    slot_i = int(ext_el.attrib.get("value", ""))
                    if slot_i < 1 or slot_i > 8:
                        base_failures.append(f"Part id={pid_attr} extruder {slot_i} out of 1..8 range.")
                    else:
                        part_slot_by_id[pid_attr] = slot_i
                except ValueError:
                    base_failures.append(f"Part id={pid_attr} has non-integer extruder metadata.")
            if name_el is not None:
                part_name_by_id[pid_attr] = name_el.attrib.get("value", f"part_{pid_attr}")

    build_items: list[dict[str, str | None]] = parsed_model["build_items"]  # type: ignore[assignment]
    if len(build_items) != 1:
        base_failures.append(f"3MF <build> must contain exactly 1 root <item>, found {len(build_items)}.")

    resolved_instances: list[tuple[str, str, int, dict[str, object], np.ndarray]] = []
    referenced_mesh_ids: set[str] = set()
    item_root_mat = np.eye(4, dtype=np.float64)

    for b_idx, item in enumerate(build_items):
        oid = item.get("objectid")
        if not oid or oid not in obj_map:
            base_failures.append(f"Build item {b_idx} references missing objectid={oid!r}.")
            continue
        try:
            m_item = _parse_3mf_affine_4x4(item.get("transform"))
        except ValueError as exc:
            base_failures.append(str(exc))
            continue
        if b_idx == 0:
            item_root_mat = m_item

        root_obj = obj_map[oid]
        if root_obj["has_components"]:
            comps: list[dict[str, str]] = root_obj["components"]  # type: ignore[assignment]
            if not comps:
                base_failures.append(f"Assembly object id={oid} has empty <components>.")
            for comp in comps:
                c_oid = comp.get("objectid")
                for ak in comp:
                    if ak.endswith("path"):
                        base_failures.append(f"Unsupported external 3MF component path in object id={oid}.")
                if not c_oid or c_oid not in obj_map:
                    base_failures.append(f"Component references missing objectid={c_oid!r}.")
                    continue
                c_obj = obj_map[c_oid]
                if c_obj["has_components"]:
                    base_failures.append(f"Unsupported nested component hierarchy in object id={c_oid}.")
                    continue
                if not c_obj["has_mesh"]:
                    base_failures.append(f"Referenced component objectid={c_oid} contains no <mesh>.")
                    continue
                try:
                    m_comp = _parse_3mf_affine_4x4(comp.get("transform"))
                except ValueError as exc:
                    base_failures.append(str(exc))
                    continue
                m_tot = m_comp @ m_item
                referenced_mesh_ids.add(c_oid)
                slot_i = part_slot_by_id.get(c_oid, -1)
                if slot_i < 1:
                    base_failures.append(f"Missing valid extruder metadata in model_settings.config for object id={c_oid}.")
                mat_pid = c_obj.get("pid")
                mat_pidx = c_obj.get("pindex")
                if not isinstance(mat_pid, str) or mat_pid not in base_mats or mat_pidx is None or not (0 <= int(str(mat_pidx)) < len(base_mats[mat_pid])):
                    base_failures.append(f"Object id={c_oid} references invalid basematerials pid={mat_pid!r}, pindex={mat_pidx!r}.")
                pname = part_name_by_id.get(c_oid, str(c_obj.get("name", f"obj_{c_oid}")))
                resolved_instances.append((c_oid, pname, slot_i, c_obj, m_tot))
        else:
            if not root_obj["has_mesh"]:
                base_failures.append(f"Build object id={oid} contains neither <components> nor <mesh>.")
                continue
            referenced_mesh_ids.add(oid)
            slot_i = part_slot_by_id.get(oid, -1)
            if slot_i < 1:
                base_failures.append(f"Missing valid extruder metadata in model_settings.config for object id={oid}.")
            pname = part_name_by_id.get(oid, str(root_obj.get("name", f"obj_{oid}")))
            resolved_instances.append((oid, pname, slot_i, root_obj, m_item))

    orphans = resource_mesh_ids - referenced_mesh_ids
    if orphans:
        base_failures.append(f"Unreferenced orphaned mesh objects in 3MF <resources>: {sorted(orphans)}.")

    mfs: list[m3d.Manifold] = []
    mfs_simp_cache: dict[int, m3d.Manifold] = {}
    reloaded_part_entries: list[tuple[str, int, m3d.Manifold, np.ndarray, np.ndarray]] = []
    part_surface_areas: list[float] = []
    reloaded_by_slot: dict[int, m3d.Manifold] = {}
    reloaded_by_name: dict[str, m3d.Manifold] = {}
    all_pts: list[np.ndarray] = []
    all_wt = True

    for oid, pname, slot_i, obj_rec, m_tot in resolved_instances:
        vs_raw = obj_rec.get("vertices")
        fs_raw = obj_rec.get("faces")
        vs = np.asarray(vs_raw, dtype=np.float64) if vs_raw is not None else np.zeros((0, 3), dtype=np.float64)
        fs = np.asarray(fs_raw, dtype=np.int64) if fs_raw is not None else np.zeros((0, 3), dtype=np.int64)
        if len(vs) == 0 or len(fs) == 0:
            all_wt = False
            base_failures.append(f"Object id={oid} has empty geometry.")
            continue
        vs_tx = vs if np.allclose(m_tot, np.eye(4), atol=1e-13) else (vs @ m_tot[:3, :3] + m_tot[3, :3])
        all_pts.append(vs_tx)
        g = trimesh.Trimesh(vertices=vs_tx, faces=fs, process=False)
        is_wt, _, _ = _compact_mesh_integrity_stats(vs_tx, fs)
        if not is_wt:
            all_wt = False
        try:
            mf = trimesh_to_manifold(g, allow_repair=False)
            mfs.append(mf)
            part_surface_areas.append(float(mf.surface_area()) if hasattr(mf, "surface_area") else float(g.area))
            reloaded_part_entries.append((pname, slot_i, mf, vs_tx, fs))
            reloaded_by_name[pname] = (reloaded_by_name[pname] + mf) if pname in reloaded_by_name else mf
            if slot_i >= 1:
                reloaded_by_slot[slot_i] = (reloaded_by_slot[slot_i] + mf) if slot_i in reloaded_by_slot else mf
        except Exception as exc:
            all_wt = False
            base_failures.append(f"Object id={oid} manifold reload failed: {exc}")

    def _get_simp(idx_m: int) -> m3d.Manifold:
        if idx_m not in mfs_simp_cache:
            ms = mfs[idx_m].simplify(1e-7)
            mfs_simp_cache[idx_m] = ms if not ms.is_empty() else mfs[idx_m]
        return mfs_simp_cache[idx_m]

    exact_part_match: dict[int, tuple[m3d.Manifold, float, float]] = {}
    if provenance_parts is not None and len(reloaded_part_entries) == len(mfs):
        for idx_p, (pname, slot_i, got_mf, vs_tx, fs_tx) in enumerate(reloaded_part_entries):
            exp_pair = provenance_parts.get(pname)
            if exp_pair is None:
                continue
            exp_mf, exp_slot = exp_pair
            if int(slot_i) != int(exp_slot):
                continue
            vol_delta_p = abs(float(got_mf.volume()) - float(exp_mf.volume())) if got_mf.status() == m3d.Error.NoError else float("inf")
            if got_mf.status() == m3d.Error.NoError and vol_delta_p <= 1e-5:
                exp_mesh_raw = exp_mf.to_mesh64() if hasattr(exp_mf, "to_mesh64") else exp_mf.to_mesh()
                exp_v = np.asarray(exp_mesh_raw.vert_properties[:, :3], dtype=np.float64)
                exp_f = np.asarray(exp_mesh_raw.tri_verts, dtype=np.int64)
                max_v_disp = (
                    0.0
                    if len(vs_tx) == 0 and len(exp_v) == 0
                    else (float(np.max(np.abs(vs_tx - exp_v))) if len(vs_tx) == len(exp_v) else float("inf"))
                )
                if (
                    len(vs_tx) == len(exp_v)
                    and len(fs_tx) == len(exp_f)
                    and np.array_equal(fs_tx, exp_f)
                    and max_v_disp <= 1e-7
                ):
                    exact_part_match[idx_p] = (exp_mf, max_v_disp, float(vol_delta_p))
                del exp_mesh_raw, exp_v, exp_f

    max_pw = 0.0
    sum_pw = 0.0
    reloaded_overlaps_valid = True
    pairwise_overlap_audit: list[dict[str, object]] = []
    ambiguous_overlap_pairs_count = 0
    resolved_overlap_pairs_count = 0
    unresolved_overlap_pairs_count = 0
    mfs_bbs = [_safe_bbox(m) for m in mfs]
    for i in range(len(mfs)):
        bb_i = mfs_bbs[i]
        for j in range(i + 1, len(mfs)):
            if _aabbs_disjoint(bb_i, mfs_bbs[j]):
                continue
            inter = mfs[i] ^ mfs[j]
            if inter.status() != m3d.Error.NoError:
                reloaded_overlaps_valid = False
                unresolved_overlap_pairs_count += 1
                base_failures.append(f"3MF reloaded overlap {i}^{j} returned invalid status {inter.status()}.")
                continue
            if not inter.is_empty():
                raw_iv = float(inter.volume())
                local_fails: list[str] = []
                iv, ok_iv = _check_signed_volume_constituent(
                    raw_iv, f"reloaded_overlap_{i}_{j}", failures=local_fails
                )
                if (not ok_iv or iv is None) or iv > MAX_OVERLAP_ABS_MM3:
                    ambiguous_overlap_pairs_count += 1
                    si = _get_simp(i)
                    sj = _get_simp(j)
                    eq_i, eq_sd_i, eq_bb_i, eq_reason_i = _verify_manifold_geometric_equivalence(mfs[i], si)
                    eq_j, eq_sd_j, eq_bb_j, eq_reason_j = _verify_manifold_geometric_equivalence(mfs[j], sj)
                    geom_equiv_ok = bool(eq_i and eq_j)
                    inter_s = (si ^ sj) if geom_equiv_ok else m3d.Manifold()
                    simp_fails: list[str] = []
                    ivs: float | None = None
                    ok_ivs = False
                    if geom_equiv_ok and inter_s.status() == m3d.Error.NoError:
                        raw_ivs = float(inter_s.volume()) if not inter_s.is_empty() else 0.0
                        ivs, ok_ivs = _check_signed_volume_constituent(
                            raw_ivs, f"reloaded_simplified_overlap_{i}_{j}", failures=simp_fails
                        )
                    resolved_clean = False
                    resolution_method = "unresolved"
                    extra_audit: dict[str, object] = {
                        "pair": [i, j],
                        "raw_overlap_mm3": raw_iv,
                        "simp_equiv_i_ok": eq_i,
                        "simp_equiv_i_reason": eq_reason_i,
                        "simp_equiv_i_sym_diff_mm3": eq_sd_i if np.isfinite(eq_sd_i) else None,
                        "simp_equiv_i_bbox_disp_mm": eq_bb_i if np.isfinite(eq_bb_i) else None,
                        "simp_equiv_j_ok": eq_j,
                        "simp_equiv_j_reason": eq_reason_j,
                        "simp_equiv_j_sym_diff_mm3": eq_sd_j if np.isfinite(eq_sd_j) else None,
                        "simp_equiv_j_bbox_disp_mm": eq_bb_j if np.isfinite(eq_bb_j) else None,
                        "simplified_overlap_mm3": ivs,
                    }
                    if ok_ivs and ivs is not None and ivs <= MAX_OVERLAP_ABS_MM3:
                        iv = ivs
                        ok_iv = True
                        resolved_clean = True
                        resolution_method = "simplify_1e_7_geom_equiv"
                        resolved_overlap_pairs_count += 1
                    elif i in exact_part_match and j in exact_part_match:
                        exp_i, disp_i, vdelt_i = exact_part_match[i]
                        exp_j, disp_j, vdelt_j = exact_part_match[j]
                        inter_exp = exp_i ^ exp_j
                        if inter_exp.status() == m3d.Error.NoError:
                            raw_ive = float(inter_exp.volume()) if not inter_exp.is_empty() else 0.0
                            ive, ok_ive = _check_signed_volume_constituent(
                                raw_ive, f"prexml_exact_overlap_{i}_{j}", failures=[]
                            )
                            extra_audit["prexml_exact_overlap_mm3"] = ive
                            extra_audit["prexml_max_vertex_disp_mm"] = max(disp_i, disp_j)
                            extra_audit["prexml_max_part_volume_delta_mm3"] = max(vdelt_i, vdelt_j)
                            if ok_ive and ive is not None and ive <= MAX_OVERLAP_ABS_MM3:
                                iv = ive
                                ok_iv = True
                                resolved_clean = True
                                resolution_method = "prexml_exact_provenance"
                                resolved_overlap_pairs_count += 1
                    if not resolved_clean:
                        reloaded_overlaps_valid = False
                        unresolved_overlap_pairs_count += 1
                        base_failures.extend(local_fails)
                        base_failures.extend(simp_fails)
                        if geom_equiv_ok and inter_s.status() != m3d.Error.NoError:
                            base_failures.append(
                                f"3MF reloaded simplified overlap {i}^{j} returned invalid status {inter_s.status()}."
                            )
                        elif not local_fails and not simp_fails:
                            base_failures.append(
                                f"3MF reloaded overlap {i}^{j} remained unresolved "
                                f"(raw={raw_iv:.6f} mm3, simplified={ivs}, geom_equiv={geom_equiv_ok})."
                            )
                    extra_audit["resolution_method"] = resolution_method
                    extra_audit["resolved_overlap_mm3"] = iv if (ok_iv and iv is not None) else None
                    extra_audit["resolved_clean"] = resolved_clean
                    pairwise_overlap_audit.append(extra_audit)
                if ok_iv and iv is not None:
                    max_pw = max(max_pw, iv)
                    sum_pw += max(0.0, iv)

    pts_concat = np.vstack(all_pts) if all_pts else np.zeros((0, 3), dtype=np.float64)
    return {
        "val": val,
        "base_failures": base_failures,
        "item_root_mat": item_root_mat,
        "mfs": mfs,
        "part_surface_areas": part_surface_areas,
        "reloaded_part_entries": reloaded_part_entries,
        "reloaded_by_slot": reloaded_by_slot,
        "reloaded_by_name": reloaded_by_name,
        "exact_part_match": exact_part_match,
        "all_wt": all_wt,
        "max_pw": max_pw,
        "sum_pw": sum_pw,
        "reloaded_overlaps_valid": reloaded_overlaps_valid,
        "pairwise_overlap_audit": pairwise_overlap_audit,
        "ambiguous_overlap_pairs_count": ambiguous_overlap_pairs_count,
        "resolved_overlap_pairs_count": resolved_overlap_pairs_count,
        "unresolved_overlap_pairs_count": unresolved_overlap_pairs_count,
        "pts_concat": pts_concat,
    }


def _evaluate_reload_verdict(
    loaded: dict[str, object],
    expected_union_mf: m3d.Manifold,
    *,
    expected_translation_xyz: tuple[float, float, float] | None = None,
    expected_slot_manifolds: dict[int, m3d.Manifold] | None = None,
    compare_in_bed_frame: bool = False,
    expected_part_manifolds: dict[str, tuple[m3d.Manifold, int]] | None = None,
) -> tuple[dict[str, object], m3d.Manifold, dict[int, m3d.Manifold], dict[str, m3d.Manifold], np.ndarray]:
    """Evaluate a roundtrip verdict (per-part OR full-CAD union/measure-bound) on parsed 3MF parts."""
    failures: list[str] = list(loaded["base_failures"])  # type: ignore[arg-type]
    item_root_mat: np.ndarray = loaded["item_root_mat"]  # type: ignore[assignment]
    mfs: list[m3d.Manifold] = loaded["mfs"]  # type: ignore[assignment]
    part_surface_areas: list[float] = loaded["part_surface_areas"]  # type: ignore[assignment]
    reloaded_part_entries: list[tuple[str, int, m3d.Manifold, np.ndarray, np.ndarray]] = loaded["reloaded_part_entries"]  # type: ignore[assignment]
    reloaded_by_slot: dict[int, m3d.Manifold] = dict(loaded["reloaded_by_slot"])  # type: ignore[arg-type]
    reloaded_by_name: dict[str, m3d.Manifold] = loaded["reloaded_by_name"]  # type: ignore[assignment]
    exact_part_match: dict[int, tuple[m3d.Manifold, float, float]] = loaded["exact_part_match"]  # type: ignore[assignment]
    all_wt = bool(loaded["all_wt"])
    max_pw = float(loaded["max_pw"])
    sum_pw = float(loaded["sum_pw"])
    reloaded_overlaps_valid = bool(loaded["reloaded_overlaps_valid"])
    pts_concat: np.ndarray = loaded["pts_concat"]  # type: ignore[assignment]

    if compare_in_bed_frame or expected_slot_manifolds is not None or expected_part_manifolds is not None:
        exp_cmp = expected_union_mf
    elif expected_translation_xyz is not None:
        exp_cmp = expected_union_mf.translate(list(expected_translation_xyz))
    else:
        if not np.allclose(item_root_mat[:3, :3], np.eye(3), atol=1e-6):
            failures.append("3MF <item> applies non-identity rotation in unframed comparison.")
        exp_cmp = expected_union_mf.translate(item_root_mat[3, :3].tolist())

    per_slot_sym_diff: dict[int, float] = {}
    exp_slots_clean: dict[int, m3d.Manifold] = {}
    sym_diff: float | None = 0.0
    sym_diff_method = "direct_union"
    raw_union_sym_diff_out: float | None = None
    measure_bound_sym_diff_out: float | None = None
    per_part_excess_vs_cad_mm3: float | None = None
    measure_bound_terms: dict[str, float] | None = None
    reloaded_union = m3d.Manifold()

    if expected_part_manifolds is not None:
        sym_diff_method = "per_part_expected_diff"
        parts_ok = len(reloaded_part_entries) == len(expected_part_manifolds) and set(reloaded_by_name.keys()) == set(expected_part_manifolds.keys())
        if not parts_ok:
            failures.append(
                f"3MF part mismatch: expected {sorted(expected_part_manifolds)}, got {[e[0] for e in reloaded_part_entries]}."
            )
        slots_ok = True
        part_sum_valid = True
        reloaded_by_slot_used: dict[int, m3d.Manifold] = {}
        for idx_p, (pname, slot_i, got_mf, _vs_tx, _fs_tx) in enumerate(reloaded_part_entries):
            exp_pair = expected_part_manifolds.get(pname)
            if exp_pair is None:
                continue
            exp_mf, exp_slot = exp_pair
            if int(slot_i) != int(exp_slot):
                slots_ok = False
                failures.append(f"3MF part {pname} slot mismatch: expected {exp_slot}, got {slot_i}.")

            if idx_p in exact_part_match:
                sd_p: float | None = 0.0
                sd_ok = True
            else:
                _, _, sd_p, sd_ok = _combine_sym_diff_constituents(
                    float((exp_mf - got_mf).volume()),
                    float((got_mf - exp_mf).volume()),
                    f"part_{pname}_diff_a",
                    f"part_{pname}_diff_b",
                    label_sum=f"part_{pname}_sym_diff",
                    failures=failures,
                )
            if not sd_ok or sd_p is None:
                part_sum_valid = False
            else:
                per_slot_sym_diff[int(exp_slot)] = per_slot_sym_diff.get(int(exp_slot), 0.0) + max(0.0, sd_p)
                if sd_p > MAX_ROUNDTRIP_SYMMETRIC_DIFF_ABS_MM3:
                    failures.append(
                        f"3MF part {pname} (slot {exp_slot}) geometry symmetric diff {sd_p:.6f} mm3 > {MAX_ROUNDTRIP_SYMMETRIC_DIFF_ABS_MM3} mm3."
                    )
            reloaded_by_slot_used[int(slot_i)] = got_mf if int(slot_i) not in reloaded_by_slot_used else reloaded_by_slot_used[int(slot_i)]
        reloaded_by_slot = reloaded_by_slot_used

        exp_vol_sum = float(sum(float(v[0].volume()) for v in expected_part_manifolds.values()))
        got_vol_sum = float(sum(float(e[2].volume()) for e in reloaded_part_entries))
        vol_delta = abs(got_vol_sum - exp_vol_sum)
        if parts_ok and slots_ok and part_sum_valid and max_pw <= MAX_OVERLAP_ABS_MM3 and vol_delta <= MAX_ROUNDTRIP_SYMMETRIC_DIFF_ABS_MM3:
            sym_diff = float(sum(per_slot_sym_diff.values()))
        elif not part_sum_valid:
            sym_diff = None
        else:
            reloaded_union = _union_core_and_parts(mfs)
            _, _, sym_diff, _ = _combine_sym_diff_constituents(
                float((exp_cmp - reloaded_union).volume()),
                float((reloaded_union - exp_cmp).volume()),
                "roundtrip_diff_a",
                "roundtrip_diff_b",
                label_sum="roundtrip_sym_diff",
                failures=failures,
            )
            raw_union_sym_diff_out = sym_diff
    else:
        reloaded_union = _union_core_and_parts(mfs)
        slot_sum_valid = True
        if expected_slot_manifolds is not None:
            exp_slots_clean = {int(k): v for k, v in expected_slot_manifolds.items() if not v.is_empty()}
            if set(reloaded_by_slot.keys()) != set(exp_slots_clean.keys()):
                failures.append(
                    f"3MF slot mapping mismatch: expected slots {sorted(exp_slots_clean)}, got {sorted(reloaded_by_slot)}."
                )
            for s_idx, exp_s in sorted(exp_slots_clean.items()):
                got_s = reloaded_by_slot.get(s_idx)
                if got_s is None:
                    continue
                _, _, sd, sd_ok = _combine_sym_diff_constituents(
                    float((exp_s - got_s).volume()),
                    float((got_s - exp_s).volume()),
                    f"slot_{s_idx}_diff_a",
                    f"slot_{s_idx}_diff_b",
                    label_sum=f"slot_{s_idx}_sym_diff",
                    failures=failures,
                )
                if not sd_ok or sd is None:
                    slot_sum_valid = False
                else:
                    per_slot_sym_diff[s_idx] = sd
                    if sd > MAX_ROUNDTRIP_SYMMETRIC_DIFF_ABS_MM3:
                        failures.append(f"3MF slot {s_idx} geometry symmetric diff {sd:.6f} mm3 > {MAX_ROUNDTRIP_SYMMETRIC_DIFF_ABS_MM3} mm3.")

        raw_union_failures: list[str] = []
        _, _, raw_sym_diff, union_ok = _combine_sym_diff_constituents(
            float((exp_cmp - reloaded_union).volume()),
            float((reloaded_union - exp_cmp).volume()),
            "roundtrip_union_diff_a",
            "roundtrip_union_diff_b",
            label_sum="roundtrip_union_sym_diff",
            failures=raw_union_failures,
        )
        raw_union_sym_diff_out = raw_sym_diff if union_ok else None
        vol_delta = abs(float(reloaded_union.volume()) - float(exp_cmp.volume()))
        if (
            expected_slot_manifolds is not None
            and slot_sum_valid
            and set(reloaded_by_slot.keys()) == set(exp_slots_clean.keys())
            and len(per_slot_sym_diff) == len(exp_slots_clean)
            and vol_delta <= MAX_ROUNDTRIP_SYMMETRIC_DIFF_ABS_MM3
        ):
            slot_sum = float(sum(per_slot_sym_diff.values()))
            sym_diff = min(raw_sym_diff, slot_sum) if (union_ok and raw_sym_diff is not None) else slot_sum
            sym_diff_method = "slot_sum_bound"
            if sym_diff > MAX_ROUNDTRIP_SYMMETRIC_DIFF_ABS_MM3:
                failures.extend(raw_union_failures)
        elif union_ok and raw_sym_diff is not None and raw_sym_diff <= MAX_ROUNDTRIP_SYMMETRIC_DIFF_ABS_MM3:
            sym_diff = raw_sym_diff
        elif all_wt and len(mfs) > 0 and reloaded_overlaps_valid and max_pw <= MAX_OVERLAP_ABS_MM3:
            # Independent Lebesgue measure-theoretic bound against untouched CAD exp_cmp (O),
            # avoiding false coplanar XML batch_boolean(Add) union drops when originalID is stripped:
            # vol(O Δ U P_k) <= |vol(O) - sum_k vol(P_k)| + sum_{i<j} vol(P_i ^ P_j) + 2 * sum_k vol(P_k \ O)
            exc_fails: list[str] = []
            exc_vals: list[float] = []
            exc_ok = True
            for idx_k, pmf_k in enumerate(mfs):
                if pmf_k.is_empty():
                    exc_vals.append(0.0)
                    continue
                diff_k = pmf_k - exp_cmp
                local_exc_fails: list[str] = []
                ex_v: float | None = None
                ok_ex = False
                if diff_k.status() != m3d.Error.NoError:
                    local_exc_fails.append(f"part_{idx_k}_excess_vs_cad returned invalid status {diff_k.status()}.")
                else:
                    raw_ex = float(diff_k.volume()) if not diff_k.is_empty() else 0.0
                    ex_v, ok_ex = _check_signed_volume_constituent(
                        raw_ex, f"part_{idx_k}_excess_vs_cad", failures=local_exc_fails
                    )
                if (not ok_ex or ex_v is None or ex_v > MAX_ROUNDTRIP_SYMMETRIC_DIFF_ABS_MM3) and idx_k in exact_part_match:
                    exp_k = exact_part_match[idx_k][0]
                    diff_pre = exp_k - exp_cmp
                    if diff_pre.status() == m3d.Error.NoError:
                        raw_pre = float(diff_pre.volume()) if not diff_pre.is_empty() else 0.0
                        pre_fails: list[str] = []
                        ex_pre, ok_pre = _check_signed_volume_constituent(
                            raw_pre, f"part_{idx_k}_prexml_excess_vs_cad", failures=pre_fails
                        )
                        if ok_pre and ex_pre is not None and ex_pre <= MAX_ROUNDTRIP_SYMMETRIC_DIFF_ABS_MM3:
                            ex_v = ex_pre
                            ok_ex = True
                            local_exc_fails = []
                if not ok_ex or ex_v is None:
                    exc_ok = False
                    exc_fails.extend(local_exc_fails)
                else:
                    exc_vals.append(max(0.0, float(ex_v)))
            if exc_ok:
                tot_excess = float(sum(exc_vals))
                v_orig = float(exp_cmp.volume())
                v_sum = float(sum(float(m.volume()) for m in mfs))
                vol_abs_term = abs(v_orig - v_sum)
                m_bound = vol_abs_term + sum_pw + 2.0 * tot_excess
                per_part_excess_vs_cad_mm3 = tot_excess
                measure_bound_sym_diff_out = m_bound
                measure_bound_terms = {
                    "volume_delta_abs_mm3": float(vol_abs_term),
                    "sum_pairwise_overlap_mm3": float(sum_pw),
                    "per_part_excess_vs_cad_mm3": float(tot_excess),
                    "total_measure_bound_mm3": float(m_bound),
                }
                if m_bound <= MAX_ROUNDTRIP_SYMMETRIC_DIFF_ABS_MM3:
                    sym_diff = m_bound
                    sym_diff_method = "measure_theoretic_bound_over_disjoint_parts"
                else:
                    failures.extend(raw_union_failures)
                    failures.extend(exc_fails)
                    sym_diff = min(raw_sym_diff, m_bound) if (union_ok and raw_sym_diff is not None) else m_bound
            else:
                failures.extend(raw_union_failures)
                failures.extend(exc_fails)
                sym_diff = raw_sym_diff if union_ok else None
        else:
            failures.extend(raw_union_failures)
            sym_diff = raw_sym_diff if union_ok else None

    if not all_wt or len(mfs) == 0:
        failures.append("3MF reloaded geometries not watertight/valid manifold.")
    if not reloaded_overlaps_valid:
        failures.append("3MF reloaded pairwise overlap audit INVALID due to negative/corrupt intersection constituent.")
    if max_pw > MAX_OVERLAP_ABS_MM3:
        failures.append(f"3MF reloaded pairwise overlap {max_pw:.6f} mm3 > {MAX_OVERLAP_ABS_MM3} mm3.")
    if sym_diff is not None and sym_diff > MAX_ROUNDTRIP_SYMMETRIC_DIFF_ABS_MM3:
        failures.append(f"3MF reloaded union symmetric diff {sym_diff:.6f} mm3 > {MAX_ROUNDTRIP_SYMMETRIC_DIFF_ABS_MM3} mm3.")

    max_disp_all = max((disp for _, disp, _ in exact_part_match.values()), default=0.0)
    max_vdelt_all = max((vd for _, _, vd in exact_part_match.values()), default=0.0)
    vol_unc_bound = sum(
        disp * part_surface_areas[idx_p]
        for idx_p, (_, disp, _) in exact_part_match.items()
        if idx_p < len(part_surface_areas)
    )
    numerical_uncertainty = {
        "provenance_matched_parts_count": int(len(exact_part_match)),
        "total_reloaded_parts_count": int(len(mfs)),
        "max_vertex_disp_mm": float(max_disp_all),
        "max_part_volume_delta_mm3": float(max_vdelt_all),
        "provenance_volume_uncertainty_upper_bound_mm3": float(vol_unc_bound),
        "measure_bound_terms": measure_bound_terms,
        "provenance_note": (
            "Provenance match within <= 1e-7 mm quantifies numeric vertex/topology displacement; "
            "it is not literal symbolic B-Rep identity. Raw union and resolved metrics are reported separately."
        ),
    }

    summary = {
        "roundtrip_passed": len(failures) == 0,
        "all_watertight": all_wt,
        "reloaded_parts": len(mfs),
        "used_physical_slots": sorted(reloaded_by_slot.keys()),
        "pairwise_overlaps_valid": reloaded_overlaps_valid,
        "max_pairwise_overlap_mm3": max_pw if reloaded_overlaps_valid else None,
        "sum_pairwise_overlap_mm3": sum_pw if reloaded_overlaps_valid else None,
        "pairwise_overlap_audit": loaded["pairwise_overlap_audit"],
        "ambiguous_overlap_pairs_count": int(loaded["ambiguous_overlap_pairs_count"]),  # type: ignore[arg-type]
        "resolved_overlap_pairs_count": int(loaded["resolved_overlap_pairs_count"]),  # type: ignore[arg-type]
        "unresolved_overlap_pairs_count": int(loaded["unresolved_overlap_pairs_count"]),  # type: ignore[arg-type]
        "symmetric_diff_mm3": sym_diff,
        "symmetric_diff_verification_method": sym_diff_method,
        "raw_union_symmetric_diff_mm3": raw_union_sym_diff_out,
        "measure_bound_symmetric_diff_mm3": measure_bound_sym_diff_out,
        "per_part_excess_vs_cad_mm3": per_part_excess_vs_cad_mm3,
        "numerical_uncertainty": numerical_uncertainty,
        "per_slot_symmetric_diff_mm3": per_slot_sym_diff,
        "failures": failures,
        "threemf_validation": loaded["val"],
        "signed_volume_artifact_tol_mm3": SIGNED_VOLUME_ARTIFACT_TOL_MM3,
    }
    return summary, reloaded_union, reloaded_by_slot, reloaded_by_name, pts_concat


def _reload_3mf_manifolds_and_verify(
    threemf_path: str | Path,
    expected_union_mf: m3d.Manifold,
    protected_boxes: list[tuple[tuple[float, float, float], tuple[float, float, float]]] | None = None,
    expected_translation_xyz: tuple[float, float, float] | None = None,
    expected_slot_manifolds: dict[int, m3d.Manifold] | None = None,
    compare_in_bed_frame: bool = False,
    expected_part_manifolds: dict[str, tuple[m3d.Manifold, int]] | None = None,
    provenance_part_manifolds: dict[str, tuple[m3d.Manifold, int]] | None = None,
) -> tuple[dict[str, object], m3d.Manifold, dict[int, m3d.Manifold], dict[str, m3d.Manifold], np.ndarray]:
    """Strictly parse 3MF build/components graph, XML transforms, basematerials & extruder metadata,
    reload geometries in bed frame, verify overlaps, symmetric diff, and per-slot fidelity.
    """
    prov_parts = expected_part_manifolds if expected_part_manifolds is not None else provenance_part_manifolds
    loaded = _load_and_audit_3mf_parts(threemf_path, provenance_parts=prov_parts)
    return _evaluate_reload_verdict(
        loaded,
        expected_union_mf,
        expected_translation_xyz=expected_translation_xyz,
        expected_slot_manifolds=expected_slot_manifolds,
        compare_in_bed_frame=compare_in_bed_frame,
        expected_part_manifolds=expected_part_manifolds,
    )


def _reload_3mf_dual_audit(
    threemf_path: str | Path,
    expected_union_mf: m3d.Manifold,
    expected_part_manifolds: dict[str, tuple[m3d.Manifold, int]],
    *,
    compare_in_bed_frame: bool = True,
) -> tuple[dict[str, object], dict[str, object], np.ndarray]:
    """Parse and reload 3MF ONCE and evaluate BOTH independent verdicts:
    (1) per-part named fidelity and (2) full-CAD union/measure-bound complementarity.
    """
    loaded = _load_and_audit_3mf_parts(threemf_path, provenance_parts=expected_part_manifolds)
    rt_part, _, _, _, reloaded_pts = _evaluate_reload_verdict(
        loaded,
        expected_union_mf,
        expected_slot_manifolds=None,
        compare_in_bed_frame=compare_in_bed_frame,
        expected_part_manifolds=expected_part_manifolds,
    )
    rt_cad, _, _, _, _ = _evaluate_reload_verdict(
        loaded,
        expected_union_mf,
        expected_slot_manifolds=None,
        compare_in_bed_frame=compare_in_bed_frame,
        expected_part_manifolds=None,
    )
    return rt_part, rt_cad, reloaded_pts


def verify_3mf_roundtrip_against_cad(
    threemf_path: str | Path,
    expected_union_mf: m3d.Manifold,
    protected_boxes: list[tuple[tuple[float, float, float], tuple[float, float, float]]] | None = None,
    expected_translation_xyz: tuple[float, float, float] | None = None,
    expected_slot_manifolds: dict[int, m3d.Manifold] | None = None,
    compare_in_bed_frame: bool = False,
    provenance_part_manifolds: dict[str, tuple[m3d.Manifold, int]] | None = None,
) -> dict[str, object]:
    """Reload exported 3MF XML meshes/transforms/slots strictly and verify against expected CAD geometry."""
    summary, _, _, _, _ = _reload_3mf_manifolds_and_verify(
        threemf_path,
        expected_union_mf,
        protected_boxes=protected_boxes,
        expected_translation_xyz=expected_translation_xyz,
        expected_slot_manifolds=expected_slot_manifolds,
        compare_in_bed_frame=compare_in_bed_frame,
        provenance_part_manifolds=provenance_part_manifolds,
    )
    return summary


_DEFAULT_VERIFY_3MF_ROUNDTRIP_AGAINST_CAD = verify_3mf_roundtrip_against_cad


def apply_nondestructive_surface_painting(
    original_mesh: trimesh.Trimesh,
    image: Image.Image,
    filaments: list[Filament],
    *,
    paint_mask: PaintableSurfaceMask = PaintableSurfaceMask(),
    protected_mask: ProtectedGeometryMask = ProtectedGeometryMask(),
    optical_model: str = "kubelka_munk",
    matching_mode: str = "hybrid_adaptive_roi",
    layer_height_mm: float = 0.12,
    max_top_layers: int = 5,
    selective_dither_de: float = 3.5,
    nx: int = 120,
    ny: int = 120,
    roi_mask_nodes: np.ndarray | None = None,
    roi_regions: list[object] | None = None,
    roi_coord_space: str = "uv_grid",
    roi_summary_override: dict[str, object] | None = None,
    image_transform: tuple[tuple[float, float], float, float] | None = None,
    smart_hybrid_config: object | None = None,
    orig_manifold: m3d.Manifold | None = None,
    allow_repair: bool = True,
    compute_backend: str = "gpu_auto",
    raycaster: SharedMeshRaycaster | None = None,
    conservative_extra_margin_mm: float = 0.0,
) -> NonDestructiveResult:
    """Apply conformal 1..8 filament decoration non-destructively onto any arbitrary CAD mesh."""
    t0 = time.perf_counter()
    if paint_mask.selected_face_ids is not None:
        return apply_nondestructive_region_painting(
            original_mesh,
            image,
            filaments,
            paint_mask=paint_mask,
            protected_mask=protected_mask,
            optical_model=optical_model,
            matching_mode=matching_mode,
            layer_height_mm=layer_height_mm,
            max_top_layers=max_top_layers,
            selective_dither_de=selective_dither_de,
            allow_repair=allow_repair,
            roi_regions=roi_regions,
            roi_coord_space=roi_coord_space,
            image_offset_xy=image_transform[0] if image_transform is not None else (0.0, 0.0),
            image_scale=image_transform[1] if image_transform is not None else 1.0,
            image_rotation_deg=image_transform[2] if image_transform is not None else 0.0,
            smart_hybrid_config=smart_hybrid_config,
            orig_manifold=orig_manifold,
            conservative_extra_margin_mm=conservative_extra_margin_mm,
        )
    if orig_manifold is not None:
        orig_mf = orig_manifold
        snap = _mesh_topology_snapshot(original_mesh)
        pre_repair_audit = {
            "pre_repair": snap,
            "post_repair": snap,
            "repair_applied": False,
            "post_manifold_status": str(orig_mf.status()),
            "post_manifold_volume_mm3": float(orig_mf.volume()),
        }
    else:
        orig_mf, pre_repair_audit = trimesh_to_manifold_audited(original_mesh, allow_repair=allow_repair)

    mesh_for_ray = manifold_to_trimesh(orig_mf) if not bool(pre_repair_audit["pre_repair"]["is_watertight"]) else original_mesh
    rc_world = raycaster or SharedMeshRaycaster(mesh_for_ray, default_chunk_size=1024)
    bmin, bmax = mesh_for_ray.bounds

    def _sample_grid_rays(ug: np.ndarray, vg: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
        sh = ug.shape
        if paint_mask.mode == "cylindrical_radial":
            r_max = float(np.max(np.hypot(mesh_for_ray.vertices[:, 0], mesh_for_ray.vertices[:, 1]))) + 10.0
            origins = np.column_stack([r_max * np.cos(ug.ravel()), r_max * np.sin(ug.ravel()), vg.ravel()])
            dirs = np.column_stack([-np.cos(ug.ravel()), -np.sin(ug.ravel()), np.zeros(ug.size)])
        else:
            ui, vi, di, ray_sign = _axis_basis(paint_mask.mode)
            start_d = float(bmax[di]) + 15.0 if ray_sign < 0 else float(bmin[di]) - 15.0
            origins = np.zeros((ug.size, 3), dtype=np.float64)
            origins[:, ui] = ug.ravel()
            origins[:, vi] = vg.ravel()
            origins[:, di] = start_d
            dirs = np.zeros((ug.size, 3), dtype=np.float64)
            dirs[:, di] = ray_sign

        locs, rids, tri_ids = rc_world.intersects_location_chunked(origins, dirs, multiple_hits=True, chunk_size=1024)
        buckets: dict[int, list[tuple[float, float, float, np.ndarray]]] = defaultdict(list)
        for loc, rid, tid in zip(locs, rids, tri_ids):
            if paint_mask.mode == "cylindrical_radial":
                out_r = -dirs[int(rid)]
                signed_r = float(loc[0] * out_r[0] + loc[1] * out_r[1])
                if signed_r <= 0.0:
                    continue
                proj_d = signed_r
                dot_n = float(np.dot(mesh_for_ray.face_normals[int(tid)], out_r))
                score = signed_r
            else:
                ui, vi, di, ray_sign = _axis_basis(paint_mask.mode)
                proj_d = float(loc[di])
                dot_n = float(mesh_for_ray.face_normals[int(tid)][di] * (-ray_sign))
                score = -proj_d * ray_sign
            buckets[int(rid)].append((score, proj_d, dot_n, loc))

        d_out_a = np.full(ug.size, np.nan, dtype=np.float64)
        d_in_a = np.full(ug.size, np.nan, dtype=np.float64)
        ncos_a = np.zeros(ug.size, dtype=np.float64)
        pts_a = np.full((ug.size, 3), np.nan, dtype=np.float64)
        mh_a = np.zeros(ug.size, dtype=bool)
        amb = 0
        for rid, items in buckets.items():
            items_s = sorted(items, key=lambda x: x[0], reverse=True)
            ok_ray, d_out, d_in, is_multi = _classify_ray_column(items_s)
            if not ok_ray:
                amb += 1
                continue
            d_out_a[rid] = d_out
            d_in_a[rid] = d_in
            ncos_a[rid] = max(0.0, items_s[0][2])
            pts_a[rid] = items_s[0][3]
            mh_a[rid] = is_multi
        return (
            d_out_a.reshape(sh),
            d_in_a.reshape(sh),
            ncos_a.reshape(sh),
            pts_a.reshape((*sh, 3)),
            mh_a.reshape(sh),
            np.isfinite(d_out_a).reshape(sh),
            amb,
        )

    # 1. Sample rays across surface bounds (planar/curved or cylindrical radial)
    if paint_mask.mode == "cylindrical_radial":
        us = np.linspace(-np.pi * 0.96, np.pi * 0.96, nx, dtype=np.float64)
        vs = np.linspace(float(bmin[2]) - 0.2, float(bmax[2]) + 0.2, ny, dtype=np.float64)
    else:
        ui, vi, _, _ = _axis_basis(paint_mask.mode)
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

    d_outer_g, d_inner_g, ncos_g, pts_flat, multi_hit_g, valid_nodes, ambiguous_rays = _sample_grid_rays(u_grid, v_grid)
    wall_ray_g = np.where(valid_nodes, np.abs(d_outer_g - d_inner_g), 0.0)
    wall_perp_g = wall_ray_g * np.clip(ncos_g, 0.0, 1.0)
    eff_wall_g = np.minimum(wall_ray_g, wall_perp_g)

    # 2. Protected Geometry Mask + Slope-aware Minimum Structural Wall Enforcement
    prot_nodes = np.zeros((ny, nx), dtype=bool)
    if protected_mask.protected_boxes_min_max:
        for pmin, pmax in protected_mask.protected_boxes_min_max:
            inside = (
                valid_nodes
                & (pts_flat[..., 0] >= pmin[0]) & (pts_flat[..., 0] <= pmax[0])
                & (pts_flat[..., 1] >= pmin[1]) & (pts_flat[..., 1] <= pmax[1])
                & (pts_flat[..., 2] >= pmin[2]) & (pts_flat[..., 2] <= pmax[2])
            )
            prot_nodes |= inside

    req_opt_depth = min(max_top_layers * layer_height_mm / 0.55, 1.25)
    min_wall = float(protected_mask.min_structural_wall_mm)
    # Multi-hit rear features get an extra 0.20mm safety buffer above their inner root face when protected
    eff_min_wall_g = min_wall + np.where(protected_mask.protect_multi_hit_rear & multi_hit_g, 0.20, 0.0)
    margin_perp_g = np.where(valid_nodes, eff_wall_g - eff_min_wall_g, -1.0)

    # Probe cell centers and fold minimum interior margin + 3x3 valid-only minimum filter so
    # bilinear hex floors never carve past sharp rear steps/bevels inside a cell.
    u_mid = 0.5 * (u_grid[:-1, :-1] + u_grid[1:, 1:])
    v_mid = 0.5 * (v_grid[:-1, :-1] + v_grid[1:, 1:])
    d_out_m, d_in_m, ncos_m, _, mh_m, valid_m, _ = _sample_grid_rays(u_mid, v_mid)
    wall_ray_m = np.where(valid_m, np.abs(d_out_m - d_in_m), 0.0)
    wall_perp_m = wall_ray_m * np.clip(ncos_m, 0.0, 1.0)
    eff_wall_m = np.minimum(wall_ray_m, wall_perp_m)
    eff_min_m = min_wall + np.where(protected_mask.protect_multi_hit_rear & mh_m, 0.20, 0.0)
    margin_mid = np.where(valid_m, eff_wall_m - eff_min_m, np.inf)

    m_valid_only = np.where(valid_nodes, margin_perp_g, np.inf)
    m_valid_only[:-1, :-1] = np.minimum(m_valid_only[:-1, :-1], margin_mid)
    m_valid_only[:-1, 1:] = np.minimum(m_valid_only[:-1, 1:], margin_mid)
    m_valid_only[1:, :-1] = np.minimum(m_valid_only[1:, :-1], margin_mid)
    m_valid_only[1:, 1:] = np.minimum(m_valid_only[1:, 1:], margin_mid)
    m_3x3 = minimum_filter(m_valid_only, size=3, mode="nearest")
    margin_perp_g = np.where(valid_nodes, np.minimum(margin_perp_g, m_3x3), -1.0)

    slope_ok = ncos_g >= paint_mask.min_normal_cos
    # Zero carving where margin is below 1 print layer! NEVER invent a 0.24 mm carving floor!
    too_thin_nodes = valid_nodes & (~prot_nodes) & slope_ok & (margin_perp_g < layer_height_mm)
    moderate_thin_nodes = valid_nodes & (~prot_nodes) & slope_ok & (margin_perp_g >= layer_height_mm) & (margin_perp_g < req_opt_depth)

    if np.any(too_thin_nodes):
        LOGGER.warning("Excluded %d thin-wall nodes below min_structural_wall_mm=%.2f mm (zero carving).", int(too_thin_nodes.sum()), min_wall)

    paint_nodes = valid_nodes & (~prot_nodes) & slope_ok & (margin_perp_g >= layer_height_mm)
    paint_cells = paint_nodes[:-1, :-1] & paint_nodes[:-1, 1:] & paint_nodes[1:, :-1] & paint_nodes[1:, 1:]
    # Track both excluded-thin cells and moderate-thin fallback cells for audit reporting
    unpaintable_thin_cells = valid_nodes[:-1, :-1] & valid_nodes[:-1, 1:] & valid_nodes[1:, :-1] & valid_nodes[1:, 1:] & (
        too_thin_nodes[:-1, :-1] | too_thin_nodes[:-1, 1:] | too_thin_nodes[1:, :-1] | too_thin_nodes[1:, 1:]
    )
    direct_fb_cells = (
        (moderate_thin_nodes[:-1, :-1] | moderate_thin_nodes[:-1, 1:] | moderate_thin_nodes[1:, :-1] | moderate_thin_nodes[1:, 1:])
        & paint_cells
    )

    if np.any(valid_nodes) and not np.all(valid_nodes):
        _, idx = distance_transform_edt(~valid_nodes, return_indices=True)
        d_outer_f = d_outer_g[tuple(idx)]
    else:
        d_outer_f = np.nan_to_num(d_outer_g, nan=0.0)

    # 3. Optical color matching (explicit ROI only; zero hidden default ROI)
    from engine.optics.post_clamp_optics import reconstruct_post_clamp_optics
    from engine.optics.roi import rasterize_roi_regions
    from engine.optics.smart_hybrid import (
        SmartHybridConfig,
        analyze_layer_cross_sections,
        optimize_smart_hybrid_states,
    )

    rgb_img = image.convert("RGB").resize((nx, ny), Image.Resampling.LANCZOS)
    target_nodal = np.flipud(np.asarray(rgb_img, dtype=np.float64) / 255.0)
    target_cell = 0.25 * (target_nodal[:-1, :-1] + target_nodal[:-1, 1:] + target_nodal[1:, :-1] + target_nodal[1:, 1:])

    if roi_mask_nodes is not None:
        eff_roi_nodes = np.asarray(roi_mask_nodes, dtype=bool)
        roi_defined = bool(np.any(eff_roi_nodes))
        if roi_summary_override is not None:
            roi_summary = dict(roi_summary_override)
            roi_summary["roi_defined"] = roi_defined
        else:
            roi_summary = {
                "roi_defined": roi_defined,
                "roi_scope": "EXPLICIT_NODE_MASK" if roi_defined else "UNIFORM_FULL_SURFACE",
                "roi_area_fraction": round(float(np.mean(eff_roi_nodes)), 4),
                "active_region_count": 1 if roi_defined else 0,
                "coord_space": roi_coord_space,
                "region_names": ["explicit_node_mask"] if roi_defined else [],
            }
    elif roi_regions:
        off_xy, img_sc, img_rot = image_transform if image_transform is not None else ((0.0, 0.0), 1.0, 0.0)
        eff_roi_nodes, roi_summary = rasterize_roi_regions(
            roi_regions,
            ny,
            nx,
            image_offset_xy=off_xy,
            image_scale=img_sc,
            image_rotation_deg=img_rot,
            coord_space=roi_coord_space,
            source_image_size=image.size,
        )
    else:
        eff_roi_nodes = np.zeros((ny, nx), dtype=bool)
        roi_summary = {
            "roi_defined": False,
            "roi_scope": "UNIFORM_FULL_SURFACE",
            "roi_area_fraction": 0.0,
            "active_region_count": 0,
            "coord_space": roi_coord_space,
            "region_names": [],
        }

    roi_defined = bool(roi_summary["roi_defined"])
    roi_cell = (
        eff_roi_nodes[:-1, :-1] | eff_roi_nodes[:-1, 1:] | eff_roi_nodes[1:, :-1] | eff_roi_nodes[1:, 1:]
    ) if roi_defined else np.zeros((ny - 1, nx - 1), dtype=bool)

    eff_layers = 0 if matching_mode == "direct" else max_top_layers
    eff_model = "beer_lambert" if matching_mode in {"direct", "optical_conformal"} else optical_model
    gamut = build_multifilament_gamut(filaments, model=eff_model, layer_height_mm=layer_height_mm, max_top_layers=eff_layers)

    rot_to_bed = _rotation_matrix_to_z_up(paint_mask.mode)
    pts_c_xyz = 0.25 * (
        pts_flat[:-1, :-1] + pts_flat[:-1, 1:] + pts_flat[1:, :-1] + pts_flat[1:, 1:]
    )
    finite_pts_c = np.all(np.isfinite(pts_c_xyz), axis=-1)
    cell_z_bed = np.zeros((ny - 1, nx - 1), dtype=np.float64)
    if np.any(finite_pts_c):
        pts_rot = pts_c_xyz[finite_pts_c] @ rot_to_bed[:3, :3].T
        cell_z_bed[finite_pts_c] = pts_rot[:, 2]

    smart_hybrid_stats: dict[str, object] = {}
    if matching_mode == "smart_hybrid":
        sh_cfg = smart_hybrid_config if isinstance(smart_hybrid_config, SmartHybridConfig) else SmartHybridConfig(
            name="SMART_BALANCED",
            roi_dither_de=selective_dither_de,
        )
        state_cell, sim_cell, smart_hybrid_stats = optimize_smart_hybrid_states(
            target_cell,
            gamut,
            paint_cells,
            cell_z_bed,
            layer_height_mm,
            roi_mask_cells=roi_cell,
            roi_defined=roi_defined,
            config=sh_cfg,
            compute_backend=compute_backend,
        )
    elif matching_mode == "hybrid_adaptive_roi" and roi_defined:
        state_cell, sim_cell, smart_hybrid_stats = match_image_adaptive_swap_budget(
            target_cell,
            gamut,
            roi_mask=roi_cell,
            roi_dither_de_threshold=selective_dither_de,
            compute_backend=compute_backend,
        )
    elif matching_mode == "direct_bg_optical_roi" and roi_defined:
        state_cell, sim_cell, smart_hybrid_stats = match_image_direct_bg_optical_roi(
            target_cell,
            gamut,
            roi_mask=roi_cell,
            roi_dither_de_threshold=selective_dither_de,
            compute_backend=compute_backend,
        )
    else:
        dither = selective_dither_de if matching_mode in {"hybrid", "hybrid_adaptive_roi"} else 0.0
        state_cell, sim_cell = match_image_to_gamut(
            target_cell,
            gamut,
            selective_dither_de_threshold=dither,
            compute_backend=compute_backend,
        )

    if np.any(direct_fb_cells) and protected_mask.protect_low_thickness_fallback == "direct_color":
        from engine.optics.metrics import delta_e_2000
        from engine.optics.beer_lambert import linear_rgb_to_lab, srgb_to_linear
        solid_ids = np.where(gamut.top_idx < 0)[0]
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

    # 4. Exact 3D Protected Volumes + Deterministic Non-Overlapping Boolean Partition
    protected_union_mf = _protected_union_from_boxes(protected_mask.protected_boxes_min_max)
    sign = 1.0 if paint_mask.mode == "cylindrical_radial" else (-_axis_basis(paint_mask.mode)[3])
    overshoot = 0.80

    # Max ray-axis carve keeping perpendicular residual wall >= eff_min_wall_g
    safe_ncos_g = np.maximum(ncos_g, 0.25)
    max_ray_carve_g = np.where(paint_nodes, np.maximum(0.0, margin_perp_g / safe_ncos_g), 0.0)
    pocket_depth_g = np.minimum(max_ray_carve_g, req_opt_depth / np.clip(ncos_g, 0.40, 1.0))

    material_manifolds: dict[int, m3d.Manifold] = {}
    meshes: dict[str, tuple[trimesh.Trimesh, int]] = {}
    used_fils = {0}
    core_mf = orig_mf

    if np.any(paint_cells):
        d_outside = d_outer_f + sign * overshoot
        d_pocket_bot = d_outer_f - sign * pocket_depth_g
        pocket_raw = _build_exact_grid_manifold(u_grid, v_grid, d_outside, d_pocket_bot, paint_cells, paint_mask.mode)
        if not protected_union_mf.is_empty() and not pocket_raw.is_empty():
            pocket_raw = pocket_raw - protected_union_mf
        if not pocket_raw.is_empty() and float(pocket_raw.volume()) > 1e-6:
            core_mf = orig_mf - pocket_raw

        two_layer_cells = paint_cells & (t_cell >= 0)
        ncos_cell = np.clip(0.25 * (ncos_g[:-1, :-1] + ncos_g[:-1, 1:] + ncos_g[1:, :-1] + ncos_g[1:, 1:]), 0.40, 1.0)
        avail_cell = 0.25 * (pocket_depth_g[:-1, :-1] + pocket_depth_g[:-1, 1:] + pocket_depth_g[1:, :-1] + pocket_depth_g[1:, 1:])
        t_surf_cell = np.clip(mm_cell / ncos_cell, layer_height_mm, np.maximum(avail_cell - 0.12, layer_height_mm))
        if np.any(two_layer_cells):
            tz_max_g = np.maximum(pocket_depth_g - 0.06, 0.5 * pocket_depth_g)
            tz_glob = np.minimum(_cell_thickness_to_nodal(t_surf_cell, two_layer_cells, layer_height_mm), tz_max_g)
            d_surf_bot = d_outer_f - sign * tz_glob
        else:
            d_surf_bot = d_pocket_bot

        for f_idx in range(len(filaments)):
            pieces: list[m3d.Manifold] = []
            sm_solid = paint_cells & (t_cell < 0) & (b_cell == f_idx)
            if np.any(sm_solid):
                pieces.append(_build_exact_grid_manifold(u_grid, v_grid, d_outside, d_pocket_bot, sm_solid, paint_mask.mode))

            sm_top = two_layer_cells & (t_cell == f_idx)
            if np.any(sm_top):
                pieces.append(_build_exact_grid_manifold(u_grid, v_grid, d_outside, d_surf_bot, sm_top, paint_mask.mode))

            bm = two_layer_cells & (b_cell == f_idx)
            if np.any(bm):
                pieces.append(_build_exact_grid_manifold(u_grid, v_grid, d_surf_bot, d_pocket_bot, bm, paint_mask.mode))

            pieces = [p for p in pieces if not p.is_empty() and float(p.volume()) > 1e-6]
            if not pieces:
                continue
            comb = m3d.Manifold.batch_boolean(pieces, m3d.OpType.Add) if len(pieces) > 1 else pieces[0]
            if not protected_union_mf.is_empty() and not comb.is_empty():
                comb = comb - protected_union_mf
            clipped = comb ^ orig_mf
            if not clipped.is_empty() and float(clipped.volume()) > 1e-6:
                material_manifolds[f_idx] = clipped
                meshes[f"Decor_F{f_idx}"] = (manifold_to_trimesh(clipped), f_idx)
                used_fils.add(f_idx)

    meshes = {"StructuralCore_F0": (manifold_to_trimesh(core_mf), 0), **meshes}

    # 5. Verify post-carving residual structural wall + strict P0 complementary audit
    res_wall_stats, res_wall_failures = verify_residual_wall_thickness(
        core_mf,
        mesh_for_ray,
        u_grid,
        v_grid,
        d_outer_g,
        wall_perp_g,
        ncos_g,
        paint_cells,
        min_wall,
        paint_mask.mode,
    )
    collision_audit = verify_nondestructive_complementary(
        orig_mf,
        core_mf,
        material_manifolds,
        protected_boxes=protected_mask.protected_boxes_min_max,
        residual_wall_failures=res_wall_failures,
    )

    core_tm = meshes["StructuralCore_F0"][0]
    mat_tms = {f_idx: mm for mname, (mm, f_idx) in meshes.items() if mname != "StructuralCore_F0"}
    post_clamp_sim_nodal, post_clamp_optics = reconstruct_post_clamp_optics(
        core_tm,
        mat_tms,
        filaments,
        target_nodal,
        u_grid,
        v_grid,
        d_outer_g,
        ncos_g,
        valid_nodes,
        paint_cells,
        prot_nodes,
        direct_fb_cells,
        unpaintable_thin_cells,
        paint_mask.mode,
        optical_model=eff_model,
        roi_mask_cells=roi_cell if roi_defined else None,
        roi_defined=roi_defined,
        pre_clamp_sim_cell=sim_cell,
    )

    rot_3x4 = rot_to_bed[:3, :4].tolist()
    slot_mfs_bed: dict[int, m3d.Manifold] = {}
    if not core_mf.is_empty():
        slot_mfs_bed[0] = core_mf.transform(rot_3x4)
    for f_idx, mmf in material_manifolds.items():
        if not mmf.is_empty():
            mf_b = mmf.transform(rot_3x4)
            slot_mfs_bed[int(f_idx)] = (slot_mfs_bed[int(f_idx)] + mf_b) if int(f_idx) in slot_mfs_bed else mf_b
    layer_cost_estimate = analyze_layer_cross_sections(slot_mfs_bed, layer_height_mm=layer_height_mm)

    g_pc = post_clamp_optics["global_valid_surface"]
    metrics: dict[str, float] = {
        "mean_delta_e_2000": float(g_pc["mean_delta_e_2000"]),
        "p95_delta_e_2000": float(g_pc["p95_delta_e_2000"]),
        "ssim": float(g_pc["ssim"]),
    }
    if isinstance(post_clamp_optics.get("roi_post_clamp"), dict):
        metrics["roi_mean_delta_e_2000"] = float(post_clamp_optics["roi_post_clamp"]["mean_delta_e_2000"])

    thin_fb_reported = int(direct_fb_cells.sum()) + int(unpaintable_thin_cells.sum())
    thickness_audit = {
        "valid_surface_cells": int(paint_cells.sum()),
        "ambiguous_rejected_rays": int(ambiguous_rays),
        "zero_carve_thin_wall_nodes": int(too_thin_nodes.sum()),
        "thin_wall_fallback_cells": thin_fb_reported,
        "thin_wall_excluded_cells": int(unpaintable_thin_cells.sum()),
        "fallback_mode": protected_mask.protect_low_thickness_fallback,
        "min_structural_wall_mm": min_wall,
        "wall_thickness_median_mm": round(float(np.median(wall_perp_g[valid_nodes])), 3) if np.any(valid_nodes) else 0.0,
        "residual_core_wall": res_wall_stats,
    }

    return NonDestructiveResult(
        original_manifold=orig_mf,
        core_manifold=core_mf,
        material_manifolds=material_manifolds,
        meshes=meshes,
        simulated_srgb=post_clamp_sim_nodal,
        target_srgb=target_nodal,
        metrics={k: round(float(v), 4) for k, v in metrics.items()},
        collision_audit=collision_audit,
        thickness_audit=thickness_audit,
        used_filament_indices=sorted(used_fils),
        solve_time_s=round(time.perf_counter() - t0, 3),
        pre_repair_audit=pre_repair_audit,
        gate_passed=bool(collision_audit["gate_passed"]),
        gate_failures=list(collision_audit["gate_failures"]),
        post_clamp_optics=post_clamp_optics,
        layer_cost_estimate=layer_cost_estimate,
        roi_summary=roi_summary,
        smart_hybrid_stats=smart_hybrid_stats,
    )


def _export_and_verify_tile(
    parts_mf: list[tuple[str, m3d.Manifold, MaterialSpec]],
    out_path: Path,
    rot_mat: np.ndarray,
    brim_mm: float,
    prime_tower_mm: tuple[float, float],
    printer_profile: PrinterProfile | None = None,
) -> dict[str, object]:
    """Rotate tile parts onto printable Z-up bed using exact verified evaluate_plate_fit layout,
    export .3mf, verify strict per-slot roundtrip against CAD, and verify post-export bed/tower clearance.
    """
    prof = get_printer_profile(printer_profile)
    oriented_mfs: list[tuple[str, m3d.Manifold, MaterialSpec, np.ndarray]] = []
    rot_3x4 = rot_mat[:3, :4].tolist()
    all_verts_list: list[np.ndarray] = []
    for pname, mf, spec in parts_mf:
        mf_rot = mf.transform(rot_3x4)
        tm_rot = manifold_to_trimesh(mf_rot)
        if len(tm_rot.vertices) > 0:
            all_verts_list.append(tm_rot.vertices)
        oriented_mfs.append((pname, mf_rot, spec, tm_rot.vertices))

    if not all_verts_list:
        raise GeometryGateError(f"Module {out_path.name} has zero vertices.")
    all_verts = np.vstack(all_verts_list)
    vmin = all_verts.min(axis=0)
    vmax = all_verts.max(axis=0)
    z_height = float(vmax[2] - vmin[2])
    shift_z0 = trimesh.transformations.translation_matrix([-float(vmin[0]), -float(vmin[1]), -float(vmin[2])])
    pts_xy = (all_verts - vmin)[:, :2]

    fit = evaluate_plate_fit(
        pts_xy,
        z_height_mm=z_height,
        brim_mm=brim_mm,
        prime_tower_mm=prime_tower_mm,
        printer_profile=prof,
    )
    if z_height > prof.max_z_mm:
        raise GeometryGateError(f"Module {out_path.name} height {z_height:.2f} mm exceeds {prof.name} Z limit ({prof.max_z_mm:.1f} mm).")
    if not fit.fits or fit.prime_tower_slot_mm is None or fit.prime_tower_origin_xy_mm is None:
        raise GeometryGateError(f"Module {out_path.name} does not fit {prof.name} usable bed/prime tower: {fit.reason}")

    ang = np.radians(fit.best_angle_deg)
    rz = trimesh.transformations.rotation_matrix(ang, [0.0, 0.0, 1.0])
    tx_place, ty_place = fit.placement_translation_xy_mm
    t_place = trimesh.transformations.translation_matrix([float(tx_place), float(ty_place), 0.0])
    cad_to_bed_4x4 = t_place @ rz @ shift_z0 @ rot_mat
    bed_to_cad_4x4 = np.linalg.inv(cad_to_bed_4x4)
    cad_to_bed_3x4 = cad_to_bed_4x4[:3, :4].tolist()

    export_parts: list[tuple[str, trimesh.Trimesh, MaterialSpec]] = []
    expected_bed_mfs: list[m3d.Manifold] = []
    expected_slot_mfs: dict[int, m3d.Manifold] = {}
    expected_part_mfs: dict[str, tuple[m3d.Manifold, int]] = {}
    for pname, mf, spec in parts_mf:
        mf_bed = mf.transform(cad_to_bed_3x4)
        tm_bed = manifold_to_trimesh(mf_bed)
        if len(tm_bed.vertices) == 0 or mf_bed.is_empty():
            continue
        export_parts.append((pname, tm_bed, spec))
        expected_bed_mfs.append(mf_bed)
        s_idx = int(spec.extruder)
        expected_slot_mfs[s_idx] = (expected_slot_mfs[s_idx] + mf_bed) if s_idx in expected_slot_mfs else mf_bed
        expected_part_mfs[str(pname)] = (mf_bed, s_idx)

    if not export_parts:
        raise GeometryGateError(f"Module {out_path.name} produced no valid printable geometries.")

    ex_bounds = np.vstack([m.bounds for _, m, _ in export_parts])
    cur_cxy = 0.5 * (ex_bounds.min(axis=0)[:2] + ex_bounds.max(axis=0)[:2])
    export_multimaterial_3mf(export_parts, out_path, bed_center_xy=(float(cur_cxy[0]), float(cur_cxy[1])))

    union_expected_bed = _union_core_and_parts(expected_bed_mfs)
    rt, _, _, _, reloaded_pts = _reload_3mf_manifolds_and_verify(
        out_path,
        union_expected_bed,
        expected_slot_manifolds=expected_slot_mfs,
        compare_in_bed_frame=True,
        expected_part_manifolds=expected_part_mfs,
    )
    if not rt["roundtrip_passed"]:
        out_path.unlink(missing_ok=True)
        raise GeometryGateError(f"3MF roundtrip gate failed on {out_path.name}: {rt['failures']}")

    layout_ok, layout_failures = verify_bed_layout_and_tower_clearance(
        reloaded_pts[:, :2],
        float(reloaded_pts[:, 2].min()),
        float(reloaded_pts[:, 2].max()),
        fit.prime_tower_slot_mm,
        brim_mm=brim_mm,
        clearance_mm=4.0,
        printer_profile=prof,
    )
    if not layout_ok:
        out_path.unlink(missing_ok=True)
        raise GeometryGateError(f"Post-export bed layout/tower check failed on {out_path.name}: {layout_failures}")

    return {
        "threemf_path": str(out_path),
        "filename": out_path.name,
        "fits_kobra3": True,
        "best_angle_deg": fit.best_angle_deg,
        "rotated_span_xy_mm": [round(float(fit.rotated_span_xy_mm[0]), 2), round(float(fit.rotated_span_xy_mm[1]), 2)],
        "placed_bounds_xy_mm": [
            round(float(reloaded_pts[:, 0].min()), 4),
            round(float(reloaded_pts[:, 1].min()), 4),
            round(float(reloaded_pts[:, 0].max()), 4),
            round(float(reloaded_pts[:, 1].max()), 4),
        ],
        "z_height_mm": round(z_height, 2),
        "prime_tower_slot_mm": list(fit.prime_tower_slot_mm),
        "wipe_tower_xy": [round(float(fit.prime_tower_origin_xy_mm[0]), 4), round(float(fit.prime_tower_origin_xy_mm[1]), 4)],
        "used_physical_slots": list(rt["used_physical_slots"]),
        "cad_to_bed_4x4": np.round(cad_to_bed_4x4, 10).tolist(),
        "bed_to_cad_4x4": np.round(bed_to_cad_4x4, 10).tolist(),
        "roundtrip": rt,
    }


def _merge_intervals(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    if not intervals:
        return []
    ordered = sorted(intervals, key=lambda it: (it[0], it[1]))
    merged: list[tuple[float, float]] = [ordered[0]]
    for a, b in ordered[1:]:
        pa, pb = merged[-1]
        if a <= pb + 1e-6:
            merged[-1] = (pa, max(pb, b))
        else:
            merged.append((a, b))
    return merged


def _find_safe_cut_positions(
    ax_min: float,
    ax_max: float,
    max_tile_span: float,
    raw_forbidden_intervals: list[tuple[float, float]],
    *,
    min_clearance: float = 1.5,
    min_tile_span: float = 15.0,
) -> list[float]:
    """Find cut planes [ax_min-0.5, ..., ax_max+0.5] avoiding ALL forbidden intervals with exact span guarantees."""
    lo = float(ax_min) - 0.5
    hi = float(ax_max) + 0.5
    total_span = hi - lo
    if total_span <= max_tile_span:
        return [lo, hi]

    padded_forb = [(float(a) - min_clearance, float(b) + min_clearance) for a, b in raw_forbidden_intervals if float(b) > float(a)]
    forb = _merge_intervals(padded_forb)

    # Compute allowed open intervals inside [lo + min_tile_span, hi - min_tile_span]
    c_lo = lo + min_tile_span
    c_hi = hi - min_tile_span
    allowed_gaps: list[tuple[float, float]] = []
    cur = c_lo
    for fa, fb in forb:
        if fb <= c_lo or fa >= c_hi:
            continue
        if fa > cur + 1e-4:
            allowed_gaps.append((cur, min(fa, c_hi)))
        cur = max(cur, fb)
    if cur < c_hi - 1e-4:
        allowed_gaps.append((cur, c_hi))

    min_tiles = max(2, int(np.ceil(total_span / max_tile_span)))
    n_samples = max(9, min_tiles * 6 + 3)
    cand_pts: list[float] = []
    for ga, gb in allowed_gaps:
        if gb > ga + 1e-4:
            eps_in = min(0.05, 0.1 * (gb - ga))
            cand_pts.extend(np.linspace(ga + eps_in, gb - eps_in, n_samples).tolist())
    cand_pts = sorted({round(v, 5) for v in cand_pts})

    for n_tiles in range(min_tiles, min_tiles + 5):
        targets = np.linspace(lo, hi, n_tiles + 1)[1:-1]
        best_cuts: list[float] | None = None
        best_cost = float("inf")

        def _search(prev: float, idx_cut: int, chosen: list[float], cur_cost: float) -> None:
            nonlocal best_cuts, best_cost
            if cur_cost >= best_cost:
                return
            rem_tiles = n_tiles - idx_cut
            if prev + rem_tiles * max_tile_span < hi - 1e-6:
                return
            if idx_cut == n_tiles - 1:
                if min_tile_span - 1e-6 <= (hi - prev) <= max_tile_span + 1e-6:
                    best_cost = cur_cost
                    best_cuts = list(chosen)
                return
            ideal = float(targets[idx_cut])
            lo_bound = prev + min_tile_span
            hi_bound = min(prev + max_tile_span, hi - (rem_tiles - 1) * min_tile_span)
            feasible = [c for c in cand_pts if lo_bound - 1e-6 <= c <= hi_bound + 1e-6]
            feasible.sort(key=lambda c: abs(c - ideal))
            for c in feasible[:6]:
                _search(c, idx_cut + 1, chosen + [c], max(cur_cost, abs(c - ideal)))

        _search(lo, 0, [], 0.0)
        if best_cuts is not None:
            cuts = [lo, *best_cuts, hi]
            # Strict final re-validation of EVERY cut against ALL forbidden intervals & span constraints
            for m in range(1, len(cuts)):
                seg = cuts[m] - cuts[m - 1]
                if seg > max_tile_span + 1e-4 or seg < min_tile_span - 1e-4:
                    raise GeometryGateError(f"Internal cut span validation failed ({seg:.2f} mm).")
            for c in best_cuts:
                for fa, fb in forb:
                    if fa <= c <= fb:
                        raise GeometryGateError(f"Cut plane {c:.2f} violates forbidden interval [{fa:.2f}, {fb:.2f}].")
            return cuts

    raise GeometryGateError(
        f"No safe split cut avoids all protected boxes/clips across span [{lo:.1f}, {hi:.1f}] within {max_tile_span:.1f} mm tiles."
    )


def export_nondestructive_integral_3mf(
    result: NonDestructiveResult,
    filaments: list[Filament],
    out_dir: str | Path,
    *,
    physical_slots: list[int] | None = None,
    filename: str = "studio_integral_design.3mf",
    run_id: str | None = None,
) -> dict[str, object]:
    """Export the full non-destructive decorated assembly at exact original CAD scale (mm)
    with ZERO printer-volume restriction, ZERO rescaling, and atomic publish + 3MF roundtrip gate.

    Explicitly marks machine_fit_certified=False (unsplit design model, not validated for a bed).
    """
    if not result.gate_passed:
        raise GeometryGateError(f"Cannot export integral 3MF: non-destructive geometry gate failed: {result.gate_failures}")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_slots = physical_slots if physical_slots is not None else [i + 1 for i in range(len(filaments))]
    if len(raw_slots) != len(filaments):
        raise ValueError("physical_slots length must match filaments length")
    slots = validate_ace_physical_slots(list(raw_slots))

    export_parts: list[tuple[str, trimesh.Trimesh, MaterialSpec]] = []
    expected_slot_mfs: dict[int, m3d.Manifold] = {}
    expected_part_mfs: dict[str, tuple[m3d.Manifold, int]] = {}
    ace_slot_mapping: dict[str, int] = {filaments[0].name: int(slots[0])}

    if not result.core_manifold.is_empty():
        tm_core = manifold_to_trimesh(result.core_manifold)
        export_parts.append(("StructuralCore_F0", tm_core, MaterialSpec(filaments[0].name, filaments[0].rgb, int(slots[0]))))
        expected_slot_mfs[int(slots[0])] = result.core_manifold
        expected_part_mfs["StructuralCore_F0"] = (result.core_manifold, int(slots[0]))

    raw_export_items: list[tuple[str, m3d.Manifold, int]] = (
        list(result.material_export_parts)
        if result.material_export_parts
        else [(f"Decor_F{f_idx}", mf, f_idx) for f_idx, mf in sorted(result.material_manifolds.items())]
    )
    for pname, mf, f_idx in raw_export_items:
        if mf.is_empty():
            continue
        fil = filaments[f_idx]
        pslot = int(slots[f_idx])
        tm_m = manifold_to_trimesh(mf)
        export_parts.append((str(pname), tm_m, MaterialSpec(fil.name, fil.rgb, pslot)))
        expected_part_mfs[str(pname)] = (mf, pslot)
        ace_slot_mapping[fil.name] = pslot

    if not export_parts:
        raise GeometryGateError("Cannot export empty integral assembly with zero solids.")

    ex_bounds = np.vstack([m.bounds for _, m, _ in export_parts])
    cur_cxy = 0.5 * (ex_bounds.min(axis=0)[:2] + ex_bounds.max(axis=0)[:2])
    orig_b = result.original_manifold.bounding_box()
    orig_bmin = np.array(orig_b[:3], dtype=np.float64)
    orig_bmax = np.array(orig_b[3:], dtype=np.float64)
    orig_extents = orig_bmax - orig_bmin

    run_id = str(run_id).strip() if run_id else uuid.uuid4().hex[:10]
    stage_dir = out_dir / f".staging_{run_id}"
    stage_dir.mkdir(parents=True, exist_ok=True)
    publish_dir = out_dir / f"run_{run_id}"

    try:
        out_file = stage_dir / filename
        # Keep bed_center_xy equal to current XY centroid so 3MF transform is exact identity (0, 0, 0)
        export_multimaterial_3mf(export_parts, out_file, bed_center_xy=(float(cur_cxy[0]), float(cur_cxy[1])))

        rt, rt_cad, reloaded_pts = _reload_3mf_dual_audit(
            out_file,
            result.original_manifold,
            expected_part_mfs,
            compare_in_bed_frame=True,
        )
        if verify_3mf_roundtrip_against_cad is not _DEFAULT_VERIFY_3MF_ROUNDTRIP_AGAINST_CAD:
            rt_cad = verify_3mf_roundtrip_against_cad(
                out_file,
                result.original_manifold,
                compare_in_bed_frame=True,
                provenance_part_manifolds=expected_part_mfs,
            )
        if not rt["roundtrip_passed"] or not rt_cad["roundtrip_passed"]:
            all_rt_failures: list[str] = []
            if not rt["roundtrip_passed"]:
                all_rt_failures.extend(f"[per-part] {f}" for f in rt.get("failures", []))
            if not rt_cad["roundtrip_passed"]:
                all_rt_failures.extend(f"[full-cad] {f}" for f in rt_cad.get("failures", []))
            raise GeometryGateError(f"Integral 3MF roundtrip gate failed on {out_file.name}: {all_rt_failures}")

        rel_min = reloaded_pts.min(axis=0)
        rel_max = reloaded_pts.max(axis=0)
        bbox_err = float(max(np.max(np.abs(rel_min - orig_bmin)), np.max(np.abs(rel_max - orig_bmax))))
        if bbox_err > 1e-3:
            raise GeometryGateError(
                f"Integral 3MF altered original CAD scale/bounds by {bbox_err:.6f} mm (> 0.001 mm)."
            )

        manifest_data = {
            "run_id": run_id,
            "export_kind": "integral_unsplit_design",
            "machine_fit_certified": False,
            "machine_fit_notice": "Modello integrale a scala originale CAD (da lavorare / NON certificato compatibile con volume stampante).",
            "engine": "NonDestructiveBoolean (manifold3d)",
            "original_extents_mm": [round(float(v), 4) for v in orig_extents],
            "original_bounds_min_mm": [round(float(v), 4) for v in orig_bmin],
            "original_bounds_max_mm": [round(float(v), 4) for v in orig_bmax],
            "reloaded_bbox_error_mm": round(bbox_err, 8),
            "ace_slot_mapping": ace_slot_mapping,
            "modules": [
                {
                    "module_id": 1,
                    "filename": out_file.name,
                    "export_kind": "integral_unsplit_design",
                    "machine_fit_certified": False,
                    "used_physical_slots": list(rt["used_physical_slots"]),
                    "extents_mm": [round(float(v), 3) for v in (rel_max - rel_min)],
                    "roundtrip": rt,
                    "roundtrip_vs_cad": rt_cad,
                }
            ],
        }
        (stage_dir / "studio_integral_manifest.json").write_text(json.dumps(manifest_data, indent=2), encoding="utf-8")
        shutil.move(str(stage_dir), str(publish_dir))
    except Exception:
        shutil.rmtree(stage_dir, ignore_errors=True)
        raise

    pub_file = publish_dir / filename
    manifest_pub = publish_dir / "studio_integral_manifest.json"
    return {
        "run_id": run_id,
        "run_dir": str(publish_dir),
        "manifest_path": str(manifest_pub),
        "export_kind": "integral_unsplit_design",
        "machine_fit_certified": False,
        "machine_fit_notice": manifest_data["machine_fit_notice"],
        "engine": "NonDestructiveBoolean (manifold3d)",
        "module_count": 1,
        "all_modules_fit_kobra3": False,
        "original_extents_mm": manifest_data["original_extents_mm"],
        "reloaded_bbox_error_mm": manifest_data["reloaded_bbox_error_mm"],
        "ace_slot_mapping": ace_slot_mapping,
        "exported_paths": [str(pub_file)],
        "modules": [{**manifest_data["modules"][0], "threemf_path": str(pub_file)}],
    }


def split_nondestructive_assembly_to_bed(
    result: NonDestructiveResult,
    filaments: list[Filament],
    out_dir: Path,
    *,
    paint_axis: str = "+Z",
    protected_boxes: list[tuple[tuple[float, float, float], tuple[float, float, float]]] | None = None,
    protected_clip_manifolds: list[m3d.Manifold] | None = None,
    auto_split: bool = True,
    physical_slots: list[int] | None = None,
    brim_mm: float = 5.0,
    prime_tower_mm: tuple[float, float] = (35.0, 35.0),
    printer_profile: PrinterProfile | dict[str, object] | str | None = None,
    run_id: str | None = None,
) -> dict[str, object]:
    """Verify 3D printer-bed fit using full assembly union, stage atomically, split safely avoiding all
    protected boxes/clips, reassemble in CAD frame, and publish ONLY when all P0 gates pass.
    """
    if not result.gate_passed:
        raise GeometryGateError(f"Cannot export 3MF: non-destructive geometry gate failed: {result.gate_failures}")

    prof = get_printer_profile(printer_profile)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_slots = physical_slots if physical_slots is not None else [i + 1 for i in range(len(filaments))]
    if len(raw_slots) != len(filaments):
        raise ValueError("physical_slots length must match filaments length")
    slots = validate_ace_physical_slots(list(raw_slots))

    # Best-fit rotation bringing outward paint surface upward to +Z bed
    rot_mat = _rotation_matrix_to_z_up(paint_axis)

    base_parts_mf: list[tuple[str, m3d.Manifold, MaterialSpec]] = []
    if not result.core_manifold.is_empty():
        base_parts_mf.append(
            ("StructuralCore_F0", result.core_manifold, MaterialSpec(filaments[0].name, filaments[0].rgb, int(slots[0])))
        )
    ace_slot_mapping: dict[str, int] = {filaments[0].name: int(slots[0])}
    raw_split_items: list[tuple[str, m3d.Manifold, int]] = (
        list(result.material_export_parts)
        if result.material_export_parts
        else [(f"Decor_F{f_idx}", mf, f_idx) for f_idx, mf in sorted(result.material_manifolds.items())]
    )
    for pname, mf, f_idx in raw_split_items:
        if mf.is_empty():
            continue
        fil = filaments[f_idx]
        pslot = int(slots[f_idx])
        base_parts_mf.append((str(pname), mf, MaterialSpec(fil.name, fil.rgb, pslot)))
        ace_slot_mapping[fil.name] = pslot

    if not base_parts_mf:
        raise GeometryGateError("Cannot split empty assembly with zero solids.")

    # Full assembly union bounds in rotated bed frame (never core-only!)
    is_identity_rot = bool(np.allclose(rot_mat, np.eye(4), atol=1e-12))
    rot_3x4 = rot_mat[:3, :4].tolist()
    inv_rot_3x4 = np.linalg.inv(rot_mat)[:3, :4].tolist()
    rot_mfs = [(pname, mf if is_identity_rot else mf.transform(rot_3x4), spec) for pname, mf, spec in base_parts_mf]
    rot_union_mf = _union_core_and_parts([rmf for _, rmf, _ in rot_mfs])
    rot_union_mesh = manifold_to_trimesh(rot_union_mf)
    bmin, bmax = rot_union_mesh.bounds
    z_span = float(bmax[2] - bmin[2])
    fit_whole = evaluate_plate_fit(
        rot_union_mesh.vertices[:, :2],
        z_height_mm=z_span,
        brim_mm=brim_mm,
        prime_tower_mm=prime_tower_mm,
        printer_profile=prof,
    )

    if not (fit_whole.fits and z_span <= prof.max_z_mm) and not auto_split:
        raise GeometryGateError(
            f"Model exceeds {prof.name} bed limits (span={np.round(bmax - bmin, 1).tolist()}, reason={fit_whole.reason}) and auto_split is disabled."
        )

    run_id = str(run_id).strip() if run_id else uuid.uuid4().hex[:10]
    stage_dir = out_dir / f".staging_{run_id}"
    stage_dir.mkdir(parents=True, exist_ok=True)
    publish_dir = out_dir / f"run_{run_id}"

    try:
        modules_rep: list[dict[str, object]] = []
        staged_paths: list[Path] = []
        if fit_whole.fits and z_span <= prof.max_z_mm:
            out_file = stage_dir / "studio_nondestructive_export.3mf"
            mrep = _export_and_verify_tile(base_parts_mf, out_file, rot_mat, brim_mm, prime_tower_mm, printer_profile=prof)
            mrep["module_id"] = 1
            modules_rep.append(mrep)
            staged_paths.append(out_file)
        else:
            tower_pad = max(float(prime_tower_mm[0]), float(prime_tower_mm[1])) + 10.0
            max_tile_x = max(60.0, prof.usable_span_x_mm - 2.0 * brim_mm - tower_pad)
            max_tile_y = max(60.0, prof.usable_span_y_mm - 2.0 * brim_mm - tower_pad)
            max_tile_z = max(40.0, prof.max_z_mm - 5.0)
            forb_x: list[tuple[float, float]] = []
            forb_y: list[tuple[float, float]] = []
            forb_z: list[tuple[float, float]] = []
            if protected_boxes:
                for pbmin, pbmax in protected_boxes:
                    corners = np.array(
                        [[x, y, z] for x in (pbmin[0], pbmax[0]) for y in (pbmin[1], pbmax[1]) for z in (pbmin[2], pbmax[2])],
                        dtype=np.float64,
                    )
                    rc = trimesh.transformations.transform_points(corners, rot_mat)
                    rmin_b, rmax_b = rc.min(axis=0), rc.max(axis=0)
                    forb_x.append((float(rmin_b[0]), float(rmax_b[0])))
                    forb_y.append((float(rmin_b[1]), float(rmax_b[1])))
                    forb_z.append((float(rmin_b[2]), float(rmax_b[2])))
            if protected_clip_manifolds:
                for cmf in protected_clip_manifolds:
                    cmf_r = cmf.transform(rot_3x4)
                    cb = cmf_r.bounding_box()
                    forb_x.append((float(cb[0]), float(cb[3])))
                    forb_y.append((float(cb[1]), float(cb[4])))
                    forb_z.append((float(cb[2]), float(cb[5])))

            xs_cuts = _find_safe_cut_positions(float(bmin[0]), float(bmax[0]), max_tile_x, forb_x, min_clearance=1.5)
            ys_cuts = _find_safe_cut_positions(float(bmin[1]), float(bmax[1]), max_tile_y, forb_y, min_clearance=1.5)
            zs_cuts = _find_safe_cut_positions(float(bmin[2]), float(bmax[2]), max_tile_z, forb_z, min_clearance=1.5)

            ordered_rot_mfs = [item for item in rot_mfs if item[0] == "StructuralCore_F0"] + [
                item for item in rot_mfs if item[0] != "StructuralCore_F0"
            ]

            def _clip_rot_parts_for_tile(
                ix: int, iy: int, iz: int, mode: str
            ) -> list[tuple[str, m3d.Manifold, MaterialSpec]]:
                """Clip rotated assembly parts to tile (ix, iy, iz) via plane trim, 3D box boolean, or canonical disjoint CSG."""
                x0, x1 = float(xs_cuts[ix]), float(xs_cuts[ix + 1])
                y0, y1 = float(ys_cuts[iy]), float(ys_cuts[iy + 1])
                z0, z1 = float(zs_cuts[iz]), float(zs_cuts[iz + 1])
                tile_box: m3d.Manifold | None = None
                if mode in {"tile_box_boolean", "tile_box_canonical_disjoint"}:
                    bx0 = x0 if ix > 0 else float(bmin[0]) - 2.0
                    bx1 = x1 if ix < len(xs_cuts) - 2 else float(bmax[0]) + 2.0
                    by0 = y0 if iy > 0 else float(bmin[1]) - 2.0
                    by1 = y1 if iy < len(ys_cuts) - 2 else float(bmax[1]) + 2.0
                    bz0 = z0 if iz > 0 else float(bmin[2]) - 2.0
                    bz1 = z1 if iz < len(zs_cuts) - 2 else float(bmax[2]) + 2.0
                    tile_box = m3d.Manifold.cube([bx1 - bx0, by1 - by0, bz1 - bz0]).translate([bx0, by0, bz0])

                out_parts: list[tuple[str, m3d.Manifold, MaterialSpec]] = []
                accum = m3d.Manifold()
                for pname, rmf, spec in ordered_rot_mfs:
                    if mode == "trim_by_plane":
                        clipped = rmf
                        if ix > 0 and not clipped.is_empty():
                            clipped = clipped.trim_by_plane([1.0, 0.0, 0.0], x0)
                        if ix < len(xs_cuts) - 2 and not clipped.is_empty():
                            clipped = clipped.trim_by_plane([-1.0, 0.0, 0.0], -x1)
                        if iy > 0 and not clipped.is_empty():
                            clipped = clipped.trim_by_plane([0.0, 1.0, 0.0], y0)
                        if iy < len(ys_cuts) - 2 and not clipped.is_empty():
                            clipped = clipped.trim_by_plane([0.0, -1.0, 0.0], -y1)
                        if iz > 0 and not clipped.is_empty():
                            clipped = clipped.trim_by_plane([0.0, 0.0, 1.0], z0)
                        if iz < len(zs_cuts) - 2 and not clipped.is_empty():
                            clipped = clipped.trim_by_plane([0.0, 0.0, -1.0], -z1)
                    else:
                        assert tile_box is not None
                        clipped = rmf ^ tile_box
                        if mode == "tile_box_canonical_disjoint" and pname != "StructuralCore_F0" and not accum.is_empty():
                            clipped = clipped - accum
                    if clipped.status() == m3d.Error.NoError and not clipped.is_empty() and float(clipped.volume()) > 1e-4:
                        if mode == "tile_box_canonical_disjoint":
                            accum = clipped if accum.is_empty() else (accum + clipped)
                        out_mf = clipped if is_identity_rot else clipped.transform(inv_rot_3x4)
                        out_parts.append((pname, out_mf, spec))
                return out_parts

            mod_idx = 0
            for iz in range(len(zs_cuts) - 1):
                for iy in range(len(ys_cuts) - 1):
                    for ix in range(len(xs_cuts) - 1):
                        base_tile_parts = _clip_rot_parts_for_tile(ix, iy, iz, "trim_by_plane")
                        if not base_tile_parts:
                            continue
                        mod_idx += 1
                        out_file = stage_dir / f"studio_nondestructive_mod_{mod_idx}.3mf"
                        mrep: dict[str, object] | None = None
                        last_gate_exc: GeometryGateError | None = None
                        for clip_mode in ("trim_by_plane", "tile_box_boolean", "tile_box_canonical_disjoint"):
                            cand_parts = (
                                base_tile_parts
                                if clip_mode == "trim_by_plane"
                                else _clip_rot_parts_for_tile(ix, iy, iz, clip_mode)
                            )
                            if not cand_parts:
                                continue
                            try:
                                mrep = _export_and_verify_tile(
                                    cand_parts, out_file, rot_mat, brim_mm, prime_tower_mm, printer_profile=prof
                                )
                                mrep["module_id"] = mod_idx
                                mrep["tile_clip_strategy"] = clip_mode
                                break
                            except GeometryGateError as gate_exc:
                                last_gate_exc = gate_exc
                                out_file.unlink(missing_ok=True)
                        if mrep is None:
                            assert last_gate_exc is not None
                            raise last_gate_exc
                        modules_rep.append(mrep)
                        staged_paths.append(out_file)

        # CAD-frame full reassembly verification from ACTUAL exported 3MFs + saved inverse transforms
        module_cad_unions: list[m3d.Manifold] = []
        module_cad_cores: list[m3d.Manifold] = []
        for spath, mrep in zip(staged_paths, modules_rep):
            bed_to_cad_3x4 = np.asarray(mrep["bed_to_cad_4x4"], dtype=np.float64)[:3, :4].tolist()
            val_m_dict = _reload_reconstruct_cad_module(spath, bed_to_cad_3x4)
            module_cad_unions.append(val_m_dict["union_cad"])
            module_cad_cores.append(val_m_dict["core_cad"])

        reasm_failures: list[str] = []
        max_mod_ov = 0.0
        for i in range(len(module_cad_unions)):
            for j in range(i + 1, len(module_cad_unions)):
                inter = module_cad_unions[i] ^ module_cad_unions[j]
                if inter.status() != m3d.Error.NoError:
                    reasm_failures.append(f"CAD-frame split module overlap {i}^{j} returned invalid status {inter.status()}.")
                elif not inter.is_empty():
                    san_iv, ok_iv = _check_signed_volume_constituent(
                        float(inter.volume()), f"cad_split_module_overlap_{i}_{j}", failures=reasm_failures
                    )
                    if ok_iv and san_iv is not None:
                        max_mod_ov = max(max_mod_ov, san_iv)
        reassembled_full = (
            m3d.Manifold.batch_boolean(module_cad_unions, m3d.OpType.Add)
            if len(module_cad_unions) > 1
            else module_cad_unions[0]
        )
        _, _, sym_diff_cad, cad_sd_ok = _combine_sym_diff_constituents(
            float((result.original_manifold - reassembled_full).volume()),
            float((reassembled_full - result.original_manifold).volume()),
            "cad_reassembly_diff_a",
            "cad_reassembly_diff_b",
            label_sum="cad_reassembly_sym_diff",
            failures=reasm_failures,
        )
        if max_mod_ov > MAX_OVERLAP_ABS_MM3:
            reasm_failures.append(f"CAD-frame split module pairwise overlap {max_mod_ov:.6f} mm3 > {MAX_OVERLAP_ABS_MM3} mm3.")
        if cad_sd_ok and sym_diff_cad is not None and sym_diff_cad > MAX_SYMMETRIC_DIFF_ABS_MM3:
            reasm_failures.append(f"CAD-frame reassembled union deviates by {sym_diff_cad:.6f} mm3 > {MAX_SYMMETRIC_DIFF_ABS_MM3} mm3.")

        # Verify each protected box and protected clip is retained >= 99.9% intact inside ONE single module's StructuralCore
        min_box_single_ret = 100.0
        if protected_boxes:
            for b_idx, (pbmin, pbmax) in enumerate(protected_boxes):
                box_mf = _protected_union_from_boxes([(pbmin, pbmax)])
                orig_in_box = result.original_manifold ^ box_mf
                ov_orig = float(orig_in_box.volume()) if not orig_in_box.is_empty() else 0.0
                if ov_orig <= 1e-6:
                    continue
                best_single = max(
                    (float((mc ^ orig_in_box).volume()) / ov_orig * 100.0 for mc in module_cad_cores),
                    default=0.0,
                )
                min_box_single_ret = min(min_box_single_ret, best_single)
                if best_single < MIN_PROTECTED_RETENTION_PCT:
                    reasm_failures.append(
                        f"Protected box {b_idx} fragmented/lost across split: best single-module core retention={best_single:.3f}% < {MIN_PROTECTED_RETENTION_PCT}%."
                    )

        min_clip_single_ret = 100.0
        if protected_clip_manifolds:
            for c_idx, cmf in enumerate(protected_clip_manifolds):
                ov_orig = float((result.original_manifold ^ cmf).volume())
                if ov_orig <= 1e-6:
                    continue
                best_single = max(
                    (float((mc ^ cmf).volume()) / ov_orig * 100.0 for mc in module_cad_cores),
                    default=0.0,
                )
                min_clip_single_ret = min(min_clip_single_ret, best_single)
                if best_single < MIN_PROTECTED_RETENTION_PCT:
                    reasm_failures.append(
                        f"Protected clip {c_idx} fragmented/lost across split: best single-module core retention={best_single:.3f}% < {MIN_PROTECTED_RETENTION_PCT}%."
                    )

        if reasm_failures:
            raise GeometryGateError("CAD-frame split reassembly gate failed: " + "; ".join(reasm_failures))

        reassembly_audit = {
            "reassembly_passed": True,
            "symmetric_diff_mm3": sym_diff_cad,
            "max_pairwise_overlap_mm3": max_mod_ov,
            "min_protected_box_single_module_retention_pct": round(min_box_single_ret, 6),
            "min_protected_clip_single_module_retention_pct": round(min_clip_single_ret, 6),
            "failures": [],
            "signed_volume_artifact_tol_mm3": SIGNED_VOLUME_ARTIFACT_TOL_MM3,
        }
        manifest_data = {
            "run_id": run_id,
            "engine": "NonDestructiveBoolean (manifold3d)",
            "mechanical_joints_modeled": False,
            "mechanical_joints_note": "Split modules represent planar boolean partitions with inverse CAD transforms only; snap/alignment joints are not modeled.",
            "ace_slot_mapping": ace_slot_mapping,
            "reassembly_audit": reassembly_audit,
            "modules": modules_rep,
        }
        (stage_dir / "studio_nondestructive_manifest.json").write_text(json.dumps(manifest_data, indent=2), encoding="utf-8")

        # Atomic publish ONLY after every gate & manifest write succeeds!
        shutil.move(str(stage_dir), str(publish_dir))
    except Exception:
        shutil.rmtree(stage_dir, ignore_errors=True)
        raise

    published_paths = []
    for mrep in modules_rep:
        pub_file = publish_dir / str(mrep["filename"])
        mrep["threemf_path"] = str(pub_file)
        published_paths.append(str(pub_file))
    manifest_pub = publish_dir / "studio_nondestructive_manifest.json"

    return {
        "run_id": run_id,
        "run_dir": str(publish_dir),
        "manifest_path": str(manifest_pub),
        "export_kind": "split_for_printer",
        "machine_fit_certified": False,
        "printer_profile": prof.to_dict(),
        "engine": "NonDestructiveBoolean (manifold3d)",
        "mechanical_joints_modeled": False,
        "module_count": len(modules_rep),
        "all_modules_fit_kobra3": bool(modules_rep) and all(m["fits_kobra3"] for m in modules_rep),
        "ace_slot_mapping": ace_slot_mapping,
        "reassembly_audit": reassembly_audit,
        "exported_paths": published_paths,
        "modules": modules_rep,
    }


def _reload_reconstruct_cad_module(threemf_path: Path, bed_to_cad_3x4: list[list[float]]) -> dict[str, m3d.Manifold]:
    """Reload transformed bed-frame parts via streaming 3MF parser and transform back to CAD coordinates."""
    parsed = stream_parse_3mf_model(threemf_path)
    obj_map: dict[str, dict[str, object]] = parsed["objects"]  # type: ignore[assignment]
    build_items: list[dict[str, str | None]] = parsed["build_items"]  # type: ignore[assignment]
    union_cad_parts: list[m3d.Manifold] = []
    core_cad_parts: list[m3d.Manifold] = []
    for item in build_items:
        oid = str(item["objectid"])
        m_item = _parse_3mf_affine_4x4(item.get("transform"))
        robj = obj_map[oid]
        leaves: list[tuple[str, dict[str, object], np.ndarray]] = []
        if robj["has_components"]:
            for comp in robj["components"]:  # type: ignore[attr-defined]
                co = obj_map[str(comp["objectid"])]
                leaves.append((str(co.get("name", "")), co, _parse_3mf_affine_4x4(comp.get("transform")) @ m_item))
        else:
            leaves.append((str(robj.get("name", "")), robj, m_item))
        for pname, obj_rec, m_tot in leaves:
            vs = np.asarray(obj_rec["vertices"], dtype=np.float64)
            fs = np.asarray(obj_rec["faces"], dtype=np.int64)
            vs_tx = vs @ m_tot[:3, :3] + m_tot[3, :3]
            mf_cad = trimesh_to_manifold(trimesh.Trimesh(vertices=vs_tx, faces=fs, process=False), allow_repair=False).transform(bed_to_cad_3x4)
            mf_cad_s = mf_cad.simplify(1e-7)
            if not mf_cad_s.is_empty():
                mf_cad = mf_cad_s
            union_cad_parts.append(mf_cad)
            if pname.startswith("StructuralCore"):
                core_cad_parts.append(mf_cad)
    union_cad = m3d.Manifold.batch_boolean(union_cad_parts, m3d.OpType.Add) if len(union_cad_parts) > 1 else union_cad_parts[0]
    core_cad = (m3d.Manifold.batch_boolean(core_cad_parts, m3d.OpType.Add) if len(core_cad_parts) > 1 else core_cad_parts[0]) if core_cad_parts else m3d.Manifold()
    return {"union_cad": union_cad, "core_cad": core_cad}


def split_nondestructive_module_to_bed(
    result: NonDestructiveResult,
    filaments: list[Filament],
    y_bounds_mm: tuple[float, float],
    z_bounds_mm: tuple[float, float],
    out_3mf_path: Path,
    *,
    prune_unused_slots: bool = True,
) -> dict[str, object]:
    """Boolean-clip a full Non-Destructive assembly into one Kobra-3-printable module .3mf."""
    core_mesh_all = manifold_to_trimesh(result.core_manifold)
    bmin, bmax = core_mesh_all.bounds
    y0, y1 = y_bounds_mm
    z0, z1 = z_bounds_mm
    ext = (float(bmax[0] - bmin[0]) + 40.0, float(y1 - y0), float(z1 - z0))
    cen = (0.5 * float(bmin[0] + bmax[0]), 0.5 * (y0 + y1), 0.5 * (z0 + z1))
    clip_box = m3d.Manifold.cube(list(ext), center=True).translate(list(cen))

    mod_core_mf = result.core_manifold ^ clip_box
    mod_core_mesh = manifold_to_trimesh(mod_core_mf)

    v = mod_core_mesh.vertices
    x_top_est = float(np.percentile(v[:, 0], 92))
    front_v = v[v[:, 0] >= x_top_est - 2.0]
    if len(front_v) < 6:
        front_v = v
    A = np.column_stack([front_v[:, 1], front_v[:, 2], np.ones(len(front_v))])
    coef, _, _, _ = np.linalg.lstsq(A, front_v[:, 0], rcond=None)
    tilt_rad = float(np.arctan(np.hypot(coef[0], coef[1])))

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

    span_y = float(vmax[1] - vmin[1])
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


def _build_tiled_grid_manifold(
    u_grid: np.ndarray,
    v_grid: np.ndarray,
    d_top: np.ndarray,
    d_bot: np.ndarray,
    cell_mask: np.ndarray,
    ray_mode: str,
    tile_size_cells: int = 64,
    *,
    cancel_cb=None,
) -> m3d.Manifold:
    """Build exact grid manifold in bounded tile chunks with cooperative cancellation checks."""
    ny_c, nx_c = cell_mask.shape
    if not np.any(cell_mask):
        return m3d.Manifold()
    tile = max(8, int(tile_size_cells))
    if nx_c <= tile and ny_c <= tile:
        return _build_exact_grid_manifold(u_grid, v_grid, d_top, d_bot, cell_mask, ray_mode)
    chunks: list[m3d.Manifold] = []
    for j0 in range(0, ny_c, tile):
        j1 = min(ny_c, j0 + tile)
        for i0 in range(0, nx_c, tile):
            if cancel_cb is not None and cancel_cb():
                raise RuntimeError("Operazione annullata dall'utente durante l'elaborazione a tile.")
            i1 = min(nx_c, i0 + tile)
            sub_mask = cell_mask[j0:j1, i0:i1]
            if not np.any(sub_mask):
                continue
            mf_chunk = _build_exact_grid_manifold(
                u_grid[j0:j1 + 1, i0:i1 + 1],
                v_grid[j0:j1 + 1, i0:i1 + 1],
                d_top[j0:j1 + 1, i0:i1 + 1],
                d_bot[j0:j1 + 1, i0:i1 + 1],
                sub_mask,
                ray_mode,
            )
            if not mf_chunk.is_empty() and float(mf_chunk.volume()) > 1e-8:
                chunks.append(mf_chunk)
    if not chunks:
        return m3d.Manifold()
    return m3d.Manifold.batch_boolean(chunks, m3d.OpType.Add) if len(chunks) > 1 else chunks[0]


def _build_exact_grid_manifold_world_fallback(
    u_grid: np.ndarray,
    v_grid: np.ndarray,
    d_top: np.ndarray,
    d_bot: np.ndarray,
    cell_mask: np.ndarray,
    local_to_world_4x4: np.ndarray,
    *,
    cancel_cb=None,
) -> m3d.Manifold:
    """Direct world-space float64 stride-2 hex builder (fallback if pinch recursion exceeds limit)."""
    if not np.any(cell_mask):
        return m3d.Manifold()
    r_mat = np.asarray(local_to_world_4x4[:3, :3], dtype=np.float64)
    t_vec = np.asarray(local_to_world_4x4[:3, 3], dtype=np.float64)
    MeshCls = m3d.Mesh64 if hasattr(m3d, "Mesh64") else m3d.Mesh
    vdtype = np.float64 if MeshCls is m3d.Mesh64 else np.float32
    idtype = np.uint64 if MeshCls is m3d.Mesh64 else np.uint32
    tri_tmpl = np.array(
        [
            [0, 1, 2], [0, 2, 3],
            [4, 6, 5], [4, 7, 6],
            [0, 4, 5], [0, 5, 1],
            [3, 2, 6], [3, 6, 7],
            [0, 3, 7], [0, 7, 4],
            [1, 5, 6], [1, 6, 2],
        ],
        dtype=np.int64,
    )
    sub_mfs: list[m3d.Manifold] = []
    for r0 in (0, 1):
        for c0 in (0, 1):
            if cancel_cb is not None and cancel_cb():
                raise RuntimeError("Operazione annullata dall'utente durante la costruzione solido world.")
            sub = np.zeros_like(cell_mask, dtype=bool)
            sub[r0::2, c0::2] = cell_mask[r0::2, c0::2]
            js, is_ = np.where(sub)
            if len(js) == 0:
                continue
            us = np.stack([u_grid[js, is_], u_grid[js, is_ + 1], u_grid[js + 1, is_ + 1], u_grid[js + 1, is_]] * 2, axis=1)
            vs = np.stack([v_grid[js, is_], v_grid[js, is_ + 1], v_grid[js + 1, is_ + 1], v_grid[js + 1, is_]] * 2, axis=1)
            ds = np.stack(
                [
                    d_top[js, is_], d_top[js, is_ + 1], d_top[js + 1, is_ + 1], d_top[js + 1, is_],
                    d_bot[js, is_], d_bot[js, is_ + 1], d_bot[js + 1, is_ + 1], d_bot[js + 1, is_],
                ],
                axis=1,
            )
            vloc = np.stack([us, vs, ds], axis=2)
            vhex = np.einsum("nij,kj->nik", vloc, r_mat) + t_vec[None, None, :]
            a, b, c = vhex[:, tri_tmpl[:, 0]], vhex[:, tri_tmpl[:, 1]], vhex[:, tri_tmpl[:, 2]]
            vol6 = np.sum(np.einsum("ijk,ijk->ij", a, np.cross(b, c)), axis=1)
            keep = np.abs(vol6) > 1e-12
            if not np.any(keep):
                continue
            vhex = vhex[keep]
            vol6 = vol6[keep]
            fc = np.broadcast_to(tri_tmpl[None, :, :], (len(vol6), 12, 3)).copy()
            neg = vol6 < 0.0
            if np.any(neg):
                fc[neg] = fc[neg][:, :, [0, 2, 1]]
            base = (np.arange(len(vol6), dtype=np.int64) * 8)[:, None, None]
            mo = MeshCls(
                vert_properties=np.ascontiguousarray(vhex.reshape(-1, 3), dtype=vdtype),
                tri_verts=np.ascontiguousarray((base + fc).reshape(-1, 3), dtype=idtype),
            )
            mf = m3d.Manifold(mo)
            if not mf.is_empty():
                sub_mfs.append(mf)
    if not sub_mfs:
        return m3d.Manifold()
    return m3d.Manifold.batch_boolean(sub_mfs, m3d.OpType.Add) if len(sub_mfs) > 1 else sub_mfs[0]


def _build_boundary_only_grid_manifold_world(
    u_grid: np.ndarray,
    v_grid: np.ndarray,
    d_top: np.ndarray,
    d_bot: np.ndarray,
    cell_mask: np.ndarray,
    local_to_world_4x4: np.ndarray,
    *,
    alt_diagonal: bool = False,
    cancel_cb=None,
    _depth: int = 0,
) -> m3d.Manifold:
    """Build boundary-only watertight closed Manifold64 directly in CAD world float64 space.

    Eliminates internal shared faces between adjacent grid cells and avoids Manifold.transform(),
    recursively separating 2x2 checkerboard pinch cells up to depth 4 before safe stride-2 fallback.
    """
    if not np.any(cell_mask):
        return m3d.Manifold()
    if cancel_cb is not None and cancel_cb():
        raise RuntimeError("Operazione annullata dall'utente durante l'elaborazione boundary-only.")

    r_mat = np.asarray(local_to_world_4x4[:3, :3], dtype=np.float64)
    t_vec = np.asarray(local_to_world_4x4[:3, 3], dtype=np.float64)
    ny_n, nx_n = u_grid.shape
    MeshCls = m3d.Mesh64 if hasattr(m3d, "Mesh64") else m3d.Mesh
    vdtype = np.float64 if MeshCls is m3d.Mesh64 else np.float32
    idtype = np.uint64 if MeshCls is m3d.Mesh64 else np.uint32

    def _one_layer(m_sub: np.ndarray) -> m3d.Manifold:
        if not np.any(m_sub):
            return m3d.Manifold()
        n_nodes = ny_n * nx_n
        top_w = np.stack([u_grid, v_grid, d_top], axis=-1).reshape(-1, 3) @ r_mat.T + t_vec
        bot_w = np.stack([u_grid, v_grid, d_bot], axis=-1).reshape(-1, 3) @ r_mat.T + t_vec
        verts = np.vstack([top_w, bot_w])
        tris: list[np.ndarray] = []

        jj, ii = np.nonzero(m_sub)
        a = jj * nx_n + ii
        b = a + 1
        c = (jj + 1) * nx_n + ii + 1
        d = (jj + 1) * nx_n + ii
        ba, bb, bc, bd = n_nodes + a, n_nodes + b, n_nodes + c, n_nodes + d
        if alt_diagonal:
            tris.append(np.column_stack([a, b, d]))
            tris.append(np.column_stack([b, c, d]))
            tris.append(np.column_stack([ba, bd, bb]))
            tris.append(np.column_stack([bb, bd, bc]))
        else:
            tris.append(np.column_stack([a, b, c]))
            tris.append(np.column_stack([a, c, d]))
            tris.append(np.column_stack([ba, bc, bb]))
            tris.append(np.column_stack([ba, bd, bc]))

        m_s = np.zeros_like(m_sub)
        m_s[0, :] = m_sub[0, :]
        m_s[1:, :] = m_sub[1:, :] & (~m_sub[:-1, :])
        js, is_ = np.nonzero(m_s)
        if len(js):
            sa = js * nx_n + is_
            sb = sa + 1
            tris.append(np.column_stack([sa, n_nodes + sa, n_nodes + sb]))
            tris.append(np.column_stack([sa, n_nodes + sb, sb]))

        m_n = np.zeros_like(m_sub)
        m_n[-1, :] = m_sub[-1, :]
        m_n[:-1, :] = m_sub[:-1, :] & (~m_sub[1:, :])
        jn, in_ = np.nonzero(m_n)
        if len(jn):
            nd = (jn + 1) * nx_n + in_
            nc = nd + 1
            tris.append(np.column_stack([nd, nc, n_nodes + nc]))
            tris.append(np.column_stack([nd, n_nodes + nc, n_nodes + nd]))

        m_w = np.zeros_like(m_sub)
        m_w[:, 0] = m_sub[:, 0]
        m_w[:, 1:] = m_sub[:, 1:] & (~m_sub[:, :-1])
        jw, iw = np.nonzero(m_w)
        if len(jw):
            wa = jw * nx_n + iw
            wd = (jw + 1) * nx_n + iw
            tris.append(np.column_stack([wa, wd, n_nodes + wd]))
            tris.append(np.column_stack([wa, n_nodes + wd, n_nodes + wa]))

        m_e = np.zeros_like(m_sub)
        m_e[:, -1] = m_sub[:, -1]
        m_e[:, :-1] = m_sub[:, :-1] & (~m_sub[:, 1:])
        je, ie = np.nonzero(m_e)
        if len(je):
            eb = je * nx_n + ie + 1
            ec = (je + 1) * nx_n + ie + 1
            tris.append(np.column_stack([eb, n_nodes + eb, n_nodes + ec]))
            tris.append(np.column_stack([eb, n_nodes + ec, ec]))

        all_t = np.vstack(tris)
        used_v, inv = np.unique(all_t.ravel(), return_inverse=True)
        v_c = np.ascontiguousarray(verts[used_v], dtype=vdtype)
        f_c = np.ascontiguousarray(inv.reshape(-1, 3), dtype=idtype)
        a0, b0, c0 = v_c[f_c[:, 0]], v_c[f_c[:, 1]], v_c[f_c[:, 2]]
        vol6 = float(np.sum(np.einsum("ij,ij->i", a0, np.cross(b0, c0))))
        if abs(vol6) <= 1e-12:
            return m3d.Manifold()
        if vol6 < 0.0:
            f_c = np.ascontiguousarray(f_c[:, [0, 2, 1]], dtype=idtype)
        mo = MeshCls(vert_properties=v_c, tri_verts=f_c)
        return m3d.Manifold(mo)

    # Check thickness sign uniformity; only non-inverted connected regions can use boundary-only surface cleanly
    dh_nodes = d_top - d_bot
    p1 = cell_mask[:-1, :-1] & (~cell_mask[:-1, 1:]) & (~cell_mask[1:, :-1]) & cell_mask[1:, 1:]
    p2 = (~cell_mask[:-1, :-1]) & cell_mask[:-1, 1:] & cell_mask[1:, :-1] & (~cell_mask[1:, 1:])
    has_pinch = bool(np.any(p1 | p2))

    # Verify all active cell corners share strict positive thickness (no zero-height pinch edges inside active region)
    cell_dh_min = np.minimum(
        np.minimum(dh_nodes[:-1, :-1], dh_nodes[:-1, 1:]),
        np.minimum(dh_nodes[1:, :-1], dh_nodes[1:, 1:]),
    )
    if np.any(cell_mask & (cell_dh_min <= 1e-6)):
        return _build_exact_grid_manifold_world_fallback(
            u_grid, v_grid, d_top, d_bot, cell_mask, local_to_world_4x4, cancel_cb=cancel_cb
        )

    if not has_pinch:
        mf = _one_layer(cell_mask)
        if mf.status() == m3d.Error.NoError and not mf.is_empty():
            return mf
        return _build_exact_grid_manifold_world_fallback(
            u_grid, v_grid, d_top, d_bot, cell_mask, local_to_world_4x4, cancel_cb=cancel_cb
        )

    if _depth >= 4:
        return _build_exact_grid_manifold_world_fallback(
            u_grid, v_grid, d_top, d_bot, cell_mask, local_to_world_4x4, cancel_cb=cancel_cb
        )

    pinch_cells = np.zeros_like(cell_mask, dtype=bool)
    pj1, pi1 = np.nonzero(p1)
    if len(pj1):
        pinch_cells[pj1 + 1, pi1 + 1] = True
    pj2, pi2 = np.nonzero(p2)
    if len(pj2):
        pinch_cells[pj2 + 1, pi2] = True
    m_main = cell_mask & (~pinch_cells)
    m_rest = cell_mask & pinch_cells
    mf1 = (
        _build_boundary_only_grid_manifold_world(
            u_grid, v_grid, d_top, d_bot, m_main, local_to_world_4x4, alt_diagonal=alt_diagonal, cancel_cb=cancel_cb, _depth=_depth + 1
        )
        if np.any(m_main)
        else m3d.Manifold()
    )
    mf2 = (
        _build_boundary_only_grid_manifold_world(
            u_grid, v_grid, d_top, d_bot, m_rest, local_to_world_4x4, alt_diagonal=alt_diagonal, cancel_cb=cancel_cb, _depth=_depth + 1
        )
        if np.any(m_rest)
        else m3d.Manifold()
    )
    if mf1.is_empty():
        return mf2
    if mf2.is_empty():
        return mf1
    return mf1 + mf2


def _verify_unselected_faces_intact(
    orig_mesh: trimesh.Trimesh,
    orig_mf: m3d.Manifold,
    core_mf: m3d.Manifold,
    all_selected_face_ids: set[int],
    *,
    core_tm: trimesh.Trimesh | None = None,
) -> tuple[bool, dict[str, object]]:
    """Verify non-selected exterior faces of original CAD mesh remain intact on StructuralCore_F0."""
    from scipy.spatial import cKDTree

    n_faces = int(len(orig_mesh.faces))
    unselected = [fid for fid in range(n_faces) if fid not in all_selected_face_ids]
    if not unselected:
        return True, {
            "unselected_face_count": 0,
            "interior_unselected_faces": 0,
            "max_deviation_mm": 0.0,
            "carved_violations": 0,
            "unselected_faces_intact": True,
        }

    core_tm = core_tm if (core_tm is not None and len(core_tm.faces) > 0) else manifold_to_trimesh(core_mf)
    if len(core_tm.vertices) == 0 or len(core_tm.faces) == 0:
        return False, {
            "unselected_face_count": len(unselected),
            "interior_unselected_faces": len(unselected),
            "max_deviation_mm": float("inf"),
            "carved_violations": len(unselected),
            "unselected_faces_intact": False,
        }

    n_faces = int(len(orig_mesh.faces))
    sel_arr = np.asarray(sorted(all_selected_face_ids), dtype=np.int64) if all_selected_face_ids else np.zeros(0, dtype=np.int64)
    is_sel_vert = np.zeros(len(orig_mesh.vertices), dtype=bool)
    if len(sel_arr) > 0:
        is_sel_vert[np.asarray(orig_mesh.faces[sel_arr], dtype=np.int64).ravel()] = True
    is_unsel_face = np.ones(n_faces, dtype=bool)
    if len(sel_arr) > 0:
        is_unsel_face[sel_arr] = False
    touches_sel = np.any(is_sel_vert[orig_mesh.faces], axis=1)
    interior_unsel = np.flatnonzero(is_unsel_face & (~touches_sel))
    if len(interior_unsel) == 0:
        return True, {
            "unselected_face_count": len(unselected),
            "interior_unselected_faces": 0,
            "max_deviation_mm": 0.0,
            "carved_violations": 0,
            "unselected_faces_intact": True,
        }

    # On dense meshes (> 25k unselected faces), verify exact sample covering full bbox deterministically
    if len(interior_unsel) > 25000:
        step = max(1, len(interior_unsel) // 12000)
        sample_ids = interior_unsel[::step]
    else:
        sample_ids = interior_unsel
    centers = np.asarray(orig_mesh.triangles_center[sample_ids], dtype=np.float64)
    # Exact triangle-centroid upper bound: distance to core_tm <= distance to any core triangle centroid.
    # Only query trimesh BVH proximity for points whose nearest triangle centroid is > 0.02 mm.
    tree = cKDTree(np.asarray(core_tm.triangles_center, dtype=np.float64))
    centroid_dists, _ = tree.query(centers, workers=-1)
    dists = centroid_dists.copy()
    far_mask = centroid_dists > 0.02
    if np.any(far_mask):
        _, far_dists, _ = trimesh.proximity.closest_point(core_tm, centers[far_mask])
        dists[far_mask] = far_dists
    max_dev = float(np.max(dists)) if len(dists) > 0 else 0.0
    violations = int(np.sum(dists > 0.02))
    return violations == 0, {
        "unselected_face_count": len(unselected),
        "interior_unselected_faces": int(len(interior_unsel)),
        "checked_unselected_faces": int(len(sample_ids)),
        "max_deviation_mm": round(max_dev, 8),
        "carved_violations": violations,
        "unselected_faces_intact": violations == 0,
        "audit_scope": "bounded_face_sample_not_per_clip_certification",
    }


def _balanced_union_manifolds(mfs_list: list[m3d.Manifold], *, chunk_size: int = 8) -> m3d.Manifold:
    """Tree-reduce Manifold unions in bounded batches to keep peak C++ intermediate memory bounded."""
    cur = [m for m in mfs_list if m is not None and not m.is_empty() and float(m.volume()) > 1e-9]
    if not cur:
        return m3d.Manifold()
    while len(cur) > 1:
        nxt: list[m3d.Manifold] = []
        for s0 in range(0, len(cur), chunk_size):
            blk = cur[s0 : s0 + chunk_size]
            nxt.append(m3d.Manifold.batch_boolean(blk, m3d.OpType.Add) if len(blk) > 1 else blk[0])
        cur = nxt
        gc.collect()
    return cur[0]


def _split_pocket_canonically_world(
    pocket_in: m3d.Manifold,
    u_sub: np.ndarray,
    v_sub: np.ndarray,
    d_out_sub: np.ndarray,
    d_pbot_sub: np.ndarray,
    d_surf_bot_sub: np.ndarray,
    carve_sub: np.ndarray,
    b_sub: np.ndarray,
    t_sub: np.ndarray,
    l2w_4x4: np.ndarray,
    *,
    build_cutter_fn,
    alt_cutter_fn=None,
    fallback_cutter_fns: list[object] | None = None,
    overshoot: float = 0.80,
    collapse_single_tier: bool = True,
    force_two_tier_labels: bool = False,
    intra_tile_align_audit_out: list[dict[str, object]] | None = None,
) -> tuple[dict[int, dict[str, m3d.Manifold]], m3d.Manifold]:
    """Partition pocket_in into disjoint (filament, tier) solids via exact Manifold.split().

    Returns (pieces_by_fil_tier: {f_idx: {"top": mf, "bot": mf} | {"": mf}}, uncarved_core_return_mf).
    Cells where b_sub == 0 and t_sub >= 0 sit directly over StructuralCore_F0 (single top overlay,
    no Decor_F0_bot needed). Sequential rem.split(cutter_f) with exact per-split volume/overlap/drift
    validation eliminates coplanar boolean slivers.
    """
    pieces_by_fil: dict[int, dict[str, m3d.Manifold]] = {}
    core_return = m3d.Manifold()
    if pocket_in.is_empty() or float(pocket_in.volume()) <= 1e-6 or not np.any(carve_sub):
        return pieces_by_fil, pocket_in if (not pocket_in.is_empty() and float(pocket_in.volume()) > 1e-6) else core_return

    fb_fns: list[object] = list(fallback_cutter_fns or [])
    if alt_cutter_fn is not None and alt_cutter_fn not in fb_fns:
        fb_fns.insert(0, alt_cutter_fn)

    def _pair_max_drift(a: m3d.Manifold, b: m3d.Manifold, *, check_b: bool = True) -> float:
        da = _manifold_mesh64_reload_drift_mm3(a) if (not a.is_empty() and float(a.volume()) > 1e-6) else 0.0
        if not check_b:
            return da
        db = _manifold_mesh64_reload_drift_mm3(b) if (not b.is_empty() and float(b.volume()) > 1e-6) else 0.0
        return max(da, db)

    def _split_exact_clean(
        target_mf: m3d.Manifold,
        d_hi: np.ndarray,
        d_lo: np.ndarray,
        mask_s: np.ndarray,
        *,
        check_b_drift: bool = False,
    ) -> tuple[m3d.Manifold, m3d.Manifold]:
        t_vol = float(target_mf.volume())

        def _eval_split(a: m3d.Manifold, b: m3d.Manifold) -> tuple[bool, float, float, float, float]:
            ok_st = (a.status() == m3d.Error.NoError and b.status() == m3d.Error.NoError)
            if not ok_st:
                return False, float("inf"), float("inf"), float("inf"), 1e9
            va = float(a.volume()) if not a.is_empty() else 0.0
            vb = float(b.volume()) if not b.is_empty() else 0.0
            vol_err = abs((va + vb) - t_vol)
            drift = _pair_max_drift(a, b, check_b=(check_b_drift or vol_err > 1e-5))
            ov = 0.0
            if vol_err > 1e-5 and not a.is_empty() and not b.is_empty():
                inter_ab = a ^ b
                if inter_ab.status() == m3d.Error.NoError:
                    ov = float(inter_ab.volume()) if not inter_ab.is_empty() else 0.0
                else:
                    ov = 1e6
            is_clean = (vol_err <= 1e-4) and (drift <= 1e-4) and (abs(ov) <= 1e-5)
            score = max(0.0, vol_err - 1e-4) * 1000.0 + max(0.0, abs(ov) - 1e-5) * 1000.0 + drift
            return is_clean, score, vol_err, ov, drift

        cutter_0 = build_cutter_fn(u_sub, v_sub, d_hi, d_lo, mask_s)
        if cutter_0.is_empty() or float(cutter_0.volume()) <= 1e-6:
            del cutter_0
            return m3d.Manifold(), target_mf
        best_a, best_b = target_mf.split(cutter_0)
        del cutter_0
        clean, best_score, best_ve, best_ov, _ = _eval_split(best_a, best_b)
        if clean:
            return best_a, best_b

        for fb_fn in fb_fns:
            cutter_fb = fb_fn(u_sub, v_sub, d_hi, d_lo, mask_s)  # type: ignore[operator]
            if not cutter_fb.is_empty() and float(cutter_fb.volume()) > 1e-6:
                cand_a, cand_b = target_mf.split(cutter_fb)
                c_clean, c_score, c_ve, c_ov, _ = _eval_split(cand_a, cand_b)
                if c_score < best_score:
                    best_a, best_b, best_score, best_ve, best_ov = cand_a, cand_b, c_score, c_ve, c_ov
                    if c_clean:
                        del cutter_fb
                        return best_a, best_b
            del cutter_fb

        # Micro-offset (2 um) breaks exact coplanar staircase degeneracies without altering geometry
        cutter_mo = build_cutter_fn(u_sub, v_sub, d_hi + 2e-3, d_lo - 2e-3, mask_s)
        if not cutter_mo.is_empty() and float(cutter_mo.volume()) > 1e-6:
            cand_a, cand_b = target_mf.split(cutter_mo)
            c_clean, c_score, c_ve, c_ov, _ = _eval_split(cand_a, cand_b)
            if c_score < best_score:
                best_a, best_b, best_score, best_ve, best_ov = cand_a, cand_b, c_score, c_ve, c_ov
        del cutter_mo

        if (best_ve > 1e-4 or abs(best_ov) > 1e-5) and best_a.status() == m3d.Error.NoError:
            b_comp = target_mf - best_a
            _, comp_score, _, _, _ = _eval_split(best_a, b_comp)
            if comp_score < best_score:
                best_b = b_comp
        return best_a, best_b

    d_outside = d_out_sub + overshoot
    d_deep = d_pbot_sub - overshoot

    # Real 2-layer stacked cells (non-core base + translucent top overlay)
    two_layer_nc = carve_sub & (b_sub != 0) & (t_sub >= 0)

    if np.any(~carve_sub):
        _, nearest_idx = distance_transform_edt(~carve_sub, return_indices=True)
        b_ext = b_sub[tuple(nearest_idx)]
        t_ext = t_sub[tuple(nearest_idx)]
        ext_mask = binary_dilation(carve_sub, iterations=1)
    else:
        b_ext = b_sub
        t_ext = t_sub
        ext_mask = carve_sub

    two_e = ext_mask & (b_ext != 0) & (t_ext >= 0)
    top_assign_all = np.where(b_ext == 0, np.where(t_ext >= 0, t_ext, 0), np.where(t_ext >= 0, t_ext, b_ext))
    bot_assign_all = np.where((b_ext != 0) & (t_ext >= 0), b_ext, -1)

    has_any_two_layer = bool(np.any(two_layer_nc))
    if has_any_two_layer:
        two_nodes = np.zeros_like(d_outside, dtype=bool)
        two_nodes[:-1, :-1] |= two_e
        two_nodes[:-1, 1:] |= two_e
        two_nodes[1:, :-1] |= two_e
        two_nodes[1:, 1:] |= two_e
        d_mid_raw = np.minimum(d_outside - 0.08, np.maximum(d_deep + 0.08, d_surf_bot_sub))
        d_mid = np.where(two_nodes, d_mid_raw, d_pbot_sub - 0.5 * overshoot)
        top_pocket, bot_pocket = _split_exact_clean(pocket_in, d_outside + 0.10, d_mid, ext_mask, check_b_drift=True)
    else:
        top_pocket, bot_pocket = pocket_in, m3d.Manifold()

    def _split_tier(
        tier_mf: m3d.Manifold,
        assign_map: np.ndarray,
        valid_carve: np.ndarray,
        *,
        tier_label: str,
        target_dict: dict[int, dict[str, m3d.Manifold]] | None = None,
    ) -> None:
        out_map = pieces_by_fil if target_dict is None else target_dict
        if tier_mf.is_empty() or float(tier_mf.volume()) <= 1e-6:
            return
        active_here = sorted(int(x) for x in set(assign_map[valid_carve].tolist()) if int(x) >= 0)
        if not active_here:
            # Unassigned micro-border stays mapped to the primary active top filament inside this pocket
            fallback_f = sorted(int(x) for x in set(b_sub[carve_sub].tolist()) if int(x) >= 0)
            if fallback_f:
                out_map.setdefault(fallback_f[0], {})[tier_label] = tier_mf
            return
        if len(active_here) == 1:
            out_map.setdefault(active_here[0], {})[tier_label] = tier_mf
            return
        rem = tier_mf
        for idx_act, f_idx in enumerate(active_here[:-1]):
            if rem.is_empty() or float(rem.volume()) <= 1e-6:
                break
            # Strictly disjoint on carved cells, padded only into ~valid_carve border
            m_f = np.where(valid_carve, assign_map == f_idx, (assign_map == f_idx) & ext_mask)
            if not np.any(m_f):
                continue
            is_last_split = idx_act == (len(active_here) - 2)
            piece_f, rem = _split_exact_clean(
                rem, d_outside + 0.10, d_deep - 0.10, m_f, check_b_drift=is_last_split
            )
            if not piece_f.is_empty() and float(piece_f.volume()) > 1e-6:
                out_map.setdefault(f_idx, {})[tier_label] = piece_f
        if not rem.is_empty() and float(rem.volume()) > 1e-6:
            out_map.setdefault(active_here[-1], {})[tier_label] = rem

    top_assign_strict = np.where(b_sub == 0, np.where(t_sub >= 0, t_sub, 0), np.where(t_sub >= 0, t_sub, b_sub))
    top_assign_padded = np.where(carve_sub, top_assign_strict, top_assign_all)
    if has_any_two_layer:
        _split_tier(top_pocket, top_assign_padded, carve_sub, tier_label="top")
        # Assign bottom pocket across real 2-layer cells; any unattributed edge uses nearest 2-layer base
        two_bases = sorted(int(x) for x in set(b_sub[two_layer_nc].tolist()) if int(x) > 0)
        fallback_b = two_bases[0] if two_bases else 0
        bot_assign_strict = np.where(two_layer_nc, b_sub, -1)
        bot_assign_padded = np.where(two_layer_nc, bot_assign_strict, np.where(bot_assign_all > 0, bot_assign_all, fallback_b))
        _split_tier(bot_pocket, bot_assign_padded, two_layer_nc, tier_label="bot")

        # Bounded intra-tile coplanar d_mid alignment: only runs when an intra-tile top^bot pair shows a sliver
        top_list = [tdict["top"] for tdict in pieces_by_fil.values() if "top" in tdict and not tdict["top"].is_empty()]
        bot_list = [tdict["bot"] for tdict in pieces_by_fil.values() if "bot" in tdict and not tdict["bot"].is_empty()]
        if top_list and bot_list:
            top_bbs = [_safe_bbox(m) for m in top_list]
            bot_bbs = [_safe_bbox(m) for m in bot_list]
            orig_max_abs = 0.0
            orig_any_invalid = False
            for idx_t, tmf in enumerate(top_list):
                tbb = top_bbs[idx_t]
                for idx_b, bmf in enumerate(bot_list):
                    if _aabbs_disjoint(tbb, bot_bbs[idx_b]):
                        continue
                    ov_tb = tmf ^ bmf
                    if ov_tb.status() != m3d.Error.NoError:
                        orig_any_invalid = True
                        orig_max_abs = max(orig_max_abs, 1e6)
                    elif not ov_tb.is_empty():
                        orig_max_abs = max(orig_max_abs, abs(float(ov_tb.volume())))
            if orig_any_invalid or orig_max_abs > 1e-5:
                top_union = _balanced_union_manifolds(top_list) if len(top_list) > 1 else top_list[0]
                if top_union.status() == m3d.Error.NoError and not top_union.is_empty():
                    bot_aligned = pocket_in - top_union
                    p_vol = float(pocket_in.volume())
                    t_vol = float(top_union.volume())
                    b_al_vol = float(bot_aligned.volume()) if not bot_aligned.is_empty() else 0.0
                    if (
                        not bot_aligned.is_empty()
                        and bot_aligned.status() == m3d.Error.NoError
                        and b_al_vol > 1e-6
                        and abs((t_vol + b_al_vol) - p_vol) <= 1e-4
                    ):
                        bot_tmp: dict[int, dict[str, m3d.Manifold]] = {}
                        _split_tier(
                            bot_aligned,
                            bot_assign_padded,
                            two_layer_nc,
                            tier_label="bot",
                            target_dict=bot_tmp,
                        )
                        new_bot_items = [
                            (fi, td["bot"])
                            for fi, td in bot_tmp.items()
                            if "bot" in td and not td["bot"].is_empty() and float(td["bot"].volume()) > 1e-6
                        ]
                        new_bot_vol_sum = sum(float(bmf.volume()) for _, bmf in new_bot_items)
                        new_max_abs = 0.0
                        new_all_valid = abs(new_bot_vol_sum - b_al_vol) <= 1e-4 and len(new_bot_items) > 0
                        if new_all_valid:
                            for _, bmf in new_bot_items:
                                if bmf.status() != m3d.Error.NoError:
                                    new_all_valid = False
                                    break
                                bbb = _safe_bbox(bmf)
                                for idx_t, tmf in enumerate(top_list):
                                    if _aabbs_disjoint(top_bbs[idx_t], bbb):
                                        continue
                                    ov_new = tmf ^ bmf
                                    if ov_new.status() != m3d.Error.NoError:
                                        new_all_valid = False
                                        new_max_abs = max(new_max_abs, 1e6)
                                        break
                                    if not ov_new.is_empty():
                                        new_max_abs = max(new_max_abs, abs(float(ov_new.volume())))
                                if not new_all_valid:
                                    break
                        applied_align = bool(new_all_valid and new_max_abs < orig_max_abs and new_max_abs <= 1e-5)
                        if applied_align:
                            for tdict in pieces_by_fil.values():
                                tdict.pop("bot", None)
                            for fi, bmf in new_bot_items:
                                pieces_by_fil.setdefault(fi, {})["bot"] = bmf
                        if intra_tile_align_audit_out is not None:
                            intra_tile_align_audit_out.append({
                                "orig_max_abs_overlap_mm3": round(orig_max_abs, 8),
                                "new_max_abs_overlap_mm3": round(new_max_abs, 8),
                                "applied": applied_align,
                                "pocket_vol_mm3": round(p_vol, 6),
                                "top_union_vol_mm3": round(t_vol, 6),
                                "bot_aligned_vol_mm3": round(b_al_vol, 6),
                            })
    else:
        _split_tier(top_pocket, top_assign_padded, carve_sub, tier_label="top" if force_two_tier_labels else "")

    # Collapse single-tier filaments cleanly from "_top"/"_bot" to "" ONLY when caller requests final collapse
    norm_pieces: dict[int, dict[str, m3d.Manifold]] = {}
    for fi, tdict in pieces_by_fil.items():
        non_empty = {k: v for k, v in tdict.items() if not v.is_empty() and float(v.volume()) > 1e-6}
        if not non_empty:
            continue
        if collapse_single_tier and len(non_empty) == 1:
            norm_pieces[fi] = {"": next(iter(non_empty.values()))}
        else:
            norm_pieces[fi] = non_empty
    return norm_pieces, core_return


def _check_region_ctx_residual_wall(
    core_mf: m3d.Manifold,
    core_tm: trimesh.Trimesh,
    core_rc: SharedMeshRaycaster,
    ctx: dict[str, object],
) -> tuple[dict[str, object], list[str]]:
    """Run verify_residual_wall_thickness for a saved region verification context."""
    rm_ctx = str(ctx.get("ray_mode_used", "+Z"))
    return verify_residual_wall_thickness(
        core_mf,
        None,
        ctx["u_grid"],
        ctx["v_grid"],
        ctx["d_outer_g"],
        ctx["wall_perp_g"],
        ctx["ncos_g"],
        ctx["paint_cells"],
        float(ctx["min_wall"]),  # type: ignore[arg-type]
        "+Z" if rm_ctx == "+Z" else "cylindrical_local_y",
        core_world_mesh=core_tm,
        core_world_raycaster=core_rc,
        local_to_world_4x4=ctx["local_to_world_4x4"],
        world_to_local_4x4=ctx["world_to_local_4x4"],
        cylinder_center_xz_mm=ctx.get("cylinder_center_xz_mm"),
        cylinder_radius_mm=ctx.get("cylinder_radius_mm"),
    )


def _compute_region_solids_world(
    orig_mesh: trimesh.Trimesh,
    orig_mf: m3d.Manifold,
    cur_core_mf: m3d.Manifold,
    mesh_for_ray_world: trimesh.Trimesh,
    region: DecorRegionSpec,
    filaments: list[Filament],
    protected_mask: ProtectedGeometryMask,
    *,
    optical_model: str = "kubelka_munk",
    matching_mode: str = "smart_hybrid",
    layer_height_mm: float = 0.12,
    max_top_layers: int = 8,
    selective_dither_de: float = 3.5,
    resolution_mm_per_px: float | None = None,
    max_grid_cells: int | None = None,
    ram_budget_mb: int = 2048,
    tile_size_cells: int = 64,
    overlap_policy: str = "reject",
    has_prior_regions: bool = False,
    prior_wall_verify_ctxs: list[dict[str, object]] | None = None,
    smart_hybrid_config=None,
    progress_cb=None,
    cancel_cb=None,
    world_raycaster: SharedMeshRaycaster | None = None,
    compute_backend: str = "gpu_auto",
    memory_guard=None,
    profiler=None,
    conservative_extra_margin_mm: float = 0.0,
    cutter_strategy: str = "boundary_only",
    checkpoint_path: Path | None = None,
    max_runtime_s: float | None = None,
    _immutable_cache: dict[str, object] | None = None,
    _t0_run: float | None = None,
    stage_timings_s: dict[str, float] | None = None,
) -> dict[str, object]:
    """Generate world-frame boolean pocket & material solids directly on untouched CAD manifold."""
    if cutter_strategy not in {"s2pocket_bo_cutters", "boundary_only", "stride2_world", "boundary_only_alt_diag"}:
        raise ValueError(f"Unsupported cutter_strategy={cutter_strategy!r}.")
    from engine.compute.resource_monitor import read_process_tree_memory_mb
    from engine.geometry.surface_selection import (
        compute_adaptive_grid_for_region,
        compute_region_parameterization,
        get_mesh_selection_index,
        sample_artwork_for_uv,
        validate_selection_for_mesh,
    )
    from engine.optics.multifilament import apply_clamp_aware_state_selection
    from engine.optics.post_clamp_optics import reconstruct_post_clamp_optics
    from engine.optics.roi import rasterize_roi_regions
    from engine.optics.smart_hybrid import SmartHybridConfig, optimize_smart_hybrid_states

    t_run_ref = float(_t0_run) if _t0_run is not None else time.perf_counter()

    def _add_timing(key: str, dt: float) -> None:
        if stage_timings_s is not None:
            stage_timings_s[key] = round(float(stage_timings_s.get(key, 0.0)) + float(dt), 4)

    def _check_runtime_budget(stage_lbl: str) -> None:
        if cancel_cb is not None and cancel_cb():
            raise RuntimeError(f"Operazione annullata cooperativamente ({stage_lbl}).")
        if max_runtime_s is not None and (time.perf_counter() - t_run_ref) > float(max_runtime_s):
            raise TimeoutError(
                f"Budget temporale esplicito ({float(max_runtime_s):.1f}s) superato allo stage '{stage_lbl}'."
            )

    def _write_checkpoint(stage_lbl: str, done_tiles_cp: int = 0, total_tiles_cp: int = 0, extra: dict[str, object] | None = None) -> None:
        if checkpoint_path is None:
            return
        try:
            cp_p = Path(checkpoint_path)
            cp_p.parent.mkdir(parents=True, exist_ok=True)
            payload_cp: dict[str, object] = {
                "region_name": str(region.name),
                "cutter_strategy": str(cutter_strategy),
                "stage": str(stage_lbl),
                "done_tiles": int(done_tiles_cp),
                "total_tiles": int(total_tiles_cp),
                "elapsed_s": round(time.perf_counter() - t_run_ref, 3),
                "process_memory": read_process_tree_memory_mb(),
            }
            if extra:
                payload_cp.update(extra)
            tmp_cp = cp_p.with_suffix(".tmp")
            tmp_cp.write_text(json.dumps(payload_cp, indent=2), encoding="utf-8")
            shutil.move(str(tmp_cp), str(cp_p))
        except Exception:
            pass

    if _immutable_cache is not None and "prepared" in _immutable_cache:
        prep = _immutable_cache["prepared"]  # type: ignore[assignment]
        valid_fids = prep["valid_fids"]
        param = prep["param"]
        grid_info = prep["grid_info"]
        nx = int(prep["nx"])
        ny = int(prep["ny"])
        eff_res = float(prep["eff_res"])
        w2l_3x4 = prep["w2l_3x4"]
        l2w_3x4 = prep["l2w_3x4"]
        w2l_rot = prep["w2l_rot"]
        rc_world = prep["rc_world"]
        rc_prior_world = prep["rc_prior_world"]
        prior_world_mesh = prep["prior_world_mesh"]
        selected_set = prep["selected_set"]
        zmax_l = float(prep["zmax_l"])
        u_grid = prep["u_grid"]
        v_grid = prep["v_grid"]
        d_outer_g = prep["d_outer_g"]
        wall_perp_g = prep["wall_perp_g"]
        ncos_g = prep["ncos_g"]
        valid_nodes = prep["valid_nodes"]
        sel_hit_nodes = prep["sel_hit_nodes"]
        amb_sel = int(prep["amb_sel"])
        ray_mode_used = str(prep["ray_mode_used"])
        prot_nodes = prep["prot_nodes"]
        protected_union_world = prep["protected_union_world"]
        pts_world_flat = prep["pts_world_flat"]
        req_opt_depth = float(prep["req_opt_depth"])
        min_wall = float(prep["min_wall"])
        extra_margin = float(prep["extra_margin"])
        margin_perp_g = prep["margin_perp_g"]
        too_thin_nodes = prep["too_thin_nodes"]
        paint_nodes = prep["paint_nodes"]
        unpaintable_thin_cells = prep["unpaintable_thin_cells"]
        d_outer_f = prep["d_outer_f"]
        target_nodal = prep["target_nodal"]
        target_cell = prep["target_cell"]
        roi_summary = prep["roi_summary"]
        roi_defined = bool(prep["roi_defined"])
        roi_cell = prep["roi_cell"]
        eff_model = str(prep["eff_model"])
        smart_hybrid_stats = dict(prep["smart_hybrid_stats"])
        sim_cell = prep["sim_cell"]
        b_cell = prep["b_cell"]
        t_cell = prep["t_cell"]
        mm_cell = prep["mm_cell"]
        intended_core_cells = prep["intended_core_cells"]
        direct_fb_cells = prep["direct_fb_cells"]
        ncos_cell = prep["ncos_cell"]
        overshoot = float(prep["overshoot"])
        d_outside = prep["d_outside"]
        paint_cells = prep["paint_cells_init"].copy()
        carve_cells = prep["carve_cells_init"].copy()
        pocket_depth_g = prep["pocket_depth_g_init"].copy()
    else:
        t_param0 = time.perf_counter()
        ok_sel, msg_sel, valid_fids = validate_selection_for_mesh(orig_mesh, region.face_ids)
        if not ok_sel:
            raise GeometryGateError(f"Selezione regione '{region.name}' non valida: {msg_sel}")

        param = compute_region_parameterization(
            orig_mesh,
            valid_fids,
            projection_mode=region.projection_mode,
            min_normal_cos=region.min_normal_cos,
        )
        if len(param.undecoratable_face_ids) >= len(valid_fids):
            raise GeometryGateError(
                f"Regione '{region.name}': tutte le {len(valid_fids)} facce selezionate risultano troppo oblique/non decorabili (cos < {region.min_normal_cos})."
            )

        use_cyl_v = bool(
            param.projection_mode == "cylindrical_local"
            and param.cylinder_center_xz_mm is not None
            and param.cylinder_radius_mm is not None
            and param.cylinder_axis_is_v
        )
        allow_tiled_streaming = (not use_cyl_v) and (max_grid_cells is None or int(max_grid_cells) >= 16384) and (int(tile_size_cells) >= 8)

        eff_res = float(resolution_mm_per_px) if resolution_mm_per_px is not None else max(
            0.75, min(4.0, max(param.span_u_mm, param.span_v_mm) / 84.0)
        )
        grid_info = compute_adaptive_grid_for_region(
            param.span_u_mm,
            param.span_v_mm,
            resolution_mm_per_px=eff_res,
            max_grid_cells=max_grid_cells,
            ram_budget_mb=ram_budget_mb,
            tile_size_cells=tile_size_cells,
            allow_tiled_streaming=allow_tiled_streaming,
        )
        nx, ny = int(grid_info["nx"]), int(grid_info["ny"])

        w2l_3x4 = param.world_to_local_4x4[:3, :4].tolist()
        l2w_3x4 = param.local_to_world_4x4[:3, :4].tolist()

        # Keep orig_mf and cur_core_mf untouched in CAD WORLD frame to avoid affine roundtrip signed-volume slivers
        rc_world = world_raycaster or get_mesh_selection_index(mesh_for_ray_world).raycaster
        rc_prior_world: SharedMeshRaycaster | None = None
        prior_world_mesh: trimesh.Trimesh | None = None
        if has_prior_regions:
            prior_world_mesh = manifold_to_trimesh(cur_core_mf)
            rc_prior_world = SharedMeshRaycaster(prior_world_mesh, default_chunk_size=1024)

        selected_set = set(valid_fids)
        sel_v_idx = np.unique(orig_mesh.faces[valid_fids].ravel())
        sel_v_loc = trimesh.transformations.transform_points(
            np.asarray(orig_mesh.vertices[sel_v_idx], dtype=np.float64), param.world_to_local_4x4
        )
        wbmin, wbmax = mesh_for_ray_world.bounds
        corners_w = np.array(
            [[x, y, z] for x in (wbmin[0], wbmax[0]) for y in (wbmin[1], wbmax[1]) for z in (wbmin[2], wbmax[2])],
            dtype=np.float64,
        )
        corners_l = trimesh.transformations.transform_points(corners_w, param.world_to_local_4x4)
        zmax_l = float(max(corners_l[:, 2].max(), sel_v_loc[:, 2].max()))
        w2l_rot = param.world_to_local_4x4[:3, :3]

        u0_mm, u1_mm = param.u_bounds_mm
        v0_mm, v1_mm = param.v_bounds_mm
        pad_u = 0.5 * param.span_u_mm / max(nx - 1, 1)
        pad_v = 0.5 * param.span_v_mm / max(ny - 1, 1)
        us = np.linspace(u0_mm - pad_u, u1_mm + pad_u, nx, dtype=np.float64)
        vs = np.linspace(v0_mm - pad_v, v1_mm + pad_v, ny, dtype=np.float64)
        u_grid, v_grid = np.meshgrid(us, vs)

        def _sample_local_rays(ug: np.ndarray, vg: np.ndarray):
            sh = ug.shape
            if use_cyl_v:
                ca, cz = param.cylinder_center_xz_mm  # type: ignore[misc]
                rad_c = float(param.cylinder_radius_mm)  # type: ignore[arg-type]
                thetas = (ug.ravel() / max(rad_c, 1.0))
                r_start = max(rad_c, float(np.max(np.hypot(corners_l[:, 0] - ca, corners_l[:, 2] - cz)))) + 15.0
                origins_loc = np.column_stack([
                    ca + r_start * np.sin(thetas),
                    vg.ravel(),
                    cz + r_start * np.cos(thetas),
                ])
                dirs_loc = np.column_stack([
                    -np.sin(thetas),
                    np.zeros(ug.size, dtype=np.float64),
                    -np.cos(thetas),
                ])
                ray_mode_out = "cylindrical_local_y"
            else:
                start_z = zmax_l + 15.0
                origins_loc = np.column_stack([ug.ravel(), vg.ravel(), np.full(ug.size, start_z, dtype=np.float64)])
                dirs_loc = np.tile(np.array([[0.0, 0.0, -1.0]], dtype=np.float64), (ug.size, 1))
                ray_mode_out = "+Z"

            origins_w, dirs_w = SharedMeshRaycaster.transform_rays(origins_loc, dirs_loc, param.local_to_world_4x4)
            locs_w, rids, tri_ids = rc_world.intersects_location_chunked(
                origins_w,
                dirs_w,
                multiple_hits=True,
                chunk_size=1024,
                cancel_cb=cancel_cb,
                memory_guard=memory_guard,
            )
            locs_loc = trimesh.transformations.transform_points(locs_w, param.world_to_local_4x4) if len(locs_w) > 0 else locs_w
            hit_nrms_loc = (
                np.asarray(mesh_for_ray_world.face_normals[tri_ids], dtype=np.float64) @ w2l_rot.T
                if len(tri_ids) > 0
                else np.zeros((0, 3), dtype=np.float64)
            )
            buckets: dict[int, list[tuple[float, float, float, np.ndarray, int]]] = defaultdict(list)
            for loc, rid, tid, nrm_l in zip(locs_loc, rids, tri_ids, hit_nrms_loc):
                r_i = int(rid)
                t_i = int(tid)
                out_dir = -dirs_loc[r_i]
                proj_d = float(np.dot(loc - np.array([param.cylinder_center_xz_mm[0], 0.0, param.cylinder_center_xz_mm[1]]), out_dir)) if use_cyl_v else float(loc[2])  # type: ignore[index]
                dot_n = float(np.dot(nrm_l, out_dir))
                buckets[r_i].append((proj_d, proj_d, dot_n, loc, t_i))

            core_wall_by_rid: dict[int, tuple[float, float]] = {}
            if has_prior_regions and rc_prior_world is not None:
                cw_locs_w, cw_rids, _ = rc_prior_world.intersects_location_chunked(
                    origins_w, dirs_w, multiple_hits=True, chunk_size=1024, cancel_cb=cancel_cb
                )
                cw_locs_loc = trimesh.transformations.transform_points(cw_locs_w, param.world_to_local_4x4) if len(cw_locs_w) > 0 else cw_locs_w
                c_buckets: dict[int, list[tuple[float, float, float, np.ndarray]]] = defaultdict(list)
                for loc_c, rid_c in zip(cw_locs_loc, cw_rids):
                    ri_c = int(rid_c)
                    out_dir_c = -dirs_loc[ri_c]
                    pd_c = float(np.dot(loc_c - np.array([param.cylinder_center_xz_mm[0], 0.0, param.cylinder_center_xz_mm[1]]), out_dir_c)) if use_cyl_v else float(loc_c[2])  # type: ignore[index]
                    c_buckets[ri_c].append((pd_c, pd_c, 1.0, loc_c))
                for ri_c, c_items in c_buckets.items():
                    c_items.sort(key=lambda x: x[0], reverse=True)
                    ok_c, d_out_c, d_in_c, _ = _classify_ray_column(c_items)
                    if ok_c:
                        core_wall_by_rid[ri_c] = (d_out_c, d_in_c)

            d_out_a = np.full(ug.size, np.nan, dtype=np.float64)
            d_in_a = np.full(ug.size, np.nan, dtype=np.float64)
            ncos_a = np.zeros(ug.size, dtype=np.float64)
            pts_a = np.full((ug.size, 3), np.nan, dtype=np.float64)
            mh_a = np.zeros(ug.size, dtype=bool)
            sel_hit_a = np.zeros(ug.size, dtype=bool)
            amb_sel = 0
            for r_i, items in buckets.items():
                items_s = sorted(items, key=lambda x: x[0], reverse=True)
                top_tid = int(items_s[0][4])
                is_sel = top_tid in selected_set
                ok_ray, d_out, d_in, is_multi = _classify_ray_column([it[:4] for it in items_s])
                if not ok_ray:
                    if is_sel:
                        amb_sel += 1
                    continue
                if has_prior_regions:
                    cw = core_wall_by_rid.get(r_i)
                    if cw is None or abs(cw[0] - d_out) > 0.05:
                        # This exterior point was already modified by a higher-priority region
                        continue
                    d_in = cw[1]
                d_out_a[r_i] = d_out
                d_in_a[r_i] = d_in
                ncos_a[r_i] = max(0.0, items_s[0][2])
                pts_a[r_i] = items_s[0][3]
                mh_a[r_i] = is_multi
                sel_hit_a[r_i] = is_sel
            return (
                d_out_a.reshape(sh),
                d_in_a.reshape(sh),
                ncos_a.reshape(sh),
                pts_a.reshape((*sh, 3)),
                mh_a.reshape(sh),
                np.isfinite(d_out_a).reshape(sh),
                sel_hit_a.reshape(sh),
                amb_sel,
                ray_mode_out,
            )

        d_outer_g, d_inner_g, ncos_g, pts_loc, multi_hit_g, valid_nodes, sel_hit_nodes, amb_sel, ray_mode_used = _sample_local_rays(u_grid, v_grid)
        if not np.any(sel_hit_nodes):
            raise GeometryGateError(
                f"Regione '{region.name}': nessuna superficie valida selezionata (raggi ambigui/cavità non supportate={amb_sel}, fail-closed senza fallback distruttivo)."
            )

        wall_ray_g = np.where(valid_nodes, np.abs(d_outer_g - d_inner_g), 0.0)
        wall_perp_g = wall_ray_g * np.clip(ncos_g, 0.0, 1.0)
        eff_wall_g = np.minimum(wall_ray_g, wall_perp_g)

        # Check protected boxes (transformed to local space)
        prot_nodes = np.zeros((ny, nx), dtype=bool)
        protected_union_world = _protected_union_from_boxes(protected_mask.protected_boxes_min_max)
        pts_world_flat = trimesh.transformations.transform_points(
            np.nan_to_num(pts_loc.reshape(-1, 3), nan=0.0), param.local_to_world_4x4
        ).reshape((ny, nx, 3))
        if protected_mask.protected_boxes_min_max:
            for pmin, pmax in protected_mask.protected_boxes_min_max:
                prot_nodes |= (
                    valid_nodes
                    & (pts_world_flat[..., 0] >= pmin[0]) & (pts_world_flat[..., 0] <= pmax[0])
                    & (pts_world_flat[..., 1] >= pmin[1]) & (pts_world_flat[..., 1] <= pmax[1])
                    & (pts_world_flat[..., 2] >= pmin[2]) & (pts_world_flat[..., 2] <= pmax[2])
                )

        req_opt_depth = min(max_top_layers * layer_height_mm / 0.55, 1.25)
        min_wall = float(protected_mask.min_structural_wall_mm)
        extra_margin = max(0.0, float(conservative_extra_margin_mm))
        eff_min_wall_g = (min_wall + extra_margin) + np.where(protected_mask.protect_multi_hit_rear & multi_hit_g, 0.20, 0.0)
        margin_perp_g = np.where(valid_nodes, eff_wall_g - eff_min_wall_g, -1.0)

        # Sample both cell midpoints (0.5, 0.5) AND verifier interior probe (0.63, 0.59) to catch sub-cell curvature/rib drops early
        u_mid = 0.5 * (u_grid[:-1, :-1] + u_grid[1:, 1:])
        v_mid = 0.5 * (v_grid[:-1, :-1] + v_grid[1:, 1:])
        d_out_m, d_in_m, ncos_m, _, mh_m, valid_m, _, _, _ = _sample_local_rays(u_mid, v_mid)
        wall_ray_m = np.where(valid_m, np.abs(d_out_m - d_in_m), 0.0)
        eff_wall_m = np.minimum(wall_ray_m, wall_ray_m * np.clip(ncos_m, 0.0, 1.0))
        margin_mid = np.where(valid_m, eff_wall_m - ((min_wall + extra_margin) + np.where(protected_mask.protect_multi_hit_rear & mh_m, 0.20, 0.0)), np.inf)

        u_prb = 0.63 * u_grid[:-1, :-1] + 0.37 * u_grid[1:, 1:]
        v_prb = 0.59 * v_grid[:-1, :-1] + 0.41 * v_grid[1:, 1:]
        d_out_p, d_in_p, ncos_p, _, mh_p, valid_p, _, _, _ = _sample_local_rays(u_prb, v_prb)
        wall_ray_p = np.where(valid_p, np.abs(d_out_p - d_in_p), 0.0)
        eff_wall_p = np.minimum(wall_ray_p, wall_ray_p * np.clip(ncos_p, 0.0, 1.0))
        margin_prb = np.where(valid_p, eff_wall_p - ((min_wall + extra_margin) + np.where(protected_mask.protect_multi_hit_rear & mh_p, 0.20, 0.0)), np.inf)
        margin_subcell = np.minimum(margin_mid, margin_prb)

        m_valid_only = np.where(valid_nodes, margin_perp_g, np.inf)
        m_valid_only[:-1, :-1] = np.minimum(m_valid_only[:-1, :-1], margin_subcell)
        m_valid_only[:-1, 1:] = np.minimum(m_valid_only[:-1, 1:], margin_subcell)
        m_valid_only[1:, :-1] = np.minimum(m_valid_only[1:, :-1], margin_subcell)
        m_valid_only[1:, 1:] = np.minimum(m_valid_only[1:, 1:], margin_subcell)
        m_3x3 = minimum_filter(m_valid_only, size=3, mode="nearest")
        margin_perp_g = np.where(valid_nodes, np.minimum(margin_perp_g, m_3x3), -1.0)

        slope_ok = ncos_g >= float(region.min_normal_cos)
        too_thin_nodes = sel_hit_nodes & (~prot_nodes) & slope_ok & (margin_perp_g < layer_height_mm)
        moderate_thin_nodes = sel_hit_nodes & (~prot_nodes) & slope_ok & (margin_perp_g >= layer_height_mm) & (margin_perp_g < req_opt_depth)

        paint_nodes = valid_nodes & sel_hit_nodes & (~prot_nodes) & slope_ok & (margin_perp_g >= layer_height_mm)
        paint_cells = paint_nodes[:-1, :-1] & paint_nodes[:-1, 1:] & paint_nodes[1:, :-1] & paint_nodes[1:, 1:]
        if not np.any(paint_cells):
            raise GeometryGateError(
                f"Regione '{region.name}' non decorabile: 0 celle valide (spessore < {min_wall:.2f} mm su facce selezionate, undercut o inclinazione eccessiva; cavità/raggi ambigui={amb_sel})."
            )

        unpaintable_thin_cells = sel_hit_nodes[:-1, :-1] & sel_hit_nodes[:-1, 1:] & sel_hit_nodes[1:, :-1] & sel_hit_nodes[1:, 1:] & (
            too_thin_nodes[:-1, :-1] | too_thin_nodes[:-1, 1:] | too_thin_nodes[1:, :-1] | too_thin_nodes[1:, 1:]
        )
        direct_fb_cells = (
            (moderate_thin_nodes[:-1, :-1] | moderate_thin_nodes[:-1, 1:] | moderate_thin_nodes[1:, :-1] | moderate_thin_nodes[1:, 1:])
            & paint_cells
        )

        if np.any(valid_nodes) and not np.all(valid_nodes):
            _, idx_edt = distance_transform_edt(~valid_nodes, return_indices=True)
            d_outer_f = d_outer_g[tuple(idx_edt)]
        else:
            d_outer_f = np.nan_to_num(d_outer_g, nan=0.0)

        # Sample artwork via shared UV sampler (matches Live 3D Texture Preview identically)
        uv_nodes = np.stack([
            np.clip((u_grid - u0_mm) / max(param.span_u_mm, 1e-4), 0.0, 1.0),
            np.clip((v_grid - v0_mm) / max(param.span_v_mm, 1e-4), 0.0, 1.0),
        ], axis=-1)
        uv_cells = 0.25 * (uv_nodes[:-1, :-1] + uv_nodes[:-1, 1:] + uv_nodes[1:, :-1] + uv_nodes[1:, 1:])
        reg_aspect = param.span_u_mm / max(param.span_v_mm, 1e-4)
        target_nodal, _ = sample_artwork_for_uv(
            region.image,
            uv_nodes,
            region_aspect=reg_aspect,
            offset_xy=region.offset_xy,
            scale=region.scale,
            rotation_deg=region.rotation_deg,
            fit_mode=region.fit_mode,
            crop_uv=region.crop_uv,
        )
        target_cell, _ = sample_artwork_for_uv(
            region.image,
            uv_cells,
            region_aspect=reg_aspect,
            offset_xy=region.offset_xy,
            scale=region.scale,
            rotation_deg=region.rotation_deg,
            fit_mode=region.fit_mode,
            crop_uv=region.crop_uv,
        )

        if region.roi_regions:
            eff_roi_nodes, roi_summary = rasterize_roi_regions(
                region.roi_regions,
                ny,
                nx,
                image_offset_xy=region.offset_xy,
                image_scale=region.scale,
                image_rotation_deg=region.rotation_deg,
                coord_space=region.roi_coord_space,
                source_image_size=region.image.size,
            )
        else:
            eff_roi_nodes = np.zeros((ny, nx), dtype=bool)
            roi_summary = {
                "roi_defined": False,
                "roi_scope": "UNIFORM_FULL_SURFACE",
                "roi_area_fraction": 0.0,
                "active_region_count": 0,
                "coord_space": region.roi_coord_space,
                "region_names": [],
            }
        roi_defined = bool(roi_summary["roi_defined"])
        roi_cell = (
            eff_roi_nodes[:-1, :-1] | eff_roi_nodes[:-1, 1:] | eff_roi_nodes[1:, :-1] | eff_roi_nodes[1:, 1:]
        ) if roi_defined else np.zeros((ny - 1, nx - 1), dtype=bool)

        _add_timing("parameterize_and_raycast", time.perf_counter() - t_param0)
        _check_runtime_budget("optical_matching")
        t_opt0 = time.perf_counter()
        eff_layers = 0 if matching_mode == "direct" else max_top_layers
        eff_model = "beer_lambert" if matching_mode in {"direct", "optical_conformal"} else optical_model
        gamut = build_multifilament_gamut(filaments, model=eff_model, layer_height_mm=layer_height_mm, max_top_layers=eff_layers)

        pts_c_loc = 0.25 * (pts_loc[:-1, :-1] + pts_loc[:-1, 1:] + pts_loc[1:, :-1] + pts_loc[1:, 1:])
        cell_z_loc = np.nan_to_num(pts_c_loc[..., 2], nan=0.0)

        smart_hybrid_stats: dict[str, object] = {}
        if matching_mode == "smart_hybrid":
            sh_cfg = smart_hybrid_config if isinstance(smart_hybrid_config, SmartHybridConfig) else SmartHybridConfig(
                name="SMART_QUALITY",
                bg_max_top_layers=2,
                bg_swap_penalty_de=1.2,
                layer_prune_de_budget=1.2,
                bg_max_active_slots=5,
                roi_dither_de=selective_dither_de,
            )
            state_cell, sim_cell, smart_hybrid_stats = optimize_smart_hybrid_states(
                target_cell,
                gamut,
                paint_cells,
                cell_z_loc,
                layer_height_mm,
                roi_mask_cells=roi_cell,
                roi_defined=roi_defined,
                config=sh_cfg,
                compute_backend=compute_backend,
            )
        elif matching_mode == "hybrid_adaptive_roi" and roi_defined:
            state_cell, sim_cell, smart_hybrid_stats = match_image_adaptive_swap_budget(
                target_cell,
                gamut,
                roi_mask=roi_cell,
                roi_dither_de_threshold=selective_dither_de,
                compute_backend=compute_backend,
            )
        elif matching_mode == "direct_bg_optical_roi" and roi_defined:
            state_cell, sim_cell, smart_hybrid_stats = match_image_direct_bg_optical_roi(
                target_cell,
                gamut,
                roi_mask=roi_cell,
                roi_dither_de_threshold=selective_dither_de,
                compute_backend=compute_backend,
            )
        else:
            dither = selective_dither_de if matching_mode in {"hybrid", "hybrid_adaptive_roi"} else 0.0
            state_cell, sim_cell = match_image_to_gamut(
                target_cell,
                gamut,
                selective_dither_de_threshold=dither,
                compute_backend=compute_backend,
            )

        avail_cell_perp = np.maximum(
            0.0,
            np.minimum(
                np.minimum(margin_perp_g[:-1, :-1], margin_perp_g[:-1, 1:]),
                np.minimum(margin_perp_g[1:, :-1], margin_perp_g[1:, 1:]),
            ),
        )
        if protected_mask.protect_low_thickness_fallback != "direct_color":
            paint_cells = paint_cells & (avail_cell_perp >= req_opt_depth - 1e-6)
            if not np.any(paint_cells):
                raise GeometryGateError(
                    f"Regione '{region.name}' non decorabile: 0 celle con margine sufficiente (fallback='exclude')."
                )

        base_sub_target = max(float(layer_height_mm) * 2.0, 0.24)
        state_cell, sim_cell, clamp_aware_stats = apply_clamp_aware_state_selection(
            target_cell,
            state_cell,
            gamut,
            avail_cell_perp,
            paint_cells,
            core_idx=0,
            base_min_mm=base_sub_target,
        )
        smart_hybrid_stats["clamp_aware_selection"] = clamp_aware_stats

        b_cell = gamut.base_idx[state_cell]
        t_cell = gamut.top_idx[state_cell]
        mm_cell = gamut.top_mm[state_cell]

        # Cells matching StructuralCore F0 solid color remain uncarved inside StructuralCore_F0
        intended_core_cells = paint_cells & (b_cell == 0) & (t_cell < 0)
        carve_cells = paint_cells & (~intended_core_cells)
        # Direct fallback cells for telemetry: cells forced to 1-filament solid below full req_opt_depth
        direct_fb_cells = paint_cells & (t_cell < 0) & (b_cell != 0) & (avail_cell_perp < req_opt_depth)

        req_cell_perp = np.zeros_like(avail_cell_perp, dtype=np.float64)
        m_core_over = carve_cells & (b_cell == 0) & (t_cell >= 0)
        m_solid_nc = carve_cells & (b_cell != 0) & (t_cell < 0)
        m_stack_nc = carve_cells & (b_cell != 0) & (t_cell >= 0)
        req_cell_perp[m_core_over] = np.minimum(avail_cell_perp[m_core_over], np.maximum(mm_cell[m_core_over], layer_height_mm))
        # Maximize solid opacity where depth allows while staying <= req_opt_depth and <= avail_cell_perp
        req_cell_perp[m_solid_nc] = np.minimum(avail_cell_perp[m_solid_nc], req_opt_depth)
        req_cell_perp[m_stack_nc] = np.minimum(
            avail_cell_perp[m_stack_nc],
            np.maximum(mm_cell[m_stack_nc] + max(0.36, base_sub_target), min(req_opt_depth, float(max_top_layers) * layer_height_mm + 0.36)),
        )

        overshoot = 0.80
        safe_ncos_g = np.maximum(ncos_g, 0.25)
        ncos_cell = np.clip(0.25 * (ncos_g[:-1, :-1] + ncos_g[:-1, 1:] + ncos_g[1:, :-1] + ncos_g[1:, 1:]), 0.40, 1.0)
        max_ray_carve_g = np.where(paint_nodes, np.maximum(0.0, margin_perp_g / safe_ncos_g), 0.0)
        req_cell_ray = np.where(carve_cells, req_cell_perp / np.maximum(ncos_cell, 0.30), 0.0)
        pocket_depth_g = np.zeros_like(max_ray_carve_g, dtype=np.float64)
        pocket_depth_g[:-1, :-1] = np.maximum(pocket_depth_g[:-1, :-1], req_cell_ray)
        pocket_depth_g[:-1, 1:] = np.maximum(pocket_depth_g[:-1, 1:], req_cell_ray)
        pocket_depth_g[1:, :-1] = np.maximum(pocket_depth_g[1:, :-1], req_cell_ray)
        pocket_depth_g[1:, 1:] = np.maximum(pocket_depth_g[1:, 1:], req_cell_ray)
        pocket_depth_g = np.minimum(pocket_depth_g, max_ray_carve_g)

        d_outside = d_outer_f + overshoot

        _add_timing("optical_matching", time.perf_counter() - t_opt0)
        if _immutable_cache is not None:
            _immutable_cache["prepared"] = {
                "valid_fids": valid_fids,
                "param": param,
                "grid_info": grid_info,
                "nx": nx,
                "ny": ny,
                "eff_res": eff_res,
                "w2l_3x4": w2l_3x4,
                "l2w_3x4": l2w_3x4,
                "w2l_rot": w2l_rot,
                "rc_world": rc_world,
                "rc_prior_world": rc_prior_world,
                "prior_world_mesh": prior_world_mesh,
                "selected_set": selected_set,
                "zmax_l": zmax_l,
                "u_grid": u_grid,
                "v_grid": v_grid,
                "d_outer_g": d_outer_g,
                "wall_perp_g": wall_perp_g,
                "ncos_g": ncos_g,
                "valid_nodes": valid_nodes,
                "sel_hit_nodes": sel_hit_nodes,
                "amb_sel": amb_sel,
                "ray_mode_used": ray_mode_used,
                "prot_nodes": prot_nodes,
                "protected_union_world": protected_union_world,
                "pts_world_flat": pts_world_flat,
                "req_opt_depth": req_opt_depth,
                "min_wall": min_wall,
                "extra_margin": extra_margin,
                "margin_perp_g": margin_perp_g,
                "too_thin_nodes": too_thin_nodes,
                "paint_nodes": paint_nodes,
                "unpaintable_thin_cells": unpaintable_thin_cells,
                "d_outer_f": d_outer_f,
                "target_nodal": target_nodal,
                "target_cell": target_cell,
                "roi_summary": roi_summary,
                "roi_defined": roi_defined,
                "roi_cell": roi_cell,
                "eff_model": eff_model,
                "smart_hybrid_stats": dict(smart_hybrid_stats),
                "sim_cell": sim_cell,
                "b_cell": b_cell,
                "t_cell": t_cell,
                "mm_cell": mm_cell,
                "intended_core_cells": intended_core_cells,
                "direct_fb_cells": direct_fb_cells,
                "ncos_cell": ncos_cell,
                "overshoot": overshoot,
                "d_outside": d_outside,
                "paint_cells_init": paint_cells.copy(),
                "carve_cells_init": carve_cells.copy(),
                "pocket_depth_g_init": pocket_depth_g.copy(),
            }
    def _build_grid_mf_sub(ug: np.ndarray, vg: np.ndarray, top_d: np.ndarray, bot_d: np.ndarray, mask_c: np.ndarray) -> m3d.Manifold:
        if ray_mode_used == "cylindrical_local_y":
            ca, cz = param.cylinder_center_xz_mm  # type: ignore[misc]
            rad_c = max(float(param.cylinder_radius_mm), 1.0)  # type: ignore[arg-type]
            th_g = ug / rad_c
            sin_t, cos_t = np.sin(th_g), np.cos(th_g)
            ny_g, nx_g = ug.shape
            n_uv = ny_g * nx_g
            top_pts = np.column_stack([(ca + top_d * sin_t).ravel(), vg.ravel(), (cz + top_d * cos_t).ravel()])
            bot_pts = np.column_stack([(ca + bot_d * sin_t).ravel(), vg.ravel(), (cz + bot_d * cos_t).ravel()])
            verts_c = np.vstack([top_pts, bot_pts])
            tris_c: list[list[int]] = []
            jj, ii = np.nonzero(mask_c)
            for j, i in zip(jj.tolist(), ii.tolist()):
                a = j * nx_g + i
                b = a + 1
                c = (j + 1) * nx_g + i + 1
                d = (j + 1) * nx_g + i
                ba, bb, bc, bd = n_uv + a, n_uv + b, n_uv + c, n_uv + d
                tris_c.extend([
                    [a, b, c], [a, c, d],
                    [ba, bc, bb], [ba, bd, bc],
                    [a, bb, b], [a, ba, bb],
                    [d, c, bc], [d, bc, bd],
                    [a, d, bd], [a, bd, ba],
                    [b, bb, bc], [b, bc, c],
                ])
            if not tris_c:
                return m3d.Manifold()
            MeshCls = m3d.Mesh64 if hasattr(m3d, "Mesh64") else m3d.Mesh
            m_c = MeshCls(vert_properties=verts_c.astype(np.float64), tri_verts=np.asarray(tris_c, dtype=np.uint64))
            m_c.merge()
            mf_c = m3d.Manifold(m_c)
            return mf_c if mf_c.volume() >= 0 else m3d.Manifold()
        return _build_tiled_grid_manifold(ug, vg, top_d, bot_d, mask_c, "+Z", tile_size_cells=tile_size_cells, cancel_cb=cancel_cb)

    def _build_world_pocket_sub(ug: np.ndarray, vg: np.ndarray, d_t: np.ndarray, d_b: np.ndarray, msk: np.ndarray) -> m3d.Manifold:
        if ray_mode_used != "+Z":
            loc_mf = _build_grid_mf_sub(ug, vg, d_t, d_b, msk)
            return loc_mf.transform(l2w_3x4) if not loc_mf.is_empty() else m3d.Manifold()
        if cutter_strategy in {"s2pocket_bo_cutters", "stride2_world"}:
            return _build_exact_grid_manifold_world_fallback(ug, vg, d_t, d_b, msk, param.local_to_world_4x4, cancel_cb=cancel_cb)
        return _build_boundary_only_grid_manifold_world(
            ug, vg, d_t, d_b, msk, param.local_to_world_4x4,
            alt_diagonal=(cutter_strategy == "boundary_only_alt_diag"),
            cancel_cb=cancel_cb,
        )

    def _build_world_cutter_sub(ug: np.ndarray, vg: np.ndarray, d_t: np.ndarray, d_b: np.ndarray, msk: np.ndarray) -> m3d.Manifold:
        if ray_mode_used != "+Z":
            loc_mf = _build_grid_mf_sub(ug, vg, d_t, d_b, msk)
            return loc_mf.transform(l2w_3x4) if not loc_mf.is_empty() else m3d.Manifold()
        if cutter_strategy == "stride2_world":
            return _build_exact_grid_manifold_world_fallback(ug, vg, d_t, d_b, msk, param.local_to_world_4x4, cancel_cb=cancel_cb)
        return _build_boundary_only_grid_manifold_world(
            ug, vg, d_t, d_b, msk, param.local_to_world_4x4,
            alt_diagonal=(cutter_strategy == "boundary_only_alt_diag"),
            cancel_cb=cancel_cb,
        )

    def _cell_centers_world_xyz(mask_c: np.ndarray) -> list[list[float]]:
        if not np.any(mask_c):
            return []
        c_pts = 0.25 * (
            pts_world_flat[:-1, :-1] + pts_world_flat[:-1, 1:] + pts_world_flat[1:, :-1] + pts_world_flat[1:, 1:]
        )
        sel_p = c_pts[mask_c]
        if len(sel_p) > 2000:
            step_p = max(1, len(sel_p) // 2000)
            sel_p = sel_p[::step_p]
        return [[round(float(p[0]), 3), round(float(p[1]), 3), round(float(p[2]), 3)] for p in sel_p[:2000]]

    tile_step = max(8, int(tile_size_cells))
    use_tiled_streaming = (ray_mode_used == "+Z") and ((nx - 1) > tile_step or (ny - 1) > tile_step)
    if progress_cb is not None:
        mode_lbl = "tiled streaming" if use_tiled_streaming else "booleana canonica"
        progress_cb(60, f"Partizione {mode_lbl} su '{region.name}' ({nx - 1}x{ny - 1} celle, {eff_res:.2f} mm/px)...")

    initial_paint_cells = int(paint_cells.sum())
    reduced_cells_mask = np.zeros_like(paint_cells)
    excluded_cells_mask = np.zeros_like(paint_cells)
    initial_violations = 0
    iterations_run = 0
    prior_ctxs = [c for c in list(prior_wall_verify_ctxs or []) if isinstance(c, dict)]
    max_repair_iters = 4 if prior_ctxs else 3

    material_world_mfs: dict[int, m3d.Manifold] = {}
    material_world_export_pieces: dict[int, list[tuple[str, m3d.Manifold]]] = {}
    next_core_world = cur_core_mf
    core_world_tm = trimesh.Trimesh()
    resolved_ov_vol = 0.0
    res_wall_stats: dict[str, object] = {"checked_carved_cells": 0, "min_residual_perp_wall_mm": None, "violations": 0, "violating_cells": []}
    res_wall_failures: list[str] = []
    t_cell_work = t_cell.copy()

    def _pad_tile_with_apron(
        ug_s: np.ndarray,
        vg_s: np.ndarray,
        do_s: np.ndarray,
        d_pbot_s: np.ndarray,
        d_sbot_s: np.ndarray,
        crv_s: np.ndarray,
        b_s: np.ndarray,
        t_s: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Extend tile cutters transversely across planar split seams to avoid coplanar overlap/drift."""
        du = float(ug_s[0, 1] - ug_s[0, 0]) if ug_s.shape[1] > 1 else 1.0
        dv = float(vg_s[1, 0] - vg_s[0, 0]) if vg_s.shape[0] > 1 else 1.0
        au, av = 0.35 * du, 0.35 * dv
        u1 = np.concatenate([[ug_s[0, 0] - au], ug_s[0, :], [ug_s[0, -1] + au]])
        v1 = np.concatenate([[vg_s[0, 0] - av], vg_s[:, 0], [vg_s[-1, 0] + av]])
        ug2, vg2 = np.meshgrid(u1, v1)
        return (
            ug2,
            vg2,
            np.pad(do_s, ((1, 1), (1, 1)), mode="edge"),
            np.pad(d_pbot_s, ((1, 1), (1, 1)), mode="edge"),
            np.pad(d_sbot_s, ((1, 1), (1, 1)), mode="edge"),
            np.pad(crv_s, ((1, 1), (1, 1)), mode="edge"),
            np.pad(b_s, ((1, 1), (1, 1)), mode="edge"),
            np.pad(t_s, ((1, 1), (1, 1)), mode="edge"),
        )

    def _run_global_pocket_carve_and_wall_repair() -> tuple[m3d.Manifold, m3d.Manifold, trimesh.Trimesh]:
        nonlocal initial_violations, iterations_run, resolved_ov_vol, res_wall_stats, res_wall_failures
        p_in = m3d.Manifold()
        core_out = cur_core_mf
        core_tm_out = trimesh.Trimesh()
        for it_g in range(max_repair_iters + 1):
            if cancel_cb is not None and cancel_cb():
                raise RuntimeError("Operazione annullata cooperativamente durante la verifica pareti.")
            iterations_run = it_g + 1
            d_pbot_g = d_outer_f - pocket_depth_g
            p_raw = _build_world_pocket_sub(u_grid, v_grid, d_outside, d_pbot_g, carve_cells)
            if not protected_union_world.is_empty() and not p_raw.is_empty():
                p_raw = p_raw - protected_union_world
            if it_g == 0 and has_prior_regions and not p_raw.is_empty():
                ov_mf = (p_raw ^ orig_mf) - cur_core_mf
                ov_vol = float(ov_mf.volume()) if not ov_mf.is_empty() else 0.0
                if ov_vol > 1e-4:
                    if overlap_policy == "reject":
                        raise GeometryGateError(
                            f"Sovrapposizione volumetrica 3D ({ov_vol:.4f} mm^3) sulla regione '{region.name}' (overlap_policy='reject')."
                        )
                    resolved_ov_vol = max(resolved_ov_vol, ov_vol)

            if not p_raw.is_empty() and float(p_raw.volume()) > 1e-6:
                p_in, core_out = cur_core_mf.split(p_raw)
            else:
                p_in, core_out = m3d.Manifold(), cur_core_mf
            del p_raw

            core_tm_out = manifold_to_trimesh(core_out)
            verify_mask_g = carve_cells if use_tiled_streaming else paint_cells
            if ray_mode_used == "+Z":
                res_wall_stats, res_wall_failures = verify_residual_wall_thickness(
                    core_out,
                    None,
                    u_grid,
                    v_grid,
                    d_outer_g,
                    wall_perp_g,
                    ncos_g,
                    verify_mask_g,
                    min_wall,
                    "+Z",
                    core_world_mesh=core_tm_out,
                    local_to_world_4x4=param.local_to_world_4x4,
                    world_to_local_4x4=param.world_to_local_4x4,
                )
            else:
                res_wall_stats, res_wall_failures = verify_residual_wall_thickness(
                    core_out,
                    None,
                    u_grid,
                    v_grid,
                    d_outer_g,
                    wall_perp_g,
                    ncos_g,
                    verify_mask_g,
                    min_wall,
                    "cylindrical_local_y",
                    core_world_mesh=core_tm_out,
                    local_to_world_4x4=param.local_to_world_4x4,
                    world_to_local_4x4=param.world_to_local_4x4,
                    cylinder_center_xz_mm=param.cylinder_center_xz_mm,
                    cylinder_radius_mm=param.cylinder_radius_mm,
                )

            n_v = int(res_wall_stats.get("violations", 0))
            prior_viols: list[dict[str, object]] = []
            if prior_ctxs and np.any(carve_cells):
                core_tm_rc = SharedMeshRaycaster(core_tm_out, default_chunk_size=1024)
                for p_ctx in prior_ctxs:
                    p_stats, _ = _check_region_ctx_residual_wall(core_out, core_tm_rc.mesh if hasattr(core_tm_rc, "mesh") else core_tm_out, core_tm_rc, p_ctx)
                    prior_viols.extend(list(p_stats.get("violating_cells") or []))
                del core_tm_rc

            if it_g == 0:
                initial_violations = n_v + len(prior_viols)
            if (n_v > 0 or prior_viols) and it_g < max_repair_iters:
                target_pad = 0.06 + extra_margin
                for vc in list(res_wall_stats.get("violating_cells") or []):
                    jv = int(vc["j"])
                    iv = int(vc["i"])
                    nc_v = max(float(vc.get("ncos_used", 0.5)), 0.25)
                    deficit = max(0.0, (min_wall + target_pad) - float(vc["res_perp_mm"]))
                    delta_ray = deficit / nc_v + 0.06
                    pocket_depth_g[jv : jv + 2, iv : iv + 2] = np.maximum(
                        0.0, pocket_depth_g[jv : jv + 2, iv : iv + 2] - delta_ray
                    )
                    min_nd = float(np.min(pocket_depth_g[jv : jv + 2, iv : iv + 2]))
                    if min_nd < layer_height_mm or it_g >= 1:
                        carve_cells[jv, iv] = False
                        paint_cells[jv, iv] = False
                        excluded_cells_mask[jv, iv] = True
                    else:
                        reduced_cells_mask[jv, iv] = True

                if prior_viols and np.any(carve_cells):
                    c_pts = 0.25 * (
                        pts_world_flat[:-1, :-1]
                        + pts_world_flat[:-1, 1:]
                        + pts_world_flat[1:, :-1]
                        + pts_world_flat[1:, 1:]
                    )
                    r_hit = max(2.2 * eff_res, min_wall + req_opt_depth + 1.5)
                    for pv in prior_viols:
                        w_xyz = pv.get("world_xyz")
                        if not w_xyz:
                            continue
                        carve_idx = np.argwhere(carve_cells)
                        if len(carve_idx) == 0:
                            break
                        pts_c = c_pts[carve_idx[:, 0], carve_idx[:, 1]]
                        dists = np.linalg.norm(pts_c - np.asarray(w_xyz, dtype=np.float64)[None, :], axis=1)
                        hit_sel = np.where(dists <= r_hit)[0]
                        if len(hit_sel) == 0:
                            best_k = int(np.argmin(dists))
                            if float(dists[best_k]) <= r_hit * 1.5:
                                hit_sel = np.array([best_k], dtype=np.int64)
                        deficit_pv = max(0.0, float(pv.get("deficit_mm", 0.2)))
                        delta_ray_pv = (deficit_pv + target_pad) / 0.5 + 0.10
                        for k_idx in hit_sel:
                            jv = int(carve_idx[k_idx, 0])
                            iv = int(carve_idx[k_idx, 1])
                            pocket_depth_g[jv : jv + 2, iv : iv + 2] = np.maximum(
                                0.0, pocket_depth_g[jv : jv + 2, iv : iv + 2] - delta_ray_pv
                            )
                            min_nd = float(np.min(pocket_depth_g[jv : jv + 2, iv : iv + 2]))
                            if min_nd < layer_height_mm or it_g >= 1:
                                carve_cells[jv, iv] = False
                                paint_cells[jv, iv] = False
                                excluded_cells_mask[jv, iv] = True
                            else:
                                reduced_cells_mask[jv, iv] = True

                if not np.any(carve_cells):
                    p_in, core_out = m3d.Manifold(), cur_core_mf
                    core_tm_out = manifold_to_trimesh(core_out)
                    res_wall_stats = {"checked_carved_cells": 0, "min_residual_perp_wall_mm": None, "violations": 0, "violating_cells": []}
                    res_wall_failures = []
                    break
                continue
            break
        return p_in, core_out, core_tm_out

    _check_runtime_budget("global_pocket_carve")
    t_gp0 = time.perf_counter()
    pocket_in_global, next_core_world, core_world_tm = _run_global_pocket_carve_and_wall_repair()
    if not np.any(paint_cells):
        raise GeometryGateError(
            f"Regione '{region.name}' non decorabile: nessuna cella rimasta dopo la correzione adattiva dello spessore."
        )
    if not pocket_in_global.is_empty() and not next_core_world.is_empty():
        ov_pk_core_mf = pocket_in_global ^ next_core_world
        ov_pk_core = float(ov_pk_core_mf.volume()) if (ov_pk_core_mf.status() == m3d.Error.NoError and not ov_pk_core_mf.is_empty()) else 1.0
        dv_pk_core = abs(float(pocket_in_global.volume()) + float(next_core_world.volume()) - float(cur_core_mf.volume()))
        if ov_pk_core > 1e-4 or dv_pk_core > 1e-4:
            comp_pk = cur_core_mf - next_core_world
            if comp_pk.status() == m3d.Error.NoError:
                pocket_in_global = comp_pk
    _add_timing("global_pocket_carve_and_wall_repair", time.perf_counter() - t_gp0)
    _write_checkpoint("global_pocket_carve_done")

    avail_g = 0.25 * (
        pocket_depth_g[:-1, :-1] + pocket_depth_g[:-1, 1:] + pocket_depth_g[1:, :-1] + pocket_depth_g[1:, 1:]
    )
    too_sh_g = carve_cells & (b_cell != 0) & (t_cell_work >= 0) & (avail_g < (layer_height_mm * 1.5))
    if np.any(too_sh_g):
        t_cell_work[too_sh_g] = -1
    two_nc_g = carve_cells & (b_cell != 0) & (t_cell_work >= 0)
    if np.any(two_nc_g):
        t_surf_g = np.clip(mm_cell / ncos_cell, layer_height_mm, np.maximum(avail_g - 0.12, layer_height_mm))
        tz_max_g = np.maximum(pocket_depth_g - 0.06, 0.5 * pocket_depth_g)
        tz_g = np.minimum(_cell_thickness_to_nodal(t_surf_g, two_nc_g, layer_height_mm), tz_max_g)
        d_surf_bot_g = d_outer_f - tz_g
    else:
        d_surf_bot_g = d_outer_f - pocket_depth_g
    d_pbot_global = d_outer_f - pocket_depth_g

    fallback_cutter_subs: list[object] = []
    if ray_mode_used == "+Z":
        if cutter_strategy != "stride2_world":
            fallback_cutter_subs.append(
                lambda ug, vg, d_t, d_b, msk: _build_exact_grid_manifold_world_fallback(
                    ug, vg, d_t, d_b, msk, param.local_to_world_4x4, cancel_cb=cancel_cb
                )
            )
        if cutter_strategy != "boundary_only_alt_diag":
            fallback_cutter_subs.append(
                lambda ug, vg, d_t, d_b, msk: _build_boundary_only_grid_manifold_world(
                    ug, vg, d_t, d_b, msk, param.local_to_world_4x4, alt_diagonal=True, cancel_cb=cancel_cb
                )
            )
        if cutter_strategy in {"stride2_world", "boundary_only_alt_diag"}:
            fallback_cutter_subs.append(
                lambda ug, vg, d_t, d_b, msk: _build_boundary_only_grid_manifold_world(
                    ug, vg, d_t, d_b, msk, param.local_to_world_4x4, alt_diagonal=False, cancel_cb=cancel_cb
                )
            )

    region_piece_sub_aabbs: dict[tuple[int, str], list[tuple[float, ...]]] = {}
    phantom_cleanup_audit: list[dict[str, object]] = []
    compose_unmerged_audit: list[dict[str, object]] = []
    intra_tile_tier_align_audit: list[dict[str, object]] = []

    if not use_tiled_streaming:
        t_mono0 = time.perf_counter()
        single_pieces, core_ret = _split_pocket_canonically_world(
            pocket_in_global,
            u_grid,
            v_grid,
            d_outer_f,
            d_pbot_global,
            d_surf_bot_g,
            carve_cells,
            b_cell,
            t_cell_work,
            param.local_to_world_4x4,
            build_cutter_fn=_build_world_cutter_sub,
            fallback_cutter_fns=fallback_cutter_subs,
            overshoot=overshoot,
            intra_tile_align_audit_out=intra_tile_tier_align_audit,
        )
        del pocket_in_global
        if not core_ret.is_empty() and float(core_ret.volume()) > 1e-7:
            next_core_world = next_core_world + core_ret
            core_world_tm = manifold_to_trimesh(next_core_world)
        del core_ret
        for f_idx, tdict in sorted(single_pieces.items()):
            if len(tdict) == 1:
                only_mf = next(iter(tdict.values()))
                material_world_export_pieces[f_idx] = [("", only_mf)]
                material_world_mfs[f_idx] = only_mf
            else:
                ordered_t = [(k, tdict[k]) for k in ("top", "bot") if k in tdict]
                material_world_export_pieces[f_idx] = ordered_t
                material_world_mfs[f_idx] = _balanced_union_manifolds([pmf for _, pmf in ordered_t])
        _add_timing("per_tile_csg_split", time.perf_counter() - t_mono0)
    else:
        us = u_grid[0, :]
        vs = v_grid[:, 0]
        i_cuts = sorted(set(list(range(0, nx - 1, tile_step)) + [nx - 1]))
        j_cuts = sorted(set(list(range(0, ny - 1, tile_step)) + [ny - 1]))
        ntx = len(i_cuts) - 1
        nty = len(j_cuts) - 1
        grid_info["tile_grid"] = [ntx, nty]
        grid_info["tile_count"] = int(ntx * nty)

        R_w = np.asarray(param.local_to_world_4x4[:3, :3], dtype=np.float64)
        t_w = np.asarray(param.local_to_world_4x4[:3, 3], dtype=np.float64)
        n_u = R_w[:, 0]
        n_v = R_w[:, 1]
        off_u0 = float(np.dot(t_w, n_u))
        off_v0 = float(np.dot(t_w, n_v))

        tiled_buckets: dict[tuple[int, str, int], list[m3d.Manifold]] = defaultdict(list)
        tiled_sub_aabbs: dict[tuple[int, str, int], list[tuple[float, ...]]] = defaultdict(list)
        core_ret_buckets: list[m3d.Manifold] = []
        has_global_two_layer = bool(np.any(two_nc_g))

        # Tiled partitioning of ONLY pocket_in_global so StructuralCore_F0 remains a single seamless manifold
        t_plane0 = time.perf_counter()
        rem_u = pocket_in_global
        del pocket_in_global
        u_strips: list[m3d.Manifold] = []
        for idx_i in i_cuts[1:-1]:
            rem_u, lo_strip = rem_u.split_by_plane(n_u.tolist(), float(us[idx_i] + off_u0))
            u_strips.append(lo_strip)
        u_strips.append(rem_u)
        del rem_u
        _add_timing("tile_plane_splitting", time.perf_counter() - t_plane0)

        total_tiles = ntx * nty
        done_tiles = 0
        for tx_idx, strip_mf in enumerate(u_strips):
            if strip_mf.is_empty():
                done_tiles += nty
                continue
            t_vp0 = time.perf_counter()
            rem_v = strip_mf
            v_tiles: list[m3d.Manifold] = []
            for idx_j in j_cuts[1:-1]:
                rem_v, lo_tile = rem_v.split_by_plane(n_v.tolist(), float(vs[idx_j] + off_v0))
                v_tiles.append(lo_tile)
            v_tiles.append(rem_v)
            del rem_v, strip_mf
            _add_timing("tile_plane_splitting", time.perf_counter() - t_vp0)

            i0, i1 = i_cuts[tx_idx], i_cuts[tx_idx + 1]
            for ty_idx, tile_mf in enumerate(v_tiles):
                _check_runtime_budget(f"tile_{done_tiles + 1}_{total_tiles}")
                j0, j1 = j_cuts[ty_idx], j_cuts[ty_idx + 1]
                q_color = (tx_idx % 2) * 2 + (ty_idx % 2)
                t_tile0 = time.perf_counter()
                if not tile_mf.is_empty() and float(tile_mf.volume()) > 1e-6:
                    crv_s = carve_cells[j0:j1, i0:i1]
                    if not np.any(crv_s):
                        core_ret_buckets.append(tile_mf)
                    else:
                        ug_a, vg_a, do_a, dpb_a, dsb_a, crv_a, b_a, t_a = _pad_tile_with_apron(
                            u_grid[j0 : j1 + 1, i0 : i1 + 1],
                            v_grid[j0 : j1 + 1, i0 : i1 + 1],
                            d_outer_f[j0 : j1 + 1, i0 : i1 + 1],
                            d_pbot_global[j0 : j1 + 1, i0 : i1 + 1],
                            d_surf_bot_g[j0 : j1 + 1, i0 : i1 + 1],
                            crv_s,
                            b_cell[j0:j1, i0:i1],
                            t_cell_work[j0:j1, i0:i1],
                        )
                        pieces_tile, core_ret_t = _split_pocket_canonically_world(
                            tile_mf,
                            ug_a,
                            vg_a,
                            do_a,
                            dpb_a,
                            dsb_a,
                            crv_a,
                            b_a,
                            t_a,
                            param.local_to_world_4x4,
                            build_cutter_fn=_build_world_cutter_sub,
                            fallback_cutter_fns=fallback_cutter_subs,
                            overshoot=overshoot,
                            collapse_single_tier=False,
                            force_two_tier_labels=has_global_two_layer,
                            intra_tile_align_audit_out=intra_tile_tier_align_audit,
                        )
                        for f_idx, tdict in pieces_tile.items():
                            for ttag, pmf in tdict.items():
                                tiled_buckets[(int(f_idx), str(ttag), q_color)].append(pmf)
                                bb_p = _safe_bbox(pmf)
                                if bb_p is not None:
                                    tiled_sub_aabbs[(int(f_idx), str(ttag), q_color)].append(bb_p)
                        if not core_ret_t.is_empty() and float(core_ret_t.volume()) > 1e-7:
                            core_ret_buckets.append(core_ret_t)
                        del pieces_tile, core_ret_t
                _add_timing("per_tile_csg_split", time.perf_counter() - t_tile0)
                del tile_mf
                done_tiles += 1
                _write_checkpoint(f"tile_partitioning", done_tiles, total_tiles)
                if memory_guard is not None and (done_tiles % 4 == 0 or done_tiles == total_tiles):
                    memory_guard.check_memory(f"region_{region.name}_tile_{done_tiles}_{total_tiles}", mode="final")
                if progress_cb is not None:
                    pct_p = 60 + int(22 * done_tiles / max(total_tiles, 1))
                    progress_cb(pct_p, f"Partizione tiled '{region.name}': {done_tiles}/{total_tiles} blocchi...")
                if done_tiles % 4 == 0:
                    gc.collect()
        del u_strips

        t_comp0 = time.perf_counter()
        if core_ret_buckets:
            next_core_world = _balanced_union_manifolds([next_core_world, *core_ret_buckets])
            core_world_tm = manifold_to_trimesh(next_core_world)
        del core_ret_buckets

        # Combine strictly non-touching 4-color checkerboard tiles via Manifold.compose (zero boolean, zero reload drift)
        by_fil_tier_quads: dict[int, dict[str, dict[int, m3d.Manifold]]] = defaultdict(lambda: defaultdict(dict))
        by_fil_tier_quad_aabbs: dict[int, dict[str, dict[int, list[tuple[float, ...]]]]] = defaultdict(lambda: defaultdict(dict))
        by_fil_tier_quad_constituents: dict[tuple[int, str, int], list[tuple[m3d.Manifold, tuple[float, ...] | None]]] = {}
        for (f_idx, ttag, q_color), plist in sorted(tiled_buckets.items()):
            valid_pairs = [
                (m, tiled_sub_aabbs[(f_idx, ttag, q_color)][idx_m] if idx_m < len(tiled_sub_aabbs[(f_idx, ttag, q_color)]) else _safe_bbox(m))
                for idx_m, m in enumerate(plist)
                if not m.is_empty() and float(m.volume()) > 1e-6
            ]
            if not valid_pairs:
                continue
            valid_plist = [m for m, _ in valid_pairs]
            umf = m3d.Manifold.compose(valid_plist) if len(valid_plist) > 1 else valid_plist[0]
            if not umf.is_empty() and float(umf.volume()) > 1e-6:
                norm_tag = "top" if ttag in {"top", ""} else "bot"
                by_fil_tier_quads[int(f_idx)][norm_tag][int(q_color)] = umf
                by_fil_tier_quad_aabbs[int(f_idx)][norm_tag][int(q_color)] = [bb for _, bb in valid_pairs if bb is not None]
                by_fil_tier_quad_constituents[(int(f_idx), norm_tag, int(q_color))] = valid_pairs
        del tiled_buckets, tiled_sub_aabbs

        uncompose_buckets, compose_unmerged_audit = _resolve_compose_scaling_artifacts(
            by_fil_tier_quad_constituents,
            by_fil_tier_quads,
        )

        def _append_bucket_export_pieces(
            export_list_out: list[tuple[str, m3d.Manifold]],
            f_idx_k: int,
            norm_tag_k: str,
            q_k: int,
            mf_k: m3d.Manifold,
            base_tag: str,
        ) -> None:
            bkey = (int(f_idx_k), str(norm_tag_k), int(q_k))
            if bkey in uncompose_buckets:
                for idx_t, (m_i, bb_i) in enumerate(by_fil_tier_quad_constituents[bkey]):
                    t_piece_tag = f"{base_tag}_t{idx_t}" if base_tag else f"q{q_k}_t{idx_t}"
                    export_list_out.append((t_piece_tag, m_i))
                    if bb_i is not None:
                        region_piece_sub_aabbs[(f_idx_k, t_piece_tag)] = [bb_i]
            else:
                export_list_out.append((base_tag, mf_k))
                region_piece_sub_aabbs[(f_idx_k, base_tag)] = list(by_fil_tier_quad_aabbs[f_idx_k][norm_tag_k].get(q_k, []))

        for f_idx, tdict in sorted(by_fil_tier_quads.items()):
            top_quads = sorted(tdict.get("top", {}).items())
            bot_quads = sorted(tdict.get("bot", {}).items())
            export_list: list[tuple[str, m3d.Manifold]] = []
            if top_quads and bot_quads:
                for q, mf in top_quads:
                    _append_bucket_export_pieces(export_list, f_idx, "top", q, mf, f"top_q{q}")
                for q, mf in bot_quads:
                    _append_bucket_export_pieces(export_list, f_idx, "bot", q, mf, f"bot_q{q}")
            else:
                only_tag = "top" if top_quads else "bot"
                only_quads = top_quads or bot_quads
                if len(only_quads) == 1:
                    q0_k, q0_mf = only_quads[0]
                    _append_bucket_export_pieces(export_list, f_idx, only_tag, q0_k, q0_mf, "")
                else:
                    for q, mf in only_quads:
                        _append_bucket_export_pieces(export_list, f_idx, only_tag, q, mf, f"q{q}")
            material_world_export_pieces[f_idx] = export_list
            all_q_mfs = [pmf for _, pmf in export_list]
            material_world_mfs[f_idx] = (
                m3d.Manifold.compose(all_q_mfs) if len(all_q_mfs) > 1 else all_q_mfs[0]
            )
        del by_fil_tier_quad_constituents, uncompose_buckets
        gc.collect()
        _add_timing("compose_and_core_return", time.perf_counter() - t_comp0)

        # Global final residual core wall verification across full Core
        res_wall_stats, res_wall_failures = verify_residual_wall_thickness(
            next_core_world,
            None,
            u_grid,
            v_grid,
            d_outer_g,
            wall_perp_g,
            ncos_g,
            paint_cells,
            min_wall,
            "+Z",
            core_world_mesh=core_world_tm,
            local_to_world_4x4=param.local_to_world_4x4,
            world_to_local_4x4=param.world_to_local_4x4,
        )

    # Strict geometric equivalence & volume-preserving cleanup for coplanar phantom edge tetrahedra vs next_core_world
    t_ph0 = time.perf_counter()
    core_bb_loc = _safe_bbox(next_core_world)
    if core_bb_loc is not None:
        for f_idx, exp_list in list(material_world_export_pieces.items()):
            cleaned_list: list[tuple[str, m3d.Manifold]] = []
            changed = False
            for ttag, pmf in exp_list:
                if not pmf.is_empty() and not _aabbs_disjoint(core_bb_loc, _safe_bbox(pmf)):
                    ov_c = next_core_world ^ pmf
                    if (
                        ov_c.status() == m3d.Error.NoError
                        and not ov_c.is_empty()
                        and float(ov_c.volume()) > 5e-4
                    ):
                        ov_before = float(ov_c.volume())
                        pmf_clean = pmf - next_core_world
                        vol_delta_c = (
                            abs(float(pmf.volume()) - float(pmf_clean.volume()))
                            if (pmf_clean.status() == m3d.Error.NoError and not pmf_clean.is_empty())
                            else float("inf")
                        )
                        drift_c = (
                            _manifold_mesh64_reload_drift_mm3(pmf_clean)
                            if (pmf_clean.status() == m3d.Error.NoError and not pmf_clean.is_empty())
                            else float("inf")
                        )
                        shape_ok, shape_sd, shape_bb, shape_reason = (
                            _verify_manifold_geometric_equivalence(pmf, pmf_clean)
                            if (pmf_clean.status() == m3d.Error.NoError and not pmf_clean.is_empty())
                            else (False, float("inf"), float("inf"), "empty_or_invalid_after_sub")
                        )
                        ov_after_v: float | None = None
                        applied = False
                        reason = shape_reason
                        if shape_ok and vol_delta_c <= 1e-4 and drift_c <= 1e-4:
                            ov_after = next_core_world ^ pmf_clean
                            if ov_after.status() == m3d.Error.NoError:
                                ov_after_v = float(ov_after.volume()) if not ov_after.is_empty() else 0.0
                                if abs(ov_after_v) <= 1e-4:
                                    pmf = pmf_clean
                                    changed = True
                                    applied = True
                                    reason = "ok_shape_equiv_cleaned"
                                else:
                                    reason = f"overlap_remained:{ov_after_v:.6g}"
                            else:
                                reason = f"ov_after_status:{ov_after.status()}"
                        phantom_cleanup_audit.append({
                            "filament_idx": int(f_idx),
                            "part_tag": str(ttag),
                            "overlap_before_mm3": ov_before,
                            "overlap_after_mm3": ov_after_v,
                            "vol_delta_mm3": vol_delta_c if np.isfinite(vol_delta_c) else None,
                            "reload_drift_mm3": drift_c if np.isfinite(drift_c) else None,
                            "shape_equiv_ok": bool(shape_ok),
                            "shape_sym_diff_mm3": shape_sd if np.isfinite(shape_sd) else None,
                            "shape_bbox_disp_mm": shape_bb if np.isfinite(shape_bb) else None,
                            "applied": applied,
                            "reason": reason,
                        })
                cleaned_list.append((ttag, pmf))
            if changed:
                material_world_export_pieces[f_idx] = cleaned_list
                rem_mfs = [m for _, m in cleaned_list if not m.is_empty()]
                if len(rem_mfs) == 1:
                    material_world_mfs[f_idx] = rem_mfs[0]
                elif rem_mfs:
                    material_world_mfs[f_idx] = (
                        m3d.Manifold.compose(rem_mfs) if use_tiled_streaming else _balanced_union_manifolds(rem_mfs)
                    )
    _add_timing("phantom_cleanup", time.perf_counter() - t_ph0)

    if memory_guard is not None:
        memory_guard.check_memory(f"region_{region.name}_pre_postclamp", mode="final")

    # Build lightweight local views ONLY on the final converged result for post-clamp optics
    t_pc0 = time.perf_counter()
    if len(core_world_tm.vertices) > 0:
        core_local_tm = trimesh.Trimesh(
            vertices=trimesh.transformations.transform_points(core_world_tm.vertices, param.world_to_local_4x4),
            faces=core_world_tm.faces,
            process=False,
        )
    else:
        core_local_tm = trimesh.Trimesh()
    mat_local_tms = {
        fi: manifold_to_trimesh(mf.transform(w2l_3x4)) for fi, mf in material_world_mfs.items()
    }
    post_clamp_sim_nodal, post_clamp_optics = reconstruct_post_clamp_optics(
        core_local_tm,
        mat_local_tms,
        filaments,
        target_nodal,
        u_grid,
        v_grid,
        d_outer_g,
        ncos_g,
        valid_nodes & sel_hit_nodes,
        paint_cells,
        prot_nodes,
        direct_fb_cells,
        unpaintable_thin_cells,
        "+Z" if ray_mode_used == "+Z" else "cylindrical_radial",
        optical_model=eff_model,
        roi_mask_cells=roi_cell if roi_defined else None,
        roi_defined=roi_defined,
        pre_clamp_sim_cell=sim_cell,
        intended_core_mask=intended_core_cells,
    ) if ray_mode_used == "+Z" else (
        np.clip(np.pad(sim_cell, ((0, 1), (0, 1), (0, 0)), mode="edge"), 0.0, 1.0),
        {
            "optical_fidelity_source": "PRE_CLAMP_SIMULATED_UNVERIFIED_RADIAL",
            "solid_optical_verified": False,
            "calibration_source": "simulated_literature_prior_not_measured",
            "global_valid_surface": evaluate_image_metrics(
                np.where(paint_cells[..., None], target_cell, sim_cell),
                sim_cell,
            ),
            "post_clamp_cells": int(paint_cells.sum()),
        },
    )
    if ray_mode_used == "+Z" and isinstance(post_clamp_optics, dict):
        post_clamp_optics["solid_optical_verified"] = True
    _add_timing("post_clamp_optics", time.perf_counter() - t_pc0)

    sel_valid_cells_mask = (
        sel_hit_nodes[:-1, :-1] & sel_hit_nodes[:-1, 1:] & sel_hit_nodes[1:, :-1] & sel_hit_nodes[1:, 1:]
    )
    sel_valid_cells_count = int(np.sum(sel_valid_cells_mask))
    painted_cells_count = int(np.sum(paint_cells))
    unpaintable_cells_count = max(0, sel_valid_cells_count - painted_cells_count)
    painted_cov_pct = round(100.0 * painted_cells_count / max(sel_valid_cells_count, 1), 2)
    low_cov_warning = painted_cov_pct < 15.0

    reduced_effective_mask = reduced_cells_mask & paint_cells & (~excluded_cells_mask)
    total_excluded_mask = excluded_cells_mask | unpaintable_thin_cells
    reduced_xyz = _cell_centers_world_xyz(reduced_effective_mask)
    excluded_xyz = _cell_centers_world_xyz(total_excluded_mask)
    failed_xyz = [list(vc["world_xyz"]) for vc in list(res_wall_stats.get("violating_cells") or [])[:2000]]
    coverage_loss_pct = round(100.0 * max(0, initial_paint_cells - painted_cells_count) / max(initial_paint_cells, 1), 3)
    adaptive_wall_repair = {
        "iterations_run": iterations_run,
        "initial_violations": initial_violations,
        "final_violations": int(res_wall_stats.get("violations", 0)),
        "depth_reduced_cells_count": int(reduced_effective_mask.sum()),
        "excluded_cells_count": int(excluded_cells_mask.sum()),
        "initial_paint_cells": initial_paint_cells,
        "final_paint_cells": painted_cells_count,
        "coverage_loss_pct": coverage_loss_pct,
        "conservative_extra_margin_mm": round(extra_margin, 4),
        "reduced_cells_world_xyz": reduced_xyz,
        "excluded_cells_world_xyz": excluded_xyz,
        "failed_cells_world_xyz": failed_xyz,
    }

    del core_local_tm, core_world_tm, mat_local_tms, prior_world_mesh, rc_prior_world
    gc.collect()

    return {
        "region_name": region.name,
        "selected_face_ids": valid_fids,
        "ray_mode_used": ray_mode_used,
        "boolean_partition_strategy": cutter_strategy,
        "parameterization": param,
        "grid_info": grid_info,
        "next_core_world": next_core_world,
        "material_world_mfs": material_world_mfs,
        "material_world_export_pieces": material_world_export_pieces,
        "overlap_resolved_mm3": round(resolved_ov_vol, 4),
        "target_nodal": target_nodal,
        "post_clamp_sim_nodal": post_clamp_sim_nodal,
        "post_clamp_optics": post_clamp_optics,
        "res_wall_stats": res_wall_stats,
        "res_wall_failures": res_wall_failures,
        "adaptive_wall_repair": adaptive_wall_repair,
        "_wall_verify_ctx": {
            "u_grid": u_grid,
            "v_grid": v_grid,
            "d_outer_g": d_outer_g,
            "wall_perp_g": wall_perp_g,
            "ncos_g": ncos_g,
            "paint_cells": paint_cells,
            "ray_mode_used": ray_mode_used,
            "min_wall": min_wall,
            "local_to_world_4x4": param.local_to_world_4x4,
            "world_to_local_4x4": param.world_to_local_4x4,
            "cylinder_center_xz_mm": param.cylinder_center_xz_mm,
            "cylinder_radius_mm": param.cylinder_radius_mm,
        },
        "selected_valid_cells": sel_valid_cells_count,
        "paint_cells_count": painted_cells_count,
        "unpaintable_cells": unpaintable_cells_count,
        "painted_coverage_pct": painted_cov_pct,
        "low_coverage_warning": bool(low_cov_warning),
        "ambiguous_rays": int(amb_sel),
        "zero_carve_thin_wall_nodes": int(too_thin_nodes.sum()),
        "thin_wall_fallback_cells": int(direct_fb_cells.sum()) + int(total_excluded_mask.sum()),
        "thin_wall_excluded_cells": int(total_excluded_mask.sum()),
        "wall_thickness_median_mm": round(float(np.median(wall_perp_g[valid_nodes & sel_hit_nodes])), 3) if np.any(valid_nodes & sel_hit_nodes) else 0.0,
        "roi_summary": roi_summary,
        "smart_hybrid_stats": smart_hybrid_stats,
        "tiled_streaming_used": bool(use_tiled_streaming),
        "partitioning_mode": "tiled_partitioning_global_pocket" if use_tiled_streaming else "canonical_boolean_world",
        "phantom_cleanup_audit": phantom_cleanup_audit,
        "compose_unmerged_audit": compose_unmerged_audit,
        "intra_tile_tier_align_audit": intra_tile_tier_align_audit,
        "piece_sub_aabbs": region_piece_sub_aabbs,
    }


def apply_nondestructive_region_painting(
    original_mesh: trimesh.Trimesh,
    image: Image.Image,
    filaments: list[Filament],
    *,
    paint_mask: PaintableSurfaceMask | None = None,
    protected_mask: ProtectedGeometryMask | None = None,
    optical_model: str = "kubelka_munk",
    matching_mode: str = "smart_hybrid",
    layer_height_mm: float = 0.12,
    max_top_layers: int = 8,
    selective_dither_de: float = 3.5,
    allow_repair: bool = True,
    roi_regions: list[dict[str, object]] | None = None,
    roi_coord_space: str = "image",
    image_offset_xy: tuple[float, float] = (0.0, 0.0),
    image_scale: float = 1.0,
    image_rotation_deg: float = 0.0,
    smart_hybrid_config=None,
    orig_manifold: m3d.Manifold | None = None,
    progress_cb=None,
    cancel_cb=None,
    conservative_extra_margin_mm: float = 0.0,
) -> NonDestructiveResult:
    """Apply non-destructive painting strictly to user-selected mesh face IDs on any orientation/size."""
    pmask = paint_mask or PaintableSurfaceMask()
    if not pmask.selected_face_ids:
        raise GeometryGateError("PaintableSurfaceMask.selected_face_ids is empty; select a 3D face/region first.")
    reg = DecorRegionSpec(
        name="SelectedSurface_1",
        face_ids=list(pmask.selected_face_ids),
        image=image,
        offset_xy=image_offset_xy,
        scale=image_scale,
        rotation_deg=image_rotation_deg,
        fit_mode=pmask.image_fit_mode,
        crop_uv=pmask.image_crop_uv,
        projection_mode=pmask.projection_mode,
        min_normal_cos=pmask.min_normal_cos,
        roi_regions=list(roi_regions or []),
        roi_coord_space=roi_coord_space,
    )
    return apply_nondestructive_multi_region_painting(
        original_mesh,
        [reg],
        filaments,
        protected_mask=protected_mask,
        optical_model=optical_model,
        matching_mode=matching_mode,
        layer_height_mm=layer_height_mm,
        max_top_layers=max_top_layers,
        selective_dither_de=selective_dither_de,
        allow_repair=allow_repair,
        resolution_mm_per_px=pmask.resolution_mm_per_px,
        max_grid_cells=pmask.max_grid_cells,
        ram_budget_mb=pmask.ram_budget_mb,
        tile_size_cells=pmask.tile_size_cells,
        overlap_policy="reject",
        smart_hybrid_config=smart_hybrid_config,
        orig_manifold=orig_manifold,
        progress_cb=progress_cb,
        cancel_cb=cancel_cb,
        conservative_extra_margin_mm=conservative_extra_margin_mm,
    )


def apply_nondestructive_multi_region_painting(
    original_mesh: trimesh.Trimesh,
    regions: list[DecorRegionSpec],
    filaments: list[Filament],
    *,
    protected_mask: ProtectedGeometryMask | None = None,
    optical_model: str = "kubelka_munk",
    matching_mode: str = "smart_hybrid",
    layer_height_mm: float = 0.12,
    max_top_layers: int = 8,
    selective_dither_de: float = 3.5,
    allow_repair: bool = True,
    resolution_mm_per_px: float | None = None,
    max_grid_cells: int | None = None,
    ram_budget_mb: int = 2048,
    tile_size_cells: int = 64,
    overlap_policy: str = "reject",
    smart_hybrid_config=None,
    orig_manifold: m3d.Manifold | None = None,
    progress_cb=None,
    cancel_cb=None,
    raycaster: SharedMeshRaycaster | None = None,
    compute_backend: str = "gpu_auto",
    memory_guard=None,
    profiler=None,
    conservative_extra_margin_mm: float = 0.0,
    checkpoint_path: str | Path | None = None,
    max_runtime_s: float | None = None,
) -> NonDestructiveResult:
    """Apply 1..N independent artwork regions onto selected 3D mesh patches with explicit overlap handling."""
    from engine.optics.smart_hybrid import analyze_layer_cross_sections

    t0 = time.perf_counter()
    stage_timings_s: dict[str, float] = {}
    cp_path = Path(checkpoint_path) if checkpoint_path is not None else None
    active_regions = [r for r in regions if r.enabled]
    if not active_regions:
        raise GeometryGateError("Nessuna regione attiva selezionata per la decorazione 3D.")
    if overlap_policy not in {"reject", "priority"}:
        raise ValueError(f"Unsupported overlap_policy={overlap_policy!r}; expected 'reject' or 'priority'.")

    prot_mask = protected_mask or ProtectedGeometryMask()
    t_mbd0 = time.perf_counter()
    if profiler is not None:
        profiler.begin("manifold_build", backend="cpu")
    if orig_manifold is not None:
        orig_mf = orig_manifold
        snap = _mesh_topology_snapshot(original_mesh)
        pre_repair_audit = {
            "pre_repair": snap,
            "post_repair": snap,
            "repair_applied": False,
            "post_manifold_status": str(orig_mf.status()),
            "post_manifold_volume_mm3": float(orig_mf.volume()),
        }
    else:
        orig_mf, pre_repair_audit = trimesh_to_manifold_audited(original_mesh, allow_repair=allow_repair)
    if profiler is not None:
        profiler.end("manifold_build")
    stage_timings_s["manifold_build"] = round(time.perf_counter() - t_mbd0, 4)
    if memory_guard is not None:
        memory_guard.check_memory("after_manifold_build", mode="final")

    mesh_for_ray = manifold_to_trimesh(orig_mf) if not bool(pre_repair_audit["pre_repair"]["is_watertight"]) else original_mesh
    world_rc = raycaster or SharedMeshRaycaster(mesh_for_ray, default_chunk_size=1024)

    # Face-level overlap check before expensive CSG
    seen_faces: dict[int, str] = {}
    for reg in sorted(active_regions, key=lambda r: -int(r.priority)):
        for fid in reg.face_ids:
            if fid in seen_faces and overlap_policy == "reject":
                raise GeometryGateError(
                    f"Sovrapposizione facce tra '{seen_faces[fid]}' e '{reg.name}' (overlap_policy='reject')."
                )
            seen_faces.setdefault(fid, reg.name)

    ordered_regs = sorted(active_regions, key=lambda r: (-int(r.priority), r.name))
    region_caches: list[dict[str, object]] = [{} for _ in ordered_regs]

    def _run_regions_pass(strategy: str, *, enable_profiler: bool = False):
        reg_outputs: list[dict[str, object]] = []
        merged_mat_pieces: dict[int, list[m3d.Manifold]] = defaultdict(list)
        material_export_parts: list[tuple[str, m3d.Manifold, int]] = []
        part_sub_aabbs: dict[str, list[tuple[float, ...]]] = {}
        region_audit: list[dict[str, object]] = []
        all_res_wall_failures: list[str] = []
        cur_core_mf = orig_mf

        for idx_r, reg in enumerate(ordered_regs):
            if cancel_cb is not None and cancel_cb():
                raise RuntimeError("Operazione annullata cooperativamente.")
            if max_runtime_s is not None and (time.perf_counter() - t0) > float(max_runtime_s):
                raise TimeoutError(f"Budget temporale esplicito ({float(max_runtime_s):.1f}s) superato.")
            if profiler is not None and enable_profiler:
                profiler.begin(f"region_{reg.name}", backend=compute_backend)
            out_r = _compute_region_solids_world(
                orig_mesh=original_mesh,
                orig_mf=orig_mf,
                cur_core_mf=cur_core_mf,
                mesh_for_ray_world=mesh_for_ray,
                region=reg,
                filaments=filaments,
                protected_mask=prot_mask,
                optical_model=optical_model,
                matching_mode=matching_mode,
                layer_height_mm=layer_height_mm,
                max_top_layers=max_top_layers,
                selective_dither_de=selective_dither_de,
                resolution_mm_per_px=resolution_mm_per_px,
                max_grid_cells=max_grid_cells,
                ram_budget_mb=ram_budget_mb,
                tile_size_cells=tile_size_cells,
                overlap_policy=overlap_policy,
                has_prior_regions=(idx_r > 0),
                prior_wall_verify_ctxs=[
                    r["_wall_verify_ctx"] for r in reg_outputs if isinstance(r.get("_wall_verify_ctx"), dict)
                ],
                smart_hybrid_config=smart_hybrid_config,
                progress_cb=progress_cb,
                cancel_cb=cancel_cb,
                world_raycaster=world_rc,
                compute_backend=compute_backend,
                memory_guard=memory_guard,
                profiler=profiler if enable_profiler else None,
                conservative_extra_margin_mm=conservative_extra_margin_mm,
                cutter_strategy=strategy,
                checkpoint_path=cp_path,
                max_runtime_s=max_runtime_s,
                _immutable_cache=region_caches[idx_r],
                _t0_run=t0,
                stage_timings_s=stage_timings_s,
            )
            if profiler is not None and enable_profiler:
                profiler.end(f"region_{reg.name}", backend=compute_backend)
            reg_outputs.append(out_r)
            cur_core_mf = out_r["next_core_world"]  # type: ignore[assignment]

            mat_w: dict[int, m3d.Manifold] = out_r["material_world_mfs"]  # type: ignore[assignment]
            for f_idx, mf_w in mat_w.items():
                if not mf_w.is_empty() and float(mf_w.volume()) > 1e-6:
                    merged_mat_pieces[int(f_idx)].append(mf_w)

            raw_ep: dict[int, list[tuple[str, m3d.Manifold]]] = out_r.get("material_world_export_pieces") or {}  # type: ignore[assignment]
            piece_sub_map: dict[tuple[int, str], list[tuple[float, ...]]] = out_r.get("piece_sub_aabbs") or {}  # type: ignore[assignment]
            if raw_ep:
                for f_idx, tier_list in sorted(raw_ep.items()):
                    for tier_tag, piece_mf in tier_list:
                        if not piece_mf.is_empty() and float(piece_mf.volume()) > 1e-6:
                            if len(ordered_regs) == 1:
                                pname = f"Decor_F{int(f_idx)}_{tier_tag}" if tier_tag else f"Decor_F{int(f_idx)}"
                            else:
                                pname = (
                                    f"Decor_R{idx_r}_F{int(f_idx)}_{tier_tag}"
                                    if tier_tag
                                    else f"Decor_R{idx_r}_F{int(f_idx)}"
                                )
                            material_export_parts.append((pname, piece_mf, int(f_idx)))
                            subs = piece_sub_map.get((int(f_idx), str(tier_tag)))
                            if subs:
                                part_sub_aabbs[pname] = subs
            else:
                for f_idx, mf_w in sorted(mat_w.items()):
                    if not mf_w.is_empty() and float(mf_w.volume()) > 1e-6:
                        pname = f"Decor_F{int(f_idx)}" if len(ordered_regs) == 1 else f"Decor_R{idx_r}_F{int(f_idx)}"
                        material_export_parts.append((pname, mf_w, int(f_idx)))

            all_res_wall_failures.extend(list(out_r["res_wall_failures"]))  # type: ignore[arg-type]
            param: Any = out_r["parameterization"]
            g_pc = out_r["post_clamp_optics"]["global_valid_surface"]  # type: ignore[index]
            awr_r: dict[str, object] = dict(out_r["adaptive_wall_repair"])  # type: ignore[arg-type]
            awr_summary_r = {
                k: v
                for k, v in awr_r.items()
                if k not in {"reduced_cells_world_xyz", "excluded_cells_world_xyz", "failed_cells_world_xyz"}
            }
            region_audit.append({
                "region_name": str(out_r["region_name"]),
                "face_count": len(out_r["selected_face_ids"]),  # type: ignore[arg-type]
                "projection_mode": param.projection_mode,
                "ray_mode_used": str(out_r["ray_mode_used"]),
                "boolean_partition_strategy": str(out_r.get("boolean_partition_strategy", strategy)),
                "angular_span_deg": param.angular_span_deg,
                "span_uv_mm": [round(float(param.span_u_mm), 2), round(float(param.span_v_mm), 2)],
                "undecoratable_faces": len(param.undecoratable_face_ids),
                "grid_info": out_r["grid_info"],
                "selected_valid_cells": out_r["selected_valid_cells"],
                "paint_cells": out_r["paint_cells_count"],
                "unpaintable_cells": out_r["unpaintable_cells"],
                "painted_coverage_pct": out_r["painted_coverage_pct"],
                "coverage_metric_scope": "sampled_valid_grid_cells_not_exhaustive_triangles",
                "low_coverage_warning": out_r["low_coverage_warning"],
                "ambiguous_rays": out_r["ambiguous_rays"],
                "overlap_resolved_mm3": out_r["overlap_resolved_mm3"],
                "tiled_streaming_used": bool(out_r.get("tiled_streaming_used", False)),
                "partitioning_mode": str(out_r.get("partitioning_mode", "canonical_boolean_world")),
                "phantom_cleanup_audit": list(out_r.get("phantom_cleanup_audit") or []),
                "compose_unmerged_audit": list(out_r.get("compose_unmerged_audit") or []),
                "intra_tile_tier_align_audit": list(out_r.get("intra_tile_tier_align_audit") or []),
                "smart_hybrid_stats": dict(out_r.get("smart_hybrid_stats") or {}),
                "adaptive_wall_repair": awr_summary_r,
                "post_clamp_mean_delta_e_2000": round(float(g_pc["mean_delta_e_2000"]), 4),
                "post_clamp_ssim": round(float(g_pc["ssim"]), 4),
            })
            gc.collect()

        core_mf = cur_core_mf
        material_manifolds: dict[int, m3d.Manifold] = {}
        core_final_tm = manifold_to_trimesh(core_mf)
        meshes: dict[str, tuple[trimesh.Trimesh, int]] = {"StructuralCore_F0": (core_final_tm, 0)}
        used_fils = {0}
        for f_idx, plist in sorted(merged_mat_pieces.items()):
            mf_f = m3d.Manifold.batch_boolean(plist, m3d.OpType.Add) if len(plist) > 1 else plist[0]
            if not mf_f.is_empty() and float(mf_f.volume()) > 1e-6:
                material_manifolds[f_idx] = mf_f
                meshes[f"Decor_F{f_idx}"] = (manifold_to_trimesh(mf_f), f_idx)
                used_fils.add(f_idx)

        extra_failures = list(all_res_wall_failures)
        if len(reg_outputs) > 1:
            core_final_rc = SharedMeshRaycaster(core_final_tm, default_chunk_size=1024)
            for prev_idx, prev_out in enumerate(reg_outputs[:-1]):
                ctx = prev_out.get("_wall_verify_ctx")
                if not isinstance(ctx, dict):
                    continue
                prev_stats, prev_fails = _check_region_ctx_residual_wall(core_mf, core_final_tm, core_final_rc, ctx)
                if prev_fails:
                    extra_failures.extend(f"[Final multi-region core check '{prev_out['region_name']}'] {pf}" for pf in prev_fails)
                    prev_awr = prev_out.get("adaptive_wall_repair")
                    if isinstance(prev_awr, dict):
                        prev_awr["final_violations"] = int(prev_stats.get("violations", 0))
                        prev_awr["failed_cells_world_xyz"] = [
                            list(vc["world_xyz"]) for vc in list(prev_stats.get("violating_cells") or [])[:2000]
                        ]
                        if prev_idx < len(region_audit):
                            region_audit[prev_idx]["adaptive_wall_repair"] = {
                                k: v
                                for k, v in prev_awr.items()
                                if k not in {"reduced_cells_world_xyz", "excluded_cells_world_xyz", "failed_cells_world_xyz"}
                            }
            del core_final_rc

        t_unsel0 = time.perf_counter()
        all_selected = set().union(*(set(r["selected_face_ids"]) for r in reg_outputs))  # type: ignore[arg-type]
        unsel_ok, unsel_audit = _verify_unselected_faces_intact(
            original_mesh, orig_mf, core_mf, all_selected, core_tm=core_final_tm
        )
        stage_timings_s["unselected_faces_check"] = round(
            float(stage_timings_s.get("unselected_faces_check", 0.0)) + (time.perf_counter() - t_unsel0), 4
        )
        if not unsel_ok:
            extra_failures.append(f"Non-selected faces carved unexpectedly: {unsel_audit['carved_violations']} violations.")

        collision_audit = verify_nondestructive_complementary(
            orig_mf,
            core_mf,
            material_manifolds,
            protected_boxes=prot_mask.protected_boxes_min_max,
            residual_wall_failures=extra_failures,
            export_parts=material_export_parts,
            part_sub_aabbs=part_sub_aabbs or None,
            stage_timings_s=stage_timings_s,
        )
        collision_audit["unselected_faces_audit"] = unsel_audit
        return (
            reg_outputs,
            region_audit,
            core_mf,
            material_manifolds,
            material_export_parts,
            meshes,
            used_fils,
            extra_failures,
            unsel_ok,
            collision_audit,
        )

    strategies_tried: list[str] = ["s2pocket_bo_cutters"]
    pass0_res = _run_regions_pass("s2pocket_bo_cutters", enable_profiler=True)
    (
        reg_outputs,
        region_audit,
        core_mf,
        material_manifolds,
        material_export_parts,
        meshes,
        used_fils,
        extra_failures,
        unsel_ok,
        collision_audit,
    ) = pass0_res
    def _has_reload_drift(c_mf: m3d.Manifold, ep_list: list[tuple[str, m3d.Manifold, int]]) -> bool:
        for mf in [c_mf] + [pmf for _, pmf, _ in ep_list]:
            if not mf.is_empty() and _manifold_mesh64_reload_drift_mm3(mf) > 1e-4:
                return True
        return False

    def _strategy_audit_row(strat_name: str, res_tup: tuple[Any, ...], reload_drift_val: bool) -> dict[str, Any]:
        ca_s: dict[str, Any] = res_tup[9]
        return {
            "strategy": strat_name,
            "gate_passed": bool(ca_s.get("gate_passed", False)),
            "unsel_ok": bool(res_tup[8]),
            "reload_drift": bool(reload_drift_val),
            "max_material_material_overlap_mm3": ca_s.get("max_material_material_overlap_mm3"),
            "missing_from_orig_mm3": ca_s.get("missing_from_orig_mm3"),
            "excess_over_orig_mm3": ca_s.get("excess_over_orig_mm3"),
            "volume_delta_abs_mm3": ca_s.get("volume_delta_abs_mm3"),
            "gate_failures": list(ca_s.get("gate_failures") or []),
        }

    t_rd0 = time.perf_counter()
    pass0_drift = _has_reload_drift(core_mf, material_export_parts)
    per_strategy_audit: list[dict[str, Any]] = [
        _strategy_audit_row("s2pocket_bo_cutters", pass0_res, pass0_drift)
    ]
    all_planar_world = all(str(r.get("ray_mode_used", "+Z")) == "+Z" for r in reg_outputs)
    if ((not collision_audit["gate_passed"]) or pass0_drift) and (not extra_failures) and all_planar_world:
        for alt_strategy in ("stride2_world", "boundary_only", "boundary_only_alt_diag"):
            strategies_tried.append(alt_strategy)
            alt_res = _run_regions_pass(alt_strategy, enable_profiler=False)
            alt_drift = _has_reload_drift(alt_res[2], alt_res[4])
            per_strategy_audit.append(_strategy_audit_row(alt_strategy, alt_res, alt_drift))
            if alt_res[9]["gate_passed"] and alt_res[8] and not alt_drift:
                (
                    reg_outputs,
                    region_audit,
                    core_mf,
                    material_manifolds,
                    material_export_parts,
                    meshes,
                    used_fils,
                    extra_failures,
                    unsel_ok,
                    collision_audit,
                ) = alt_res
                break
    stage_timings_s["reload_drift_and_strategy_retry"] = round(time.perf_counter() - t_rd0, 4)
    collision_audit["boolean_partition_strategy"] = strategies_tried[-1] if collision_audit["gate_passed"] else strategies_tried[0]
    collision_audit["boolean_partition_attempts"] = list(strategies_tried)
    collision_audit["per_strategy_audit"] = per_strategy_audit
    collision_audit["compose_unmerged_audit"] = [
        item for r_a in region_audit for item in list(r_a.get("compose_unmerged_audit") or [])
    ]
    collision_audit["intra_tile_tier_align_audit"] = [
        item for r_a in region_audit for item in list(r_a.get("intra_tile_tier_align_audit") or [])
    ]

    # Layer Z cost in first region's Z-up frame (or original CAD Z)
    t_lc0 = time.perf_counter()
    slot_mfs_eval: dict[int, m3d.Manifold] = {}
    if not core_mf.is_empty():
        slot_mfs_eval[0] = core_mf
    for f_idx, mmf in material_manifolds.items():
        slot_mfs_eval[int(f_idx)] = mmf
    layer_cost_estimate = analyze_layer_cross_sections(slot_mfs_eval, layer_height_mm=layer_height_mm)
    stage_timings_s["layer_cross_sections"] = round(time.perf_counter() - t_lc0, 4)
    stage_timings_s["total_solve"] = round(time.perf_counter() - t0, 4)
    collision_audit["stage_timings_s"] = dict(stage_timings_s)

    primary = reg_outputs[0]
    p_metrics = primary["post_clamp_optics"]["global_valid_surface"]  # type: ignore[index]
    weighted_de = float(np.mean([r["post_clamp_mean_delta_e_2000"] for r in region_audit]))  # type: ignore[misc]
    weighted_ssim = float(np.mean([r["post_clamp_ssim"] for r in region_audit]))  # type: ignore[misc]
    metrics = {
        "mean_delta_e_2000": round(weighted_de, 4),
        "p95_delta_e_2000": round(float(p_metrics["p95_delta_e_2000"]), 4),
        "ssim": round(weighted_ssim, 4),
    }

    agg_reduced_xyz: list[list[float]] = []
    agg_excluded_xyz: list[list[float]] = []
    agg_failed_xyz: list[list[float]] = []
    for r in reg_outputs:
        awr = r.get("adaptive_wall_repair")
        if isinstance(awr, dict):
            agg_reduced_xyz.extend(list(awr.get("reduced_cells_world_xyz") or []))
            agg_excluded_xyz.extend(list(awr.get("excluded_cells_world_xyz") or []))
            agg_failed_xyz.extend(list(awr.get("failed_cells_world_xyz") or []))

    prim_res_wall = dict(primary["res_wall_stats"])  # type: ignore[arg-type]
    prim_res_wall_clean = {k: v for k, v in prim_res_wall.items() if k != "violating_cells"}
    if len(prim_res_wall.get("violating_cells") or []) > 0:
        prim_res_wall_clean["violating_cells_sample"] = list(prim_res_wall["violating_cells"])[:40]  # type: ignore[index]

    thickness_audit = {
        "valid_surface_cells": sum(int(r["paint_cells_count"]) for r in reg_outputs),  # type: ignore[misc]
        "ambiguous_rejected_rays": sum(int(r["ambiguous_rays"]) for r in reg_outputs),  # type: ignore[misc]
        "zero_carve_thin_wall_nodes": sum(int(r["zero_carve_thin_wall_nodes"]) for r in reg_outputs),  # type: ignore[misc]
        "thin_wall_fallback_cells": sum(int(r["thin_wall_fallback_cells"]) for r in reg_outputs),  # type: ignore[misc]
        "thin_wall_excluded_cells": sum(int(r["thin_wall_excluded_cells"]) for r in reg_outputs),  # type: ignore[misc]
        "fallback_mode": prot_mask.protect_low_thickness_fallback,
        "min_structural_wall_mm": float(prot_mask.min_structural_wall_mm),
        "wall_thickness_median_mm": primary["wall_thickness_median_mm"],
        "residual_core_wall": prim_res_wall_clean,
        "adaptive_wall_repair": {
            "iterations_run": max(int((r.get("adaptive_wall_repair") or {}).get("iterations_run", 1)) for r in reg_outputs),
            "initial_violations": sum(int((r.get("adaptive_wall_repair") or {}).get("initial_violations", 0)) for r in reg_outputs),
            "final_violations": sum(int((r.get("adaptive_wall_repair") or {}).get("final_violations", 0)) for r in reg_outputs),
            "depth_reduced_cells_count": sum(int((r.get("adaptive_wall_repair") or {}).get("depth_reduced_cells_count", 0)) for r in reg_outputs),
            "excluded_cells_count": sum(int((r.get("adaptive_wall_repair") or {}).get("excluded_cells_count", 0)) for r in reg_outputs),
            "initial_paint_cells": sum(int((r.get("adaptive_wall_repair") or {}).get("initial_paint_cells", 0)) for r in reg_outputs),
            "final_paint_cells": sum(int((r.get("adaptive_wall_repair") or {}).get("final_paint_cells", 0)) for r in reg_outputs),
            "coverage_loss_pct": round(
                100.0
                * max(
                    0,
                    sum(int((r.get("adaptive_wall_repair") or {}).get("initial_paint_cells", 0)) for r in reg_outputs)
                    - sum(int((r.get("adaptive_wall_repair") or {}).get("final_paint_cells", 0)) for r in reg_outputs),
                )
                / max(sum(int((r.get("adaptive_wall_repair") or {}).get("initial_paint_cells", 0)) for r in reg_outputs), 1),
                3,
            ),
            "conservative_extra_margin_mm": round(max(0.0, float(conservative_extra_margin_mm)), 4),
            "reduced_cells_world_xyz": agg_reduced_xyz[:2000],
            "excluded_cells_world_xyz": agg_excluded_xyz[:2000],
            "failed_cells_world_xyz": agg_failed_xyz[:2000],
        },
    }

    return NonDestructiveResult(
        original_manifold=orig_mf,
        core_manifold=core_mf,
        material_manifolds=material_manifolds,
        meshes=meshes,
        simulated_srgb=primary["post_clamp_sim_nodal"],  # type: ignore[arg-type]
        target_srgb=primary["target_nodal"],  # type: ignore[arg-type]
        metrics=metrics,
        collision_audit=collision_audit,
        thickness_audit=thickness_audit,
        used_filament_indices=sorted(used_fils),
        solve_time_s=round(time.perf_counter() - t0, 3),
        pre_repair_audit=pre_repair_audit,
        gate_passed=bool(collision_audit["gate_passed"]) and unsel_ok,
        gate_failures=list(collision_audit["gate_failures"]),
        post_clamp_optics={
            "optical_fidelity_source": str(primary["post_clamp_optics"].get("optical_fidelity_source", "POST_CLAMP_SOLID_EVALUATION")),  # type: ignore[union-attr]
            "solid_optical_verified": bool(primary["post_clamp_optics"].get("solid_optical_verified", True)),  # type: ignore[union-attr]
            "calibration_source": "simulated_literature_prior_not_measured",
            "primary_region": primary["post_clamp_optics"],
            "per_region": region_audit,
        },
        layer_cost_estimate=layer_cost_estimate,
        roi_summary=primary["roi_summary"],  # type: ignore[arg-type]
        smart_hybrid_stats=primary["smart_hybrid_stats"],  # type: ignore[arg-type]
        region_audit=region_audit,
        unselected_faces_intact=unsel_ok,
        material_export_parts=material_export_parts,
    )
