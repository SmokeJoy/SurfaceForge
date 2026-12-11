"""Direct 3D mesh surface picking, patch/brush/lasso selection, mesh identity & shared local UV sampling."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import hashlib
import math
from typing import Callable
import weakref

import numpy as np
from PIL import Image
import trimesh

from engine.geometry.raycast_accel import SharedMeshRaycaster


@dataclass
class RegionParameterization:
    """Local 3D reference frame and surface UV parameterization for a selected face patch."""

    face_ids: list[int]
    projection_mode: str  # "planar_local" | "cylindrical_local"
    origin_world_mm: np.ndarray
    u_axis_world: np.ndarray
    v_axis_world: np.ndarray
    n_axis_world: np.ndarray
    world_to_local_4x4: np.ndarray
    local_to_world_4x4: np.ndarray
    u_bounds_mm: tuple[float, float]
    v_bounds_mm: tuple[float, float]
    span_u_mm: float
    span_v_mm: float
    angular_span_deg: float
    cylinder_center_xz_mm: tuple[float, float] | None
    cylinder_radius_mm: float | None
    cylinder_axis_is_v: bool  # True if cylinder wraps around X (axis along local Y), False if axis along X
    vertex_uv: dict[int, tuple[float, float]]
    face_uv_centroids: dict[int, tuple[float, float]]
    distortion_per_face: dict[int, float]
    undecoratable_face_ids: list[int]


def compute_mesh_identity(mesh: trimesh.Trimesh) -> dict[str, object]:
    """Compute canonical SHA256 identity + geometry stats in bounded chunks (zero full-mesh copies)."""
    h = hashlib.sha256()
    chunk_rows = 65536
    if len(mesh.vertices) > 0:
        verts = np.asarray(mesh.vertices, dtype=np.float64)
        for s0 in range(0, len(verts), chunk_rows):
            v_q = np.ascontiguousarray(np.round(verts[s0 : s0 + chunk_rows], 6), dtype=np.float64)
            h.update(v_q.tobytes())
    if len(mesh.faces) > 0:
        faces = np.asarray(mesh.faces, dtype=np.int64)
        for s0 in range(0, len(faces), chunk_rows):
            f_q = np.ascontiguousarray(faces[s0 : s0 + chunk_rows], dtype=np.int64)
            h.update(f_q.tobytes())
    bmin, bmax = (mesh.bounds[0], mesh.bounds[1]) if len(mesh.vertices) > 0 else (np.zeros(3), np.zeros(3))
    ext = bmax - bmin
    return {
        "mesh_sha256": h.hexdigest(),
        "vertex_count": int(len(mesh.vertices)),
        "face_count": int(len(mesh.faces)),
        "bounds_min_mm": [round(float(x), 4) for x in bmin],
        "bounds_max_mm": [round(float(x), 4) for x in bmax],
        "extents_mm": [round(float(x), 4) for x in ext],
    }


def validate_selection_for_mesh(
    mesh: trimesh.Trimesh,
    face_ids: list[int],
    expected_sha256: str = "",
) -> tuple[bool, str, list[int]]:
    """Validate stored face IDs against current mesh hash and topology bounds."""
    ident = compute_mesh_identity(mesh)
    if expected_sha256 and str(expected_sha256) != str(ident["mesh_sha256"]):
        return False, (
            f"Mesh modificata/sostituita: hash attesa {expected_sha256[:12]} != corrente {str(ident['mesh_sha256'])[:12]}. "
            "Selezionare nuovamente la superficie."
        ), []
    n_faces = int(len(mesh.faces))
    if n_faces == 0:
        return False, "La mesh corrente non contiene triangoli.", []
    valid = sorted({int(fid) for fid in face_ids if isinstance(fid, (int, np.integer)) and 0 <= int(fid) < n_faces})
    if not valid:
        return False, "Nessun triangolo valido selezionato sulla mesh.", []
    return True, "Selezione valida sulla mesh corrente.", valid


class MeshSelectionIndex:
    """Compact CSR face adjacency + shared BVH raycaster for dense 1M+ triangle meshes."""

    def __init__(self, mesh: trimesh.Trimesh) -> None:
        self.mesh = mesh
        self.n_faces = int(len(mesh.faces))
        self.raycaster = SharedMeshRaycaster(mesh, default_chunk_size=1024)
        self._indptr: np.ndarray | None = None
        self._indices: np.ndarray | None = None

    def ensure_csr(self) -> tuple[np.ndarray, np.ndarray]:
        if self._indptr is not None and self._indices is not None:
            return self._indptr, self._indices
        if self.n_faces == 0:
            self._indptr = np.zeros(1, dtype=np.int32)
            self._indices = np.zeros(0, dtype=np.int32)
            return self._indptr, self._indices

        faces = np.asarray(self.mesh.faces, dtype=np.int64)
        n_v = max(1, int(len(self.mesh.vertices)))
        stride = n_v + 1

        e01_min = np.minimum(faces[:, 0], faces[:, 1])
        e01_max = np.maximum(faces[:, 0], faces[:, 1])
        e12_min = np.minimum(faces[:, 1], faces[:, 2])
        e12_max = np.maximum(faces[:, 1], faces[:, 2])
        e20_min = np.minimum(faces[:, 2], faces[:, 0])
        e20_max = np.maximum(faces[:, 2], faces[:, 0])

        keys = np.concatenate([
            e01_min * stride + e01_max,
            e12_min * stride + e12_max,
            e20_min * stride + e20_max,
        ])
        fids = np.tile(np.arange(self.n_faces, dtype=np.int32), 3)
        del e01_min, e01_max, e12_min, e12_max, e20_min, e20_max

        order = np.argsort(keys, kind="quicksort")
        ks = keys[order]
        fs = fids[order]
        del keys, fids, order

        same = (ks[:-1] == ks[1:]) & (fs[:-1] != fs[1:])
        del ks
        if not np.any(same):
            self._indptr = np.zeros(self.n_faces + 1, dtype=np.int32)
            self._indices = np.zeros(0, dtype=np.int32)
            return self._indptr, self._indices

        fa = fs[:-1][same]
        fb = fs[1:][same]
        del fs, same

        src = np.concatenate([fa, fb])
        dst = np.concatenate([fb, fa])
        del fa, fb

        deg = np.bincount(src, minlength=self.n_faces).astype(np.int32)
        indptr = np.empty(self.n_faces + 1, dtype=np.int32)
        indptr[0] = 0
        np.cumsum(deg, out=indptr[1:])
        del deg
        s_ord = np.argsort(src, kind="quicksort")
        indices = np.ascontiguousarray(dst[s_ord], dtype=np.int32)
        del src, dst, s_ord

        self._indptr = indptr
        self._indices = indices
        return indptr, indices


_SELECTION_INDEX_CACHE: weakref.WeakKeyDictionary[trimesh.Trimesh, MeshSelectionIndex] = weakref.WeakKeyDictionary()


def get_mesh_selection_index(mesh: trimesh.Trimesh) -> MeshSelectionIndex:
    """Return cached MeshSelectionIndex (CSR adjacency + shared BVH) for mesh."""
    idx = _SELECTION_INDEX_CACHE.get(mesh)
    if idx is None or idx.n_faces != len(mesh.faces):
        idx = MeshSelectionIndex(mesh)
        try:
            _SELECTION_INDEX_CACHE[mesh] = idx
        except TypeError:
            pass
    return idx


def clear_mesh_selection_index_cache(mesh: trimesh.Trimesh | None = None) -> int:
    """Release cached CSR face-adjacency & BVH entries for a mesh (or all meshes); returns cleared count."""
    removed = 0
    if mesh is not None:
        idx = _SELECTION_INDEX_CACHE.pop(mesh, None)
        if idx is not None:
            idx.raycaster.release_bvh()
            removed = 1
        return removed
    for m_k, idx in list(_SELECTION_INDEX_CACHE.items()):
        try:
            idx.raycaster.release_bvh()
        except Exception:
            pass
        _SELECTION_INDEX_CACHE.pop(m_k, None)
        removed += 1
    return removed


def encode_face_ids_rle(face_ids: list[int] | np.ndarray) -> list[list[int]]:
    """Compress sorted unique triangle IDs into [[start, length], ...] RLE spans for lightweight project/undo I/O."""
    if len(face_ids) == 0:
        return []
    arr = np.unique(np.asarray(face_ids, dtype=np.int64))
    if len(arr) == 0:
        return []
    diffs = np.diff(arr)
    breaks = np.where(diffs != 1)[0]
    starts = np.concatenate([[0], breaks + 1])
    ends = np.concatenate([breaks, [len(arr) - 1]])
    return [[int(arr[s]), int(arr[e] - arr[s] + 1)] for s, e in zip(starts, ends)]


def decode_face_ids_rle(runs: list[list[int]] | list[tuple[int, int]]) -> list[int]:
    """Expand [[start, length], ...] RLE spans back to sorted face ID list."""
    if not runs:
        return []
    parts = [np.arange(int(s), int(s) + int(ln), dtype=np.int64) for s, ln in runs if int(ln) > 0]
    if not parts:
        return []
    return np.concatenate(parts).tolist()


def pick_visible_face(
    mesh: trimesh.Trimesh,
    ray_origin: np.ndarray,
    ray_dir: np.ndarray,
    *,
    facing_cos_tol: float = 1e-6,
    raycaster: SharedMeshRaycaster | None = None,
) -> tuple[int | None, np.ndarray | None]:
    """Raycast against solid triangles and return the closest visible front-facing (face_id, hit_point)."""
    if len(mesh.faces) == 0:
        return None, None
    orig = np.asarray(ray_origin, dtype=np.float64).reshape(1, 3)
    d = np.asarray(ray_dir, dtype=np.float64).reshape(3)
    dn = float(np.linalg.norm(d))
    if dn <= 1e-12:
        return None, None
    d = (d / dn).reshape(1, 3)

    rc = raycaster or get_mesh_selection_index(mesh).raycaster
    locs, _, tri_ids = rc.intersects_location_chunked(orig, d, multiple_hits=True)
    if len(tri_ids) == 0:
        return None, None

    t_vals = np.einsum("ij,j->i", locs - orig[0], d[0])
    valid_t = t_vals > 1e-6
    if not np.any(valid_t):
        return None, None

    locs = locs[valid_t]
    tri_ids = tri_ids[valid_t]
    t_vals = t_vals[valid_t]

    order = np.argsort(t_vals)
    closest_tid = int(tri_ids[order[0]])
    closest_pt = np.asarray(locs[order[0]], dtype=np.float64)
    # Closest hit first ensures occlusion; verify front-facing relative to camera ray
    n_closest = np.asarray(mesh.face_normals[closest_tid], dtype=np.float64)
    if float(np.dot(n_closest, -d[0])) <= facing_cos_tol:
        return None, None
    return closest_tid, closest_pt


def grow_contiguous_patch(
    mesh: trimesh.Trimesh,
    seed_face_id: int,
    *,
    angle_threshold_deg: float = 35.0,
    max_seed_normal_angle_deg: float = 85.0,
    selection_index: MeshSelectionIndex | None = None,
) -> list[int]:
    """Expand contiguous surface patch via compact CSR topology & dihedral continuity without wrapping to rear."""
    n_faces = int(len(mesh.faces))
    if not (0 <= seed_face_id < n_faces):
        return []
    normals = np.asarray(mesh.face_normals, dtype=np.float64)
    seed_n = normals[seed_face_id]
    cos_step = float(math.cos(math.radians(max(0.5, min(179.0, angle_threshold_deg)))))
    cos_seed = float(math.cos(math.radians(max(1.0, min(179.0, max_seed_normal_angle_deg)))))

    idx = selection_index or get_mesh_selection_index(mesh)
    indptr, indices = idx.ensure_csr()
    visited = np.zeros(n_faces, dtype=bool)
    visited[int(seed_face_id)] = True
    q: deque[int] = deque([int(seed_face_id)])
    out: list[int] = [int(seed_face_id)]
    while q:
        cur = q.popleft()
        cur_n = normals[cur]
        s0, s1 = int(indptr[cur]), int(indptr[cur + 1])
        for nb in indices[s0:s1].tolist():
            if visited[nb]:
                continue
            nb_n = normals[nb]
            if float(np.dot(cur_n, nb_n)) >= cos_step and float(np.dot(seed_n, nb_n)) >= cos_seed:
                visited[nb] = True
                q.append(nb)
                out.append(nb)
    out.sort()
    return out


def select_connected_body(
    mesh: trimesh.Trimesh,
    seed_face_id: int,
    *,
    selection_index: MeshSelectionIndex | None = None,
) -> list[int]:
    """Select all triangles topologically connected to seed_face_id using compact CSR BFS."""
    n_faces = int(len(mesh.faces))
    if not (0 <= seed_face_id < n_faces):
        return []
    idx = selection_index or get_mesh_selection_index(mesh)
    indptr, indices = idx.ensure_csr()
    visited = np.zeros(n_faces, dtype=bool)
    visited[int(seed_face_id)] = True
    q: deque[int] = deque([int(seed_face_id)])
    out: list[int] = [int(seed_face_id)]
    while q:
        cur = q.popleft()
        s0, s1 = int(indptr[cur]), int(indptr[cur + 1])
        for nb in indices[s0:s1].tolist():
            if not visited[nb]:
                visited[nb] = True
                q.append(nb)
                out.append(nb)
    out.sort()
    return out


def select_faces_by_axis(
    mesh: trimesh.Trimesh,
    axis_mode: str,
    min_normal_cos: float = 0.25,
    *,
    compute_backend: str = "gpu_auto",
) -> list[int]:
    """Optional axis shortcut returning face IDs whose outward normal aligns with axis_mode (GPU-accelerated >=250k tris)."""
    axis_map = {
        "+X": np.array([1.0, 0.0, 0.0]),
        "-X": np.array([-1.0, 0.0, 0.0]),
        "+Y": np.array([0.0, 1.0, 0.0]),
        "-Y": np.array([0.0, -1.0, 0.0]),
        "+Z": np.array([0.0, 0.0, 1.0]),
        "-Z": np.array([0.0, 0.0, -1.0]),
    }
    ax = axis_map.get(str(axis_mode).upper())
    if ax is None or len(mesh.faces) == 0:
        return []
    if len(mesh.faces) >= 250_000 and str(compute_backend).lower() in {"gpu_auto", "gpu_force", "gpu", "gpu_opengl_compute"}:
        from engine.compute.gpu_backend import gpu_compute_face_normals_and_areas

        _, _, dots, _, _ = gpu_compute_face_normals_and_areas(
            mesh.vertices,
            mesh.faces,
            axis_dir=ax,
            requested_backend=compute_backend,
        )
        assert dots is not None
        return np.where(dots >= float(min_normal_cos))[0].astype(np.int64).tolist()
    dots = np.asarray(mesh.face_normals, dtype=np.float64) @ ax
    return np.where(dots >= float(min_normal_cos))[0].astype(np.int64).tolist()


def _are_faces_visible_from_origin(
    mesh: trimesh.Trimesh,
    candidate_face_ids: np.ndarray,
    cam_origin: np.ndarray,
    *,
    raycaster: SharedMeshRaycaster | None = None,
) -> np.ndarray:
    """Confirm each candidate triangle's centroid is directly visible from cam_origin in bounded chunks."""
    if len(candidate_face_ids) == 0:
        return np.zeros(0, dtype=bool)
    centroids = np.asarray(mesh.triangles_center[candidate_face_ids], dtype=np.float64)
    cam = np.asarray(cam_origin, dtype=np.float64).reshape(1, 3)
    vecs = centroids - cam
    dists = np.linalg.norm(vecs, axis=1)
    valid_d = dists > 1e-8
    dirs = np.zeros_like(vecs)
    dirs[valid_d] = vecs[valid_d] / dists[valid_d, None]

    origins = np.broadcast_to(cam, dirs.shape)
    rc = raycaster or get_mesh_selection_index(mesh).raycaster
    locs, rids, tri_ids = rc.intersects_location_chunked(origins, dirs, multiple_hits=False, chunk_size=2048)
    visible = np.zeros(len(candidate_face_ids), dtype=bool)
    if len(rids) == 0:
        return visible
    direct_hit = tri_ids == candidate_face_ids[rids]
    visible[rids[direct_hit]] = True
    tie_mask = (~direct_hit) & (np.abs(np.linalg.norm(locs - cam[0], axis=1) - dists[rids]) <= 1e-2)
    visible[rids[tie_mask]] = True
    return visible


def brush_select_faces(
    mesh: trimesh.Trimesh,
    ray_origin: np.ndarray,
    ray_dir: np.ndarray,
    radius_mm: float,
    existing_face_ids: list[int],
    *,
    mode: str = "add",
) -> list[int]:
    """Select or deselect visible, front-facing faces inside a 3D brush sphere around ray hit."""
    tid, hit_pt = pick_visible_face(mesh, ray_origin, ray_dir)
    cur = set(int(f) for f in existing_face_ids)
    if tid is None or hit_pt is None:
        return sorted(cur)

    cam = np.asarray(ray_origin, dtype=np.float64).reshape(3)
    centers = np.asarray(mesh.triangles_center, dtype=np.float64)
    normals = np.asarray(mesh.face_normals, dtype=np.float64)
    to_cam = cam[None, :] - centers
    to_cam_norm = np.linalg.norm(to_cam, axis=1, keepdims=True)
    front_facing = (np.sum(normals * to_cam, axis=1) / np.maximum(to_cam_norm[:, 0], 1e-9)) > 1e-4

    in_radius = np.linalg.norm(centers - hit_pt[None, :], axis=1) <= max(0.5, float(radius_mm))
    cand_ids = np.where(front_facing & in_radius)[0]
    if len(cand_ids) == 0:
        cand_ids = np.array([tid], dtype=np.int64)
    vis = _are_faces_visible_from_origin(mesh, cand_ids, cam)
    picked = {int(fid) for fid, ok in zip(cand_ids, vis) if ok}
    picked.add(int(tid))

    if mode == "remove":
        cur -= picked
    else:
        cur |= picked
    return sorted(cur)


def _points_in_polygon_2d(pts: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """Vectorized ray-casting point-in-polygon check for (N, 2) points and (M, 2) polygon."""
    if len(pts) == 0 or len(poly) < 3:
        return np.zeros(len(pts), dtype=bool)
    px = pts[:, 0]
    py = pts[:, 1]
    inside = np.zeros(len(pts), dtype=bool)
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = float(poly[i, 0]), float(poly[i, 1])
        xj, yj = float(poly[j, 0]), float(poly[j, 1])
        cond = ((yi > py) != (yj > py)) & (px < (xj - xi) * (py - yi) / ((yj - yi) if abs(yj - yi) > 1e-12 else 1e-12) + xi)
        inside ^= cond
        j = i
    return inside


def lasso_select_faces(
    mesh: trimesh.Trimesh,
    polygon_2d: np.ndarray,
    project_fn: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]],
    cam_origin_world: np.ndarray,
    existing_face_ids: list[int],
    *,
    mode: str = "add",
) -> list[int]:
    """Select or deselect only front-facing unoccluded faces whose projected centroids lie inside polygon_2d.

    project_fn(points_world_N3) -> (uv_px_N2, valid_in_front_mask_N).
    """
    cur = set(int(f) for f in existing_face_ids)
    poly = np.asarray(polygon_2d, dtype=np.float64)
    if len(mesh.faces) == 0 or len(poly) < 3:
        return sorted(cur)

    centers = np.asarray(mesh.triangles_center, dtype=np.float64)
    normals = np.asarray(mesh.face_normals, dtype=np.float64)
    cam = np.asarray(cam_origin_world, dtype=np.float64).reshape(3)
    to_cam = cam[None, :] - centers
    to_cam_d = np.maximum(np.linalg.norm(to_cam, axis=1), 1e-9)
    front_facing = (np.sum(normals * to_cam, axis=1) / to_cam_d) > 1e-4

    proj_xy, in_view = project_fn(centers)
    in_poly = _points_in_polygon_2d(proj_xy, poly)
    cand_ids = np.where(front_facing & in_view & in_poly)[0]
    if len(cand_ids) == 0:
        return sorted(cur)

    vis = _are_faces_visible_from_origin(mesh, cand_ids, cam)
    picked = {int(fid) for fid, ok in zip(cand_ids, vis) if ok}
    if mode == "remove":
        cur -= picked
    else:
        cur |= picked
    return sorted(cur)


def _deterministic_tangent_basis(n_axis: np.ndarray, pts_world: np.ndarray, origin: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Build deterministic right-handed orthonormal (u, v, n) frame aligned to patch PCA."""
    n = np.asarray(n_axis, dtype=np.float64)
    n /= max(float(np.linalg.norm(n)), 1e-12)

    centered = pts_world - origin[None, :]
    proj = centered - np.outer(centered @ n, n)
    cov = proj.T @ proj
    eigvals, eigvecs = np.linalg.eigh(cov)
    # Pick eigenvector most orthogonal to n (eigvals sorted ascending; last 2 are in-plane)
    u_cand = eigvecs[:, 2]
    u_cand = u_cand - np.dot(u_cand, n) * n
    un = float(np.linalg.norm(u_cand))
    if un <= 1e-8:
        ref = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.85 else np.array([0.0, 1.0, 0.0])
        u_cand = np.cross(ref, n)
        un = float(np.linalg.norm(u_cand))
    u = u_cand / max(un, 1e-12)
    # Deterministic sign convention so artwork orientation is reproducible
    dom = int(np.argmax(np.abs(u)))
    if u[dom] < 0.0:
        u = -u
    v = np.cross(n, u)
    v /= max(float(np.linalg.norm(v)), 1e-12)
    # Re-orthogonalize u = v x n
    u = np.cross(v, n)
    u /= max(float(np.linalg.norm(u)), 1e-12)
    return u, v


def _fit_circle_2d(x: np.ndarray, z: np.ndarray) -> tuple[float, float, float]:
    """Least-squares circle fit returning (cx, cz, radius)."""
    A = np.column_stack([2.0 * x, 2.0 * z, np.ones(len(x), dtype=np.float64)])
    b = x * x + z * z
    sol, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    cx, cz = float(sol[0]), float(sol[1])
    r2 = float(sol[2]) + cx * cx + cz * cz
    r = float(math.sqrt(max(r2, 1.0)))
    return cx, cz, r


def compute_region_parameterization(
    mesh: trimesh.Trimesh,
    face_ids: list[int],
    *,
    projection_mode: str = "auto",
    min_normal_cos: float = 0.25,
) -> RegionParameterization:
    """Compute local rigid frame, planar/cylindrical UV [0..1]^2 parameterization & distortion metrics."""
    fids = sorted({int(f) for f in face_ids if 0 <= int(f) < len(mesh.faces)})
    if not fids:
        raise ValueError("Cannot parameterize an empty face selection.")

    f_arr = np.asarray(fids, dtype=np.int64)
    areas = np.maximum(np.asarray(mesh.area_faces[f_arr], dtype=np.float64), 1e-12)
    normals = np.asarray(mesh.face_normals[f_arr], dtype=np.float64)
    centers = np.asarray(mesh.triangles_center[f_arr], dtype=np.float64)

    origin = np.sum(centers * areas[:, None], axis=0) / float(np.sum(areas))
    mean_n = np.sum(normals * areas[:, None], axis=0)
    mn_norm = float(np.linalg.norm(mean_n))
    if mn_norm <= 1e-8:
        mean_n = normals[0]
        mn_norm = float(np.linalg.norm(mean_n))
    n_axis = mean_n / max(mn_norm, 1e-12)

    dots = np.clip(normals @ n_axis, -1.0, 1.0)
    angles_deg = np.degrees(np.arccos(dots))
    angular_span_deg = float(np.max(angles_deg))

    uniq_vids = np.unique(mesh.faces[f_arr].ravel())
    verts_world = np.asarray(mesh.vertices[uniq_vids], dtype=np.float64)
    u_axis, v_axis = _deterministic_tangent_basis(n_axis, verts_world, origin)

    rot_w2l = np.vstack([u_axis, v_axis, n_axis])
    world_to_local = np.eye(4, dtype=np.float64)
    world_to_local[:3, :3] = rot_w2l
    world_to_local[:3, 3] = -(rot_w2l @ origin)
    local_to_world = np.linalg.inv(world_to_local)

    verts_local = (verts_world - origin[None, :]) @ rot_w2l.T
    centers_local = (centers - origin[None, :]) @ rot_w2l.T

    mode_req = str(projection_mode or "auto").lower()
    if mode_req == "auto":
        eff_mode = "cylindrical_local" if angular_span_deg > 50.0 else "planar_local"
    elif mode_req in {"planar_local", "planar"}:
        eff_mode = "planar_local"
    elif mode_req in {"cylindrical_local", "cylindrical"}:
        eff_mode = "cylindrical_local"
    else:
        raise ValueError(f"Unsupported projection_mode={projection_mode!r}")

    cyl_center: tuple[float, float] | None = None
    cyl_radius: float | None = None
    cyl_axis_is_v = True

    if eff_mode == "cylindrical_local":
        span_x = float(verts_local[:, 0].max() - verts_local[:, 0].min())
        span_y = float(verts_local[:, 1].max() - verts_local[:, 1].min())
        # Fit cylinder around the axis with smaller normal variation / larger linear extent
        var_nx = float(np.var(normals @ u_axis))
        var_ny = float(np.var(normals @ v_axis))
        cyl_axis_is_v = var_nx >= var_ny if abs(var_nx - var_ny) > 1e-4 else (span_y >= span_x)
        if cyl_axis_is_v:
            cx, cz, rad = _fit_circle_2d(verts_local[:, 0], verts_local[:, 2])
            if rad > 3.0 * max(span_x, span_y, 10.0):
                eff_mode = "planar_local"
            else:
                cyl_center = (cx, cz)
                cyl_radius = rad
        else:
            cy, cz, rad = _fit_circle_2d(verts_local[:, 1], verts_local[:, 2])
            if rad > 3.0 * max(span_x, span_y, 10.0):
                eff_mode = "planar_local"
            else:
                cyl_center = (cy, cz)
                cyl_radius = rad

    def _to_uv_mm(pts_l: np.ndarray) -> np.ndarray:
        if eff_mode == "cylindrical_local" and cyl_center is not None and cyl_radius is not None:
            ca, cz = cyl_center
            if cyl_axis_is_v:
                ang = np.arctan2(pts_l[:, 0] - ca, pts_l[:, 2] - cz)
                return np.column_stack([cyl_radius * ang, pts_l[:, 1]])
            ang = np.arctan2(pts_l[:, 1] - ca, pts_l[:, 2] - cz)
            return np.column_stack([pts_l[:, 0], cyl_radius * ang])
        return pts_l[:, :2]

    uv_v_mm = _to_uv_mm(verts_local)
    uv_c_mm = _to_uv_mm(centers_local)
    u_min, v_min = float(uv_v_mm[:, 0].min()), float(uv_v_mm[:, 1].min())
    u_max, v_max = float(uv_v_mm[:, 0].max()), float(uv_v_mm[:, 1].max())
    span_u = max(u_max - u_min, 1e-4)
    span_v = max(v_max - v_min, 1e-4)

    vertex_uv: dict[int, tuple[float, float]] = {}
    for vid, (umm, vmm) in zip(uniq_vids.tolist(), uv_v_mm.tolist()):
        vertex_uv[int(vid)] = (
            float(np.clip((umm - u_min) / span_u, 0.0, 1.0)),
            float(np.clip((vmm - v_min) / span_v, 0.0, 1.0)),
        )

    face_uv_centroids: dict[int, tuple[float, float]] = {}
    distortion_per_face: dict[int, float] = {}
    undecoratable_face_ids: list[int] = []

    for idx_f, fid in enumerate(fids):
        umm, vmm = float(uv_c_mm[idx_f, 0]), float(uv_c_mm[idx_f, 1])
        face_uv_centroids[fid] = (
            float(np.clip((umm - u_min) / span_u, 0.0, 1.0)),
            float(np.clip((vmm - v_min) / span_v, 0.0, 1.0)),
        )
        if eff_mode == "cylindrical_local" and cyl_center is not None:
            ca, cz = cyl_center
            pl = centers_local[idx_f]
            radial = (
                np.array([pl[0] - ca, 0.0, pl[2] - cz])
                if cyl_axis_is_v
                else np.array([0.0, pl[1] - ca, pl[2] - cz])
            )
            rn = float(np.linalg.norm(radial))
            r_dir = radial / max(rn, 1e-9)
            n_loc = normals[idx_f] @ rot_w2l.T
            cos_th = float(np.dot(n_loc, r_dir))
        else:
            cos_th = float(dots[idx_f])
        distortion = float(np.clip(1.0 - max(0.0, cos_th), 0.0, 1.0))
        distortion_per_face[fid] = round(distortion, 4)
        if cos_th < float(min_normal_cos):
            undecoratable_face_ids.append(fid)

    return RegionParameterization(
        face_ids=fids,
        projection_mode=eff_mode,
        origin_world_mm=origin,
        u_axis_world=u_axis,
        v_axis_world=v_axis,
        n_axis_world=n_axis,
        world_to_local_4x4=world_to_local,
        local_to_world_4x4=local_to_world,
        u_bounds_mm=(u_min, u_max),
        v_bounds_mm=(v_min, v_max),
        span_u_mm=span_u,
        span_v_mm=span_v,
        angular_span_deg=round(angular_span_deg, 2),
        cylinder_center_xz_mm=cyl_center,
        cylinder_radius_mm=cyl_radius,
        cylinder_axis_is_v=cyl_axis_is_v,
        vertex_uv=vertex_uv,
        face_uv_centroids=face_uv_centroids,
        distortion_per_face=distortion_per_face,
        undecoratable_face_ids=undecoratable_face_ids,
    )


def sample_artwork_for_uv(
    image: Image.Image,
    uv: np.ndarray,
    *,
    region_aspect: float = 1.0,
    offset_xy: tuple[float, float] = (0.0, 0.0),
    scale: float = 1.0,
    rotation_deg: float = 0.0,
    fit_mode: str = "contain",
    crop_uv: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
    background_rgb: tuple[float, float, float] = (0.08, 0.08, 0.09),
) -> tuple[np.ndarray, np.ndarray]:
    """Unified artwork sampler shared between Live 3D Texture Preview and Non-Destructive CAD Engine.

    uv: array of shape (..., 2) with normalized (u, v) in [0, 1], where v=0 is bottom and v=1 is top.
    Returns (rgb_01 (..., 3), in_artwork_mask (...)).
    """
    uv_arr = np.asarray(uv, dtype=np.float64)
    lead_shape = uv_arr.shape[:-1]
    pts = uv_arr.reshape(-1, 2)

    cx0, cy0, cx1, cy1 = [float(np.clip(c, 0.0, 1.0)) for c in crop_uv]
    if cx1 <= cx0 + 1e-4 or cy1 <= cy0 + 1e-4:
        cx0, cy0, cx1, cy1 = 0.0, 0.0, 1.0, 1.0

    rgb_full = image.convert("RGB")
    iw, ih = rgb_full.size
    left = int(round(cx0 * iw))
    right = max(left + 1, int(round(cx1 * iw)))
    top = int(round((1.0 - cy1) * ih))
    bottom = max(top + 1, int(round((1.0 - cy0) * ih)))
    cropped = rgb_full.crop((left, top, right, bottom))
    cw, ch = cropped.size
    img_aspect = float(cw) / max(float(ch), 1.0)
    reg_aspect = max(float(region_aspect), 1e-3)

    arr_img = np.asarray(cropped, dtype=np.float64) / 255.0  # shape (ch, cw, 3), y=0 is top

    sc = max(float(scale), 1e-3)
    off_x, off_y = float(offset_xy[0]), float(offset_xy[1])
    du = pts[:, 0] - (0.5 + 0.5 * off_x)
    dv = pts[:, 1] - (0.5 + 0.5 * off_y)

    # Rotate in physical-aspect-corrected plane so rotation never shears aspect ratio
    rad = math.radians(-float(rotation_deg))
    c_r, s_r = math.cos(rad), math.sin(rad)
    dx_p = du * reg_aspect
    dy_p = dv
    rx_p = (c_r * dx_p - s_r * dy_p) / sc
    ry_p = (s_r * dx_p + c_r * dy_p) / sc

    fm = str(fit_mode or "contain").lower()
    if fm == "stretch":
        half_w_p = 0.5 * reg_aspect
        half_h_p = 0.5
    elif fm == "cover":
        if img_aspect >= reg_aspect:
            half_h_p = 0.5
            half_w_p = 0.5 * img_aspect
        else:
            half_w_p = 0.5 * reg_aspect
            half_h_p = half_w_p / img_aspect
    else:  # "contain"
        if img_aspect >= reg_aspect:
            half_w_p = 0.5 * reg_aspect
            half_h_p = half_w_p / img_aspect
        else:
            half_h_p = 0.5
            half_w_p = 0.5 * img_aspect

    su = rx_p / max(2.0 * half_w_p, 1e-8) + 0.5
    sv = ry_p / max(2.0 * half_h_p, 1e-8) + 0.5
    inside = (su >= 0.0) & (su <= 1.0) & (sv >= 0.0) & (sv <= 1.0)

    out = np.tile(np.asarray(background_rgb, dtype=np.float64), (len(pts), 1))
    if np.any(inside):
        px = np.clip(np.round(su[inside] * (cw - 1)).astype(np.int64), 0, cw - 1)
        py = np.clip(np.round((1.0 - sv[inside]) * (ch - 1)).astype(np.int64), 0, ch - 1)
        out[inside] = arr_img[py, px]

    return out.reshape((*lead_shape, 3)), inside.reshape(lead_shape)


def compute_adaptive_grid_for_region(
    span_u_mm: float,
    span_v_mm: float,
    *,
    resolution_mm_per_px: float = 1.5,
    max_grid_cells: int | None = None,
    ram_budget_mb: int = 2048,
    tile_size_cells: int = 64,
    min_axis_nodes: int = 16,
    allow_tiled_streaming: bool = False,
) -> dict[str, object]:
    """Compute physical mm/px surface sampling grid respecting explicit RAM & compute limits without rescaling mesh."""
    res_req = max(0.15, float(resolution_mm_per_px))
    su = max(float(span_u_mm), 1.0)
    sv = max(float(span_v_mm), 1.0)

    nx_raw = max(min_axis_nodes, int(math.ceil(su / res_req)) + 1)
    ny_raw = max(min_axis_nodes, int(math.ceil(sv / res_req)) + 1)

    # Under spatial tiled partitioning, CSG runs per bounded tile (~tile_size^2 cells) rather than full-grid
    # monolithic hex cutters. When max_grid_cells is None (default), allow up to 262,144 cells in tiled mode;
    # when an integer cap is explicitly requested, honor it strictly without silent raising.
    bytes_per_cell = 4096 if allow_tiled_streaming else 12288
    ram_cell_cap = max(256, int((max(128, int(ram_budget_mb)) * 1024 * 1024) // bytes_per_cell))
    default_cap = 262144 if allow_tiled_streaming else 16384
    eff_max_cells = max(256, int(max_grid_cells)) if max_grid_cells is not None else default_cap
    hard_cell_cap = max(256, min(eff_max_cells, ram_cell_cap))

    raw_cells = max(1, (nx_raw - 1) * (ny_raw - 1))
    clamped = raw_cells > hard_cell_cap
    if clamped:
        scale_f = math.sqrt(float(hard_cell_cap) / float(raw_cells))
        nx = max(min_axis_nodes, int(math.floor((nx_raw - 1) * scale_f)) + 1)
        ny = max(min_axis_nodes, int(math.floor((ny_raw - 1) * scale_f)) + 1)
        clamp_reason = "ram_budget_cap" if ram_cell_cap < eff_max_cells else "max_grid_cells_cap"
    else:
        nx, ny = nx_raw, ny_raw
        clamp_reason = "none"

    actual_cells = (nx - 1) * (ny - 1)
    eff_mm_u = su / max(nx - 1, 1)
    eff_mm_v = sv / max(ny - 1, 1)
    tile = max(8, int(tile_size_cells))
    ntx = max(1, int(math.ceil((nx - 1) / tile)))
    nty = max(1, int(math.ceil((ny - 1) / tile)))
    est_ram_mb = round(actual_cells * float(bytes_per_cell) / (1024.0 * 1024.0), 2)

    return {
        "nx": int(nx),
        "ny": int(ny),
        "cell_count": int(actual_cells),
        "requested_mm_per_px": round(res_req, 3),
        "effective_mm_per_px_u": round(eff_mm_u, 4),
        "effective_mm_per_px_v": round(eff_mm_v, 4),
        "clamped_by_budget": bool(clamped),
        "clamp_reason": clamp_reason,
        "requested_max_grid_cells": int(max_grid_cells) if max_grid_cells is not None else None,
        "effective_max_grid_cells": int(eff_max_cells),
        "hard_cell_cap": int(hard_cell_cap),
        "max_grid_cells": int(eff_max_cells),
        "ram_budget_mb": int(ram_budget_mb),
        "estimated_ram_mb": est_ram_mb,
        "tile_size_cells": tile,
        "tile_grid": [ntx, nty],
        "tile_count": int(ntx * nty),
    }
