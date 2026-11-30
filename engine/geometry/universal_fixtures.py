"""Original public procedural 3D fixtures for arbitrary surface selection & free-size validation."""

from __future__ import annotations

import manifold3d as m3d
import numpy as np
import trimesh

from engine.geometry.nondestructive_engine import manifold_to_trimesh


def _build_closed_grid_manifold(
    gx: np.ndarray,
    gy: np.ndarray,
    gz_top: np.ndarray,
    gz_bot: np.ndarray,
) -> m3d.Manifold:
    """Build a watertight Manifold3D solid bounded by top and bottom curved/planar height grids."""
    ny, nx = gx.shape
    top_pts = np.column_stack([gx.ravel(), gy.ravel(), gz_top.ravel()])
    bot_pts = np.column_stack([gx.ravel(), gy.ravel(), gz_bot.ravel()])
    verts = np.vstack([top_pts, bot_pts])

    faces: list[list[int]] = []
    off = nx * ny
    for j in range(ny - 1):
        for i in range(nx - 1):
            a = j * nx + i
            b = a + 1
            c = (j + 1) * nx + i + 1
            d = (j + 1) * nx + i
            faces.append([a, b, c])
            faces.append([a, c, d])
            ba, bb, bc, bd = off + a, off + b, off + c, off + d
            faces.append([ba, bc, bb])
            faces.append([ba, bd, bc])

    for i in range(nx - 1):
        a, b = i, i + 1
        faces.append([a, off + b, b])
        faces.append([a, off + a, off + b])
        a2, b2 = (ny - 1) * nx + i, (ny - 1) * nx + i + 1
        faces.append([a2, b2, off + b2])
        faces.append([a2, off + b2, off + a2])
    for j in range(ny - 1):
        a, b = j * nx, (j + 1) * nx
        faces.append([a, b, off + b])
        faces.append([a, off + b, off + a])
        a2, b2 = j * nx + (nx - 1), (j + 1) * nx + (nx - 1)
        faces.append([a2, off + b2, b2])
        faces.append([a2, off + a2, off + b2])

    tm = trimesh.Trimesh(vertices=verts, faces=np.asarray(faces, dtype=np.int64), process=True)
    trimesh.repair.fix_winding(tm)
    MeshCls = m3d.Mesh64 if hasattr(m3d, "Mesh64") else m3d.Mesh
    m_obj = MeshCls(
        vert_properties=np.asarray(tm.vertices, dtype=np.float64),
        tri_verts=np.asarray(tm.faces, dtype=np.uint64),
    )
    m_obj.merge()
    return m3d.Manifold(m_obj)


def make_oblique_curved_multiface_fixture() -> dict[str, object]:
    """Create a watertight curved + obliquely tilted (37 deg) multi-face block with rear clips."""
    xs = np.linspace(-55.0, 55.0, 24)
    ys = np.linspace(-38.0, 38.0, 18)
    gx, gy = np.meshgrid(xs, ys)
    gz_top = 4.0 + 3.2 * np.cos(0.45 * np.pi * gx / 55.0) * np.cos(0.35 * np.pi * gy / 38.0)
    gz_bot = np.full_like(gz_top, -4.0)
    body_mf = _build_closed_grid_manifold(gx, gy, gz_top, gz_bot)

    clips_mfs: list[m3d.Manifold] = []
    for cx, cy in [(-38.0, -24.0), (38.0, -24.0), (-38.0, 24.0), (38.0, 24.0)]:
        c_post = m3d.Manifold.cube([6.5, 6.5, 4.5], center=True).translate([cx, cy, -6.2])
        clips_mfs.append(c_post)
        body_mf = body_mf + c_post

    rx = trimesh.transformations.rotation_matrix(np.radians(37.0), [1.0, 0.0, 0.0])
    ry = trimesh.transformations.rotation_matrix(np.radians(14.0), [0.0, 1.0, 0.0])
    tx_mat = ry @ rx
    tx_3x4 = tx_mat[:3, :4].tolist()
    body_mf = body_mf.transform(tx_3x4)
    mesh = manifold_to_trimesh(body_mf)

    front_dir = tx_mat[:3, :3] @ np.array([0.0, 0.0, 1.0])
    side_dir = tx_mat[:3, :3] @ np.array([1.0, 0.0, 0.0])
    return {
        "mesh": mesh,
        "manifold": body_mf,
        "front_dir": front_dir,
        "side_dir": side_dir,
        "rear_dir": -front_dir,
        "front_seed_face": int(np.argmax(mesh.face_normals @ front_dir)),
        "side_seed_face": int(np.argmax(mesh.face_normals @ side_dir)),
        "clip_manifolds": [cm.transform(tx_3x4) for cm in clips_mfs],
    }


def make_large_shell_388mm_fixture() -> dict[str, object]:
    """Generate a public 388 x 240 x 45 mm curved structural shell with rear bosses (no private CAD)."""
    xs = np.linspace(-194.0, 194.0, 30)
    ys = np.linspace(-120.0, 120.0, 20)
    gx, gy = np.meshgrid(xs, ys)
    dome = 28.0 * np.cos(0.42 * np.pi * gx / 194.0) * np.cos(0.32 * np.pi * gy / 120.0)
    shell_mf = _build_closed_grid_manifold(gx, gy, dome + 5.0, dome - 0.5)

    bosses: list[m3d.Manifold] = []
    for bx, by in [(-130.0, -70.0), (130.0, -70.0), (-130.0, 70.0), (130.0, 70.0)]:
        z_local = 28.0 * np.cos(0.42 * np.pi * bx / 194.0) * np.cos(0.32 * np.pi * by / 120.0) - 0.5
        bmf = m3d.Manifold.cube([10.0, 10.0, 12.0], center=True).translate([bx, by, float(z_local - 6.0)])
        bosses.append(bmf)
        shell_mf = shell_mf + bmf

    mesh = manifold_to_trimesh(shell_mf)
    return {"mesh": mesh, "manifold": shell_mf, "boss_manifolds": bosses}


def make_oversize_1000mm_panel_fixture() -> dict[str, object]:
    """Generate a 1000 x 320 x 24 mm gently curved panel tilted by 15 deg (machine-independent scale test)."""
    xs = np.linspace(-500.0, 500.0, 36)
    ys = np.linspace(-160.0, 160.0, 16)
    gx, gy = np.meshgrid(xs, ys)
    gz_top = 8.0 + 10.0 * np.cos(0.4 * np.pi * gx / 500.0)
    panel_mf = _build_closed_grid_manifold(gx, gy, gz_top, gz_top - 6.0)

    rx = trimesh.transformations.rotation_matrix(np.radians(15.0), [1.0, 0.0, 0.0])
    panel_mf = panel_mf.transform(rx[:3, :4].tolist())
    mesh = manifold_to_trimesh(panel_mf)
    front_dir = rx[:3, :3] @ np.array([0.0, 0.0, 1.0])
    return {"mesh": mesh, "manifold": panel_mf, "front_dir": front_dir}
