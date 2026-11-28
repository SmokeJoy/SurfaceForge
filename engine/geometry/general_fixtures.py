"""Seven generalist CAD 3D fixtures for testing SurfaceForge's non-destructive engine.

Fixtures:
1. flat_plate        - 100x70x3.2 mm flat plate (+Z)
2. cylinder          - Cylindrical sleeve OD 52 mm, ID 44 mm (wall 4 mm), H 60 mm (cylindrical_radial)
3. wavy_panel        - Sinusoidal curved panel 110x75x3.4 mm (+Z)
4. shell_with_clips  - Curved PS5-like shell 120x80x3.6 mm + 4 rear T-clips + rib (+Z, protected rear clips)
5. plate_with_holes  - 100x70x3.0 mm plate with 3 through-holes + counterbore + thin 1.1mm recessed pocket (+Z)
6. concave_dish      - Concave parabolic dish 100x100x3.6 mm (+Z concave interior)
7. undercut_bracket  - L-bracket / cantilever with undercut overhang & rear mounting bosses (+Z top face, protected boss)
"""
from __future__ import annotations

from dataclasses import dataclass
import manifold3d as m3d
import numpy as np
import trimesh

from engine.geometry.nondestructive_engine import (
    PaintableSurfaceMask,
    ProtectedGeometryMask,
    manifold_to_trimesh,
    trimesh_to_manifold,
)


@dataclass(frozen=True)
class GeneralFixture:
    name: str
    description: str
    mesh: trimesh.Trimesh
    paint_mask: PaintableSurfaceMask
    protected_mask: ProtectedGeometryMask
    protected_test_cutter: m3d.Manifold | None


def _build_grid_shell(
    xs: np.ndarray,
    ys: np.ndarray,
    z_top: np.ndarray,
    z_bot: np.ndarray,
) -> m3d.Manifold:
    ny, nx = z_top.shape
    xx, yy = np.meshgrid(xs, ys)
    n_grid = nx * ny
    top_v = np.column_stack([xx.ravel(), yy.ravel(), z_top.ravel()])
    bot_v = np.column_stack([xx.ravel(), yy.ravel(), z_bot.ravel()])
    verts = np.vstack([top_v, bot_v])
    faces: list[list[int]] = []

    def idx(r: int, c: int, off: int = 0) -> int:
        return off + r * nx + c

    for r in range(ny - 1):
        for c in range(nx - 1):
            a, b, d, e = idx(r, c), idx(r, c + 1), idx(r + 1, c), idx(r + 1, c + 1)
            faces.extend([[a, b, e], [a, e, d]])
            ab, bb, db, eb = idx(r, c, n_grid), idx(r, c + 1, n_grid), idx(r + 1, c, n_grid), idx(r + 1, c + 1, n_grid)
            faces.extend([[ab, eb, bb], [ab, db, eb]])

    for c in range(nx - 1):
        t0, t1, b0, b1 = idx(0, c), idx(0, c + 1), idx(0, c, n_grid), idx(0, c + 1, n_grid)
        faces.extend([[t0, b0, b1], [t0, b1, t1]])
        t0, t1, b0, b1 = idx(ny - 1, c), idx(ny - 1, c + 1), idx(ny - 1, c, n_grid), idx(ny - 1, c + 1, n_grid)
        faces.extend([[t0, t1, b1], [t0, b1, b0]])
    for r in range(ny - 1):
        t0, t1, b0, b1 = idx(r, 0), idx(r + 1, 0), idx(r, 0, n_grid), idx(r + 1, 0, n_grid)
        faces.extend([[t0, t1, b1], [t0, b1, b0]])
        t0, t1, b0, b1 = idx(r, nx - 1), idx(r + 1, nx - 1), idx(r, nx - 1, n_grid), idx(r + 1, nx - 1, n_grid)
        faces.extend([[t0, b0, b1], [t0, b1, t1]])

    tm = trimesh.Trimesh(vertices=verts, faces=np.asarray(faces), process=True)
    tm.fix_normals()
    return trimesh_to_manifold(tm)


def build_fixture(name: str) -> GeneralFixture:
    if name == "flat_plate":
        mf = m3d.Manifold.cube([100.0, 70.0, 3.2], center=True).translate([0.0, 0.0, 1.6])
        return GeneralFixture(
            name=name,
            description="Flat rectangular plate 100x70x3.2 mm (+Z painting)",
            mesh=manifold_to_trimesh(mf),
            paint_mask=PaintableSurfaceMask(mode="+Z", min_normal_cos=0.4),
            protected_mask=ProtectedGeometryMask(min_structural_wall_mm=1.60),
            protected_test_cutter=None,
        )

    if name == "cylinder":
        outer = m3d.Manifold.cylinder(60.0, 26.0, 26.0, circular_segments=72, center=True)
        inner = m3d.Manifold.cylinder(64.0, 22.0, 22.0, circular_segments=72, center=True)
        # Leave a protected lug at bottom Z < -22
        lug = m3d.Manifold.cube([58.0, 10.0, 6.0], center=True).translate([0.0, 0.0, -27.0]) - inner
        mf = (outer - inner) + lug
        prot_box = ((-32.0, -8.0, -32.0), (32.0, 8.0, -23.0))
        return GeneralFixture(
            name=name,
            description="Cylindrical hollow sleeve R_out=26mm, R_in=22mm, H=60mm (radial painting)",
            mesh=manifold_to_trimesh(mf),
            paint_mask=PaintableSurfaceMask(mode="cylindrical_radial", min_normal_cos=0.25),
            protected_mask=ProtectedGeometryMask(
                protected_boxes_min_max=[prot_box],
                min_structural_wall_mm=1.60,
            ),
            protected_test_cutter=m3d.Manifold.cube([64.0, 16.0, 9.0], center=True).translate([0.0, 0.0, -27.5]),
        )

    if name == "wavy_panel":
        nx, ny = 40, 28
        xs = np.linspace(-55.0, 55.0, nx)
        ys = np.linspace(-37.5, 37.5, ny)
        xx, yy = np.meshgrid(xs, ys)
        z_top = 4.5 + 3.2 * np.sin(xx / 18.0) * np.cos(yy / 22.0)
        z_bot = z_top - 3.4
        mf = _build_grid_shell(xs, ys, z_top, z_bot)
        return GeneralFixture(
            name=name,
            description="Sinusoidal double-curved panel 110x75x3.4 mm",
            mesh=manifold_to_trimesh(mf),
            paint_mask=PaintableSurfaceMask(mode="+Z", min_normal_cos=0.25),
            protected_mask=ProtectedGeometryMask(min_structural_wall_mm=1.60),
            protected_test_cutter=None,
        )

    if name == "shell_with_clips":
        nx, ny = 36, 24
        xs = np.linspace(-60.0, 60.0, nx)
        ys = np.linspace(-40.0, 40.0, ny)
        xx, yy = np.meshgrid(xs, ys)
        z_top = 3.6 + 6.0 * (1.0 - (xx / 60.0) ** 2) * np.cos(0.4 * yy / 40.0)
        z_bot = z_top - 3.6
        shell = _build_grid_shell(xs, ys, z_top, z_bot)
        clips = []
        for cx, cy in [(-42.0, -24.0), (42.0, -24.0), (-42.0, 24.0), (42.0, 24.0)]:
            stem = m3d.Manifold.cube([5.0, 8.0, 9.0], center=True).translate([cx, cy, -1.5])
            hook = m3d.Manifold.cube([9.0, 8.0, 2.4], center=True).translate([cx + 2.0, cy, -5.8])
            clips.append(stem + hook)
        rib = m3d.Manifold.cube([70.0, 3.2, 5.5], center=True).translate([0.0, 0.0, -0.8])
        mf = shell + rib
        for c in clips:
            mf = mf + c
        return GeneralFixture(
            name=name,
            description="Curved shell with 4 rear T-clips and stiffener rib",
            mesh=manifold_to_trimesh(mf),
            paint_mask=PaintableSurfaceMask(mode="+Z", min_normal_cos=0.25),
            protected_mask=ProtectedGeometryMask(min_structural_wall_mm=1.60, protect_multi_hit_rear=True),
            protected_test_cutter=m3d.Manifold.cube([200.0, 200.0, 40.0], center=True).translate([0.0, 0.0, -21.2]),
        )

    if name == "plate_with_holes":
        base = m3d.Manifold.cube([100.0, 70.0, 3.2], center=True).translate([0.0, 0.0, 1.6])
        holes = (
            m3d.Manifold.cylinder(10.0, 6.0, 6.0, 36, center=True).translate([-25.0, 0.0, 1.6])
            + m3d.Manifold.cylinder(10.0, 8.0, 8.0, 36, center=True).translate([0.0, 12.0, 1.6])
            + m3d.Manifold.cylinder(10.0, 5.0, 5.0, 36, center=True).translate([28.0, -10.0, 1.6])
        )
        # Rear counterbore recess leaving only 1.1 mm wall in a zone (< min_structural_wall_mm=1.6)
        thin_recess = m3d.Manifold.cube([20.0, 20.0, 2.2], center=True).translate([25.0, 15.0, 1.0])
        mf = base - holes - thin_recess
        return GeneralFixture(
            name=name,
            description="Plate with 3 through-holes + 1.1mm thin-wall recess pocket",
            mesh=manifold_to_trimesh(mf),
            paint_mask=PaintableSurfaceMask(mode="+Z", min_normal_cos=0.4),
            protected_mask=ProtectedGeometryMask(min_structural_wall_mm=1.60, protect_low_thickness_fallback="direct_color"),
            protected_test_cutter=None,
        )

    if name == "concave_dish":
        nx, ny = 36, 36
        xs = np.linspace(-50.0, 50.0, nx)
        ys = np.linspace(-50.0, 50.0, ny)
        xx, yy = np.meshgrid(xs, ys)
        r2 = (xx ** 2 + yy ** 2) / (50.0 ** 2)
        z_top = 4.0 + 7.5 * r2
        z_bot = z_top - 3.6
        mf = _build_grid_shell(xs, ys, z_top, z_bot)
        return GeneralFixture(
            name=name,
            description="Concave parabolic dish 100x100x3.6 mm (7.5 mm bowl)",
            mesh=manifold_to_trimesh(mf),
            paint_mask=PaintableSurfaceMask(mode="+Z", min_normal_cos=0.20),
            protected_mask=ProtectedGeometryMask(min_structural_wall_mm=1.60),
            protected_test_cutter=None,
        )

    if name == "undercut_bracket":
        # L-shaped structural bracket with cantilevered overhang and cylindrical mounting boss
        plate = m3d.Manifold.cube([90.0, 70.0, 3.8], center=True).translate([0.0, 0.0, 10.0])
        vertical = m3d.Manifold.cube([16.0, 70.0, 22.0], center=True).translate([-37.0, 0.0, 1.0])
        bottom_foot = m3d.Manifold.cube([36.0, 70.0, 6.0], center=True).translate([-27.0, 0.0, -7.0])
        boss = m3d.Manifold.cylinder(8.0, 7.0, 7.0, 32, center=True).translate([22.0, 0.0, 5.0])
        boss_hole = m3d.Manifold.cylinder(12.0, 3.2, 3.2, 24, center=True).translate([22.0, 0.0, 5.0])
        mf = (plate + vertical + bottom_foot + boss) - boss_hole
        return GeneralFixture(
            name=name,
            description="Cantilever L-bracket with rear overhang foot & mounting boss",
            mesh=manifold_to_trimesh(mf),
            paint_mask=PaintableSurfaceMask(mode="+Z", min_normal_cos=0.30),
            protected_mask=ProtectedGeometryMask(
                protected_boxes_min_max=[((-46.0, -36.0, -11.0), (-8.0, 36.0, 5.0))],
                min_structural_wall_mm=1.60,
                protect_multi_hit_rear=True,
            ),
            protected_test_cutter=m3d.Manifold.cube([38.0, 72.0, 16.0], center=True).translate([-27.0, 0.0, -3.0]),
        )

    raise ValueError(f"Unknown fixture {name!r}")


ALL_FIXTURE_NAMES: tuple[str, ...] = (
    "flat_plate",
    "cylinder",
    "wavy_panel",
    "shell_with_clips",
    "plate_with_holes",
    "concave_dish",
    "undercut_bracket",
)
