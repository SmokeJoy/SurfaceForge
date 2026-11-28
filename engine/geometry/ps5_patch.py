"""Read-only extraction of real PS5 Cover outer & inner surface patch into WavySurfaceSpec coordinates.

NEVER modifies local CAD/OBJ source files in SURFACEFORGE_LOCAL_CAD_DIR.
Samples the outer (+X) surface and structural wall inner surface of Cover_Opposta_Superiore_mm.obj
over a specified (Y, Z) window, removes the best-fit tilt plane so the patch lies horizontally
for minimal Z-height printing while preserving exact curvature and local structural thickness.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import numpy as np
from scipy.interpolate import RegularGridInterpolator
import trimesh

from engine.geometry.wavy_fixture import WavySurfaceSpec

DEFAULT_PS5_OPPOSTA_SUP = (
    Path(os.environ.get("SURFACEFORGE_LOCAL_CAD_DIR", "local_private_cad"))
    / "Cover_Opposta_Superiore_mm.obj"
)


@dataclass(frozen=True)
class PS5PatchSpec(WavySurfaceSpec):
    """Curved surface patch sampled directly from the reconstructed PS5 cover mesh."""

    source_file: str = ""
    y_range_mm: tuple[float, float] = (-45.0, 45.0)
    z_range_mm: tuple[float, float] = (250.0, 340.0)
    _z_top_grid: np.ndarray | None = None
    _z_bot_grid: np.ndarray | None = None
    _top_interp: RegularGridInterpolator | None = None
    _bot_interp: RegularGridInterpolator | None = None

    def eval_z_top(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        assert self._top_interp is not None
        pts = np.column_stack([np.clip(y.ravel(), 0.0, self.height_mm), np.clip(x.ravel(), 0.0, self.width_mm)])
        return self._top_interp(pts).reshape(x.shape)

    def eval_z_bottom(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        assert self._bot_interp is not None
        pts = np.column_stack([np.clip(y.ravel(), 0.0, self.height_mm), np.clip(x.ravel(), 0.0, self.width_mm)])
        return self._bot_interp(pts).reshape(x.shape)


def extract_ps5_cover_patch(
    obj_path: Path = DEFAULT_PS5_OPPOSTA_SUP,
    y_range_mm: tuple[float, float] = (-45.0, 45.0),
    z_range_mm: tuple[float, float] = (250.0, 340.0),
    nx: int = 128,
    ny: int = 128,
    flatten_bottom_for_support_free: bool = False,
) -> tuple[PS5PatchSpec, dict[str, float]]:
    """Extract a representative curved patch from Cover_Opposta_Superiore_mm.obj (read-only).

    Maps Cover coordinates ``(Y, Z, X)`` -> Print coordinates ``(x_p, y_p, z_p)`` with
    best-fit plane tilt removed so the patch prints nearly flat while preserving real
    PS5 shell curvature and wall thickness (~2.88 mm).
    """
    if not obj_path.is_file():
        raise FileNotFoundError(f"PS5 reference OBJ not found: {obj_path}")

    mesh = trimesh.load(obj_path, force="mesh")
    y0, y1 = y_range_mm
    z0, z1 = z_range_mm
    width = float(y1 - y0)
    height = float(z1 - z0)

    ys = np.linspace(y0, y1, nx, dtype=np.float64)
    zs = np.linspace(z0, z1, ny, dtype=np.float64)
    yy, zz = np.meshgrid(ys, zs)  # (ny, nx)

    origins = np.column_stack([np.full(yy.size, 60.0), yy.ravel(), zz.ravel()])
    dirs = np.tile([-1.0, 0.0, 0.0], (yy.size, 1))
    locs, rids, _ = mesh.ray.intersects_location(origins, dirs, multiple_hits=True)

    from collections import defaultdict

    ray_x: dict[int, list[float]] = defaultdict(list)
    for loc, rid in zip(locs, rids):
        ray_x[int(rid)].append(float(loc[0]))

    x_outer = np.full(yy.size, np.nan, dtype=np.float64)
    x_inner = np.full(yy.size, np.nan, dtype=np.float64)
    for rid, xs_hit in ray_x.items():
        xs_s = sorted(xs_hit, reverse=True)
        x_outer[rid] = xs_s[0]
        if len(xs_s) >= 2:
            # Structural wall inner hit (second hit from +X)
            x_inner[rid] = xs_s[1]
        else:
            x_inner[rid] = xs_s[0] - 2.88

    # Fill any rare missing ray by nearest neighbor
    valid = np.isfinite(x_outer) & np.isfinite(x_inner)
    if not np.all(valid):
        from scipy.ndimage import distance_transform_edt

        _, idx = distance_transform_edt(~valid.reshape(ny, nx), return_indices=True)
        x_outer = x_outer.reshape(ny, nx)[tuple(idx)].ravel()
        x_inner = x_inner.reshape(ny, nx)[tuple(idx)].ravel()

    wall_t = np.clip(x_outer - x_inner, 2.2, 4.5)

    # Fit best-fit tilt plane x_outer ~ a*y + b*z + c to orient patch horizontally
    A = np.column_stack([yy.ravel(), zz.ravel(), np.ones(yy.size)])
    coef, _, _, _ = np.linalg.lstsq(A, x_outer, rcond=None)
    x_plane = A @ coef
    # Residual curvature height relative to best-fit plane
    curv_z = (x_outer - x_plane).reshape(ny, nx)
    wall_grid = wall_t.reshape(ny, nx)

    # Shift so z_bottom min is >= 0.0 mm
    z_bot_raw = curv_z - wall_grid
    z_shift = -float(np.min(z_bot_raw))
    z_top_grid = curv_z + z_shift
    if flatten_bottom_for_support_free:
        z_bot_grid = np.zeros_like(z_top_grid)
    else:
        z_bot_grid = z_top_grid - wall_grid

    xs_print = np.linspace(0.0, width, nx, dtype=np.float64)
    ys_print = np.linspace(0.0, height, ny, dtype=np.float64)
    top_interp = RegularGridInterpolator((ys_print, xs_print), z_top_grid, bounds_error=False, fill_value=None)
    bot_interp = RegularGridInterpolator((ys_print, xs_print), z_bot_grid, bounds_error=False, fill_value=None)

    spec = PS5PatchSpec(
        width_mm=width,
        height_mm=height,
        base_thickness_mm=float(np.median(wall_grid)),
        amp_x_mm=0.0,
        amp_y_mm=0.0,
        nx=nx,
        ny=ny,
        source_file=str(obj_path),
        y_range_mm=y_range_mm,
        z_range_mm=z_range_mm,
        _z_top_grid=z_top_grid,
        _z_bot_grid=z_bot_grid,
        _top_interp=top_interp,
        _bot_interp=bot_interp,
    )

    stats = {
        "ray_hit_coverage_pct": round(100.0 * float(np.sum(valid)) / yy.size, 2),
        "wall_thickness_min_mm": round(float(np.min(wall_grid)), 3),
        "wall_thickness_median_mm": round(float(np.median(wall_grid)), 3),
        "wall_thickness_max_mm": round(float(np.max(wall_grid)), 3),
        "outer_curvature_relief_mm": round(float(np.max(curv_z) - np.min(curv_z)), 3),
        "plane_tilt_deg": round(float(np.degrees(np.arctan(np.hypot(coef[0], coef[1])))), 2),
        "print_z_max_mm": round(float(np.max(z_top_grid)), 3),
    }
    return spec, stats
