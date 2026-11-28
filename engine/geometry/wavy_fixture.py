"""Parametric wavy surface & calibration image fixtures for SurfaceForge."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from PIL import Image
import trimesh


@dataclass(frozen=True)
class WavySurfaceSpec:
    """Parameters defining a wavy rectangular surface panel."""

    width_mm: float = 100.0
    height_mm: float = 100.0
    base_thickness_mm: float = 3.2
    amp_x_mm: float = 4.0
    amp_y_mm: float = 2.5
    nx: int = 128
    ny: int = 128

    def eval_z_top(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Evaluate top surface height Z(x, y) in mm."""
        return (
            self.base_thickness_mm
            + self.amp_x_mm * np.sin(2.0 * np.pi * x / self.width_mm)
            + self.amp_y_mm * np.cos(2.0 * np.pi * y / self.height_mm)
            + 6.5  # Keep entire panel well above Z=0
        )

    def eval_z_bottom(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Evaluate bottom surface height Z(x, y) (uniform thickness shell)."""
        return self.eval_z_top(x, y) - self.base_thickness_mm

    def grid_xy(self) -> tuple[np.ndarray, np.ndarray]:
        """Return 2D coordinate grids ``(X, Y)`` of shape ``(ny, nx)``."""
        xs = np.linspace(0.0, self.width_mm, self.nx, dtype=np.float64)
        ys = np.linspace(0.0, self.height_mm, self.ny, dtype=np.float64)
        return np.meshgrid(xs, ys)


def build_solid_between_surfaces(
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    z_top: np.ndarray,
    z_bottom: np.ndarray,
    min_gap_mm: float = 1e-4,
) -> trimesh.Trimesh:
    """Build a guaranteed watertight manifold solid between two heightfields.

    Top and bottom grids share the exact same ``(x_grid, y_grid)`` boundary
    vertices' XY positions, stitched along the four perimeter edges.
    Outward normals: top (+Z), bottom (-Z), perimeter walls outward.
    """
    ny, nx = x_grid.shape
    if z_top.shape != (ny, nx) or z_bottom.shape != (ny, nx):
        raise ValueError("Heightfield grid shapes do not match.")

    z_top_safe = np.maximum(z_top, z_bottom + min_gap_mm)
    n_pts = ny * nx

    top_verts = np.column_stack([x_grid.ravel(), y_grid.ravel(), z_top_safe.ravel()])
    bot_verts = np.column_stack([x_grid.ravel(), y_grid.ravel(), z_bottom.ravel()])
    vertices = np.vstack([top_verts, bot_verts])

    # Vectorized quad triangulation for interior grid
    j_idx, i_idx = np.meshgrid(np.arange(ny - 1), np.arange(nx - 1), indexing="ij")
    v00 = (j_idx * nx + i_idx).ravel()
    v10 = v00 + 1
    v01 = v00 + nx
    v11 = v01 + 1

    # Top surface (+Z outward, CCW from above)
    top_t1 = np.column_stack([v00, v10, v11])
    top_t2 = np.column_stack([v00, v11, v01])

    # Bottom surface (-Z outward, reversed winding)
    b00 = v00 + n_pts
    b10 = v10 + n_pts
    b01 = v01 + n_pts
    b11 = v11 + n_pts
    bot_t1 = np.column_stack([b00, b11, b10])
    bot_t2 = np.column_stack([b00, b01, b11])

    faces_list = [top_t1, top_t2, bot_t1, bot_t2]

    # Perimeter skirts (4 edges)
    # 1. South edge (j = 0, normal -Y): traverse i from 0 -> nx-1
    si = np.arange(nx - 1)
    s_t0, s_t1 = si, si + 1
    s_b0, s_b1 = s_t0 + n_pts, s_t1 + n_pts
    faces_list.append(np.column_stack([s_t0, s_b0, s_b1]))
    faces_list.append(np.column_stack([s_t0, s_b1, s_t1]))

    # 2. North edge (j = ny - 1, normal +Y): traverse i from nx-1 -> 0
    ni = (ny - 1) * nx + np.arange(nx - 1)
    n_t0, n_t1 = ni + 1, ni
    n_b0, n_b1 = n_t0 + n_pts, n_t1 + n_pts
    faces_list.append(np.column_stack([n_t0, n_b0, n_b1]))
    faces_list.append(np.column_stack([n_t0, n_b1, n_t1]))

    # 3. West edge (i = 0, normal -X): traverse j from ny-1 -> 0
    wj = np.arange(ny - 1) * nx
    w_t0, w_t1 = wj + nx, wj
    w_b0, w_b1 = w_t0 + n_pts, w_t1 + n_pts
    faces_list.append(np.column_stack([w_t0, w_b0, w_b1]))
    faces_list.append(np.column_stack([w_t0, w_b1, w_t1]))

    # 4. East edge (i = nx - 1, normal +X): traverse j from 0 -> ny-1
    ej = np.arange(ny - 1) * nx + (nx - 1)
    e_t0, e_t1 = ej, ej + nx
    e_b0, e_b1 = e_t0 + n_pts, e_t1 + n_pts
    faces_list.append(np.column_stack([e_t0, e_b0, e_b1]))
    faces_list.append(np.column_stack([e_t0, e_b1, e_t1]))

    faces = np.vstack(faces_list)
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    if mesh.volume < 0:
        mesh.invert()
    return mesh


def generate_wavy_panel_mesh(spec: WavySurfaceSpec) -> trimesh.Trimesh:
    """Generate the reference wavy solid panel mesh."""
    x_grid, y_grid = spec.grid_xy()
    z_top = spec.eval_z_top(x_grid, y_grid)
    z_bottom = spec.eval_z_bottom(x_grid, y_grid)
    return build_solid_between_surfaces(x_grid, y_grid, z_top, z_bottom)


def generate_calibration_grayscale_image(size: int = 256) -> Image.Image:
    """Create a rich synthetic grayscale test image with gradients, steps & portrait-like tones.

    Top strip: continuous horizontal gradient [0..255].
    Upper-mid strip: 8 discrete grayscale calibration steps.
    Center/lower area: smooth radial sphere shading + soft diagonal wave + sharp badge
    (tests both smooth tonal transitions and crisp geometric edges).
    """
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64)
    u = xx / (size - 1)
    v = yy / (size - 1)

    img = np.zeros((size, size), dtype=np.float64)

    # Background radial vignette / soft portrait-like dome lighting
    cx, cy = 0.5, 0.58
    r = np.sqrt((u - cx) ** 2 + (v - cy) ** 2)
    sphere = np.clip(1.0 - (r / 0.38) ** 2, 0.0, 1.0)
    # Lambertian-like lighting from top-left on the dome
    nx = (u - cx) / 0.38
    ny = (v - cy) / 0.38
    nz = np.sqrt(np.clip(1.0 - nx * nx - ny * ny, 0.0, 1.0))
    light = np.clip(0.25 + 0.75 * (-0.45 * nx - 0.45 * ny + 0.77 * nz), 0.0, 1.0)
    bg = 0.12 + 0.25 * (1.0 - v) + 0.12 * np.sin(6.0 * np.pi * u) * np.cos(4.0 * np.pi * v)
    img = np.where(r < 0.36, light * 0.92 + 0.05, np.clip(bg, 0.0, 1.0))

    # Crisp dark ring + white inner emblem inside sphere (edge preservation check)
    ring = (r > 0.20) & (r < 0.23)
    img = np.where(ring, 0.06, img)

    # Top 15%: smooth continuous gradient
    top_band = v < 0.14
    img = np.where(top_band, u, img)

    # Next 12%: 8 discrete steps
    step_band = (v >= 0.14) & (v < 0.25)
    steps = np.floor(u * 8.0) / 7.0
    img = np.where(step_band, np.clip(steps, 0.0, 1.0), img)

    arr_u8 = np.round(np.clip(img, 0.0, 1.0) * 255.0).astype(np.uint8)
    return Image.fromarray(arr_u8, mode="L")
