"""Conformal multi-material geometry generation on curved/wavy 3D surfaces.

Implements three distinct approaches on the exact same curved outer surface:
1. Direct Surface Color: quantized solid-color surface pockets + opaque base.
2. Spatial Dithering: Bayer 4x4 / Floyd-Steinberg binary cells on the curved surface.
3. Conformal Optical Stratification: continuous Beer-Lambert thickness modulation
   inside the curved shell while keeping the outer top surface geometrically unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
import trimesh

from engine.geometry.wavy_fixture import WavySurfaceSpec, build_solid_between_surfaces
from engine.optics.beer_lambert import (
    Filament,
    linear_to_srgb,
    solve_two_filament_thickness,
    srgb_to_linear,
)
from engine.optics.kubelka_munk import KMFilament, solve_two_filament_km
from engine.optics.metrics import evaluate_image_metrics


@dataclass
class ApproachResult:
    """Output bundle from running a single surface-painting approach."""

    name: str
    meshes: dict[str, trimesh.Trimesh]
    simulated_srgb: np.ndarray  # (H, W, 3) float in [0, 1]
    target_srgb: np.ndarray     # (H, W, 3) float in [0, 1]
    thickness_map_mm: np.ndarray
    max_outer_deviation_mm: float
    mean_delta_e: float
    p95_delta_e: float
    blurred_mean_delta_e: float
    rmse_luminance: float
    metrics: dict[str, float] | None = None


def sample_grayscale_to_grid(image: Image.Image, ny: int, nx: int) -> np.ndarray:
    """Resample a PIL image to ``(ny, nx)`` normalized sRGB grayscale in ``[0, 1]``.

    Note: image row 0 corresponds to top (+Y in world coordinates), so we flip
    vertically to align image top with ``y = height_mm``.
    """
    gray = image.convert("L").resize((nx, ny), Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.float64) / 255.0
    return np.flipud(arr)


def compute_surface_normals(x_grid: np.ndarray, y_grid: np.ndarray, z_grid: np.ndarray) -> np.ndarray:
    """Compute unit upward normals ``(ny, nx, 3)`` on a regular heightfield grid."""
    dz_dy, dz_dx = np.gradient(
        z_grid,
        y_grid[:, 0],
        x_grid[0, :],
        edge_order=2,
    )
    nx_comp = -dz_dx
    ny_comp = -dz_dy
    nz_comp = np.ones_like(z_grid)
    norm = np.sqrt(nx_comp**2 + ny_comp**2 + nz_comp**2)
    return np.stack([nx_comp / norm, ny_comp / norm, nz_comp / norm], axis=-1)


def _compute_metrics(
    target_gray: np.ndarray,
    sim_srgb_rgb: np.ndarray,
    blur_sigma_px: float = 1.5,
) -> tuple[float, float, float, float, dict[str, float]]:
    """Compute comprehensive Phase 2 optical & perceptual metrics."""
    target_rgb = np.repeat(np.clip(target_gray, 0.0, 1.0)[..., None], 3, axis=-1)
    m = evaluate_image_metrics(target_rgb, sim_srgb_rgb, blur_sigma_px=blur_sigma_px)
    return (
        m["mean_delta_e_76"],
        m["p95_delta_e_76"],
        m["blurred_delta_e_76"],
        m["rmse_luminance"],
        m,
    )


def _build_cell_mask_solid(
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    z_top: np.ndarray,
    z_bot: np.ndarray,
    mask: np.ndarray,
) -> trimesh.Trimesh:
    """Build a watertight 2-manifold solid for the union of masked grid cells.

    ``mask`` has shape ``(ny - 1, nx - 1)`` (bool). Each ``True`` cell ``(j, i)``
    spans ``[i, i+1] x [j, j+1]`` between ``z_bot`` and ``z_top``.

    To avoid non-manifold saddle edges at checkerboard corners (``[1,0; 0,1]``),
    every cell is constructed as a slightly inset watertight prism (``inset=1e-3`` mm)
    or merged cleanly?Wait: if adjacent ``True`` cells share faces, we only emit
    external boundary walls between ``True`` and ``False`` cells! To eliminate
    diagonal saddle pinch vertices (where 4 cells meet in a checkerboard), we
    split any saddle vertex with a tiny 2-micron chamfer/offset into each
    diagonal corner's local vertex copy, guaranteeing strictly 2-manifold edges.
    """
    ny_c, nx_c = mask.shape
    if not np.any(mask):
        return trimesh.Trimesh()

    # Build per-cell closed prisms with tiny inset ONLY along exposed/saddle corners
    # Actually, merging adjacent masked cells into clean boundary loops is exact,
    # while checking for saddle corners (where diagonal neighbors are True and
    # orthogonal neighbors are False) and nudging the saddle corner by 2e-3 mm
    # inward along each cell's diagonal ensures zero non-manifold edges AND zero
    # internal faces!
    dx = float(x_grid[0, 1] - x_grid[0, 0])
    dy = float(y_grid[1, 0] - y_grid[0, 0])
    eps = min(dx, dy) * 0.005  # ~0.004 mm, physically negligible, topologically clean

    verts: list[list[float]] = []
    faces: list[list[int]] = []

    # Map (corner_id_or_split) -> vertex index for top & bottom
    # A grid vertex (j, i) touches up to 4 cells:
    # SW=(j-1,i-1), SE=(j-1,i), NW=(j,i-1), NE=(j,i)
    # If all 4 or adjacent pair are True, they can share the vertex (unless it's a saddle).
    def is_true(jj: int, ii: int) -> bool:
        if 0 <= jj < ny_c and 0 <= ii < nx_c:
            return bool(mask[jj, ii])
        return False

    # Assign vertex indices per (j, i, sector) where sector splits saddles
    top_vmap: dict[tuple[int, int, int], int] = {}
    bot_vmap: dict[tuple[int, int, int], int] = {}

    def get_corner_pair(j: int, i: int, cell_j: int, cell_i: int) -> tuple[int, int]:
        sw = is_true(j - 1, i - 1)
        se = is_true(j - 1, i)
        nw = is_true(j, i - 1)
        ne = is_true(j, i)

        is_saddle = (sw and ne and not se and not nw) or (se and nw and not sw and not ne)
        if not is_saddle:
            sector = 0
            ox, oy = 0.0, 0.0
        else:
            # Separate every diagonal cell at a saddle vertex into its own sector
            # so diagonal cells never share a pinch vertex/edge.
            dj = 1 if cell_j == j else 0
            di = 1 if cell_i == i else 0
            sector = 1 + dj * 2 + di
            ox = eps if di == 1 else -eps
            oy = eps if dj == 1 else -eps

        key = (j, i, sector)
        if key not in top_vmap:
            vx = float(x_grid[j, i]) + ox
            vy = float(y_grid[j, i]) + oy
            zt = float(z_top[j, i])
            zb = float(z_bot[j, i])
            if zt <= zb + 1e-4:
                zt = zb + 1e-4
            t_idx = len(verts)
            verts.append([vx, vy, zt])
            b_idx = len(verts)
            verts.append([vx, vy, zb])
            top_vmap[key] = t_idx
            bot_vmap[key] = b_idx
        return top_vmap[key], bot_vmap[key]

    true_js, true_is = np.where(mask)
    for j, i in zip(true_js.tolist(), true_is.tolist()):
        t00, b00 = get_corner_pair(j, i, j, i)
        t10, b10 = get_corner_pair(j, i + 1, j, i)
        t01, b01 = get_corner_pair(j + 1, i, j, i)
        t11, b11 = get_corner_pair(j + 1, i + 1, j, i)

        # Top (+Z)
        faces.append([t00, t10, t11])
        faces.append([t00, t11, t01])
        # Bottom (-Z)
        faces.append([b00, b11, b10])
        faces.append([b00, b01, b11])

        # Exposed walls where neighbor is False or out of bounds
        # South wall (normal -Y)
        if not is_true(j - 1, i):
            faces.append([t00, b00, b10])
            faces.append([t00, b10, t10])
        # North wall (normal +Y)
        if not is_true(j + 1, i):
            faces.append([t11, b11, b01])
            faces.append([t11, b01, t01])
        # West wall (normal -X)
        if not is_true(j, i - 1):
            faces.append([t01, b01, b00])
            faces.append([t01, b00, t00])
        # East wall (normal +X)
        if not is_true(j, i + 1):
            faces.append([t10, b10, b11])
            faces.append([t10, b11, t11])

    mesh = trimesh.Trimesh(
        vertices=np.asarray(verts, dtype=np.float64),
        faces=np.asarray(faces, dtype=np.int64),
        process=False,
    )
    if mesh.volume < 0:
        mesh.invert()
    return mesh


def _floyd_steinberg_dither(gray: np.ndarray) -> np.ndarray:
    """Apply Floyd-Steinberg error diffusion to a ``(H, W)`` array in ``[0, 1]``."""
    buf = gray.copy().astype(np.float64)
    h, w = buf.shape
    out = np.zeros((h, w), dtype=bool)
    for y in range(h):
        for x in range(w):
            old = buf[y, x]
            new = 1.0 if old >= 0.5 else 0.0
            out[y, x] = new > 0.5
            err = old - new
            if x + 1 < w:
                buf[y, x + 1] += err * (7.0 / 16.0)
            if y + 1 < h:
                if x - 1 >= 0:
                    buf[y + 1, x - 1] += err * (3.0 / 16.0)
                buf[y + 1, x] += err * (5.0 / 16.0)
                if x + 1 < w:
                    buf[y + 1, x + 1] += err * (1.0 / 16.0)
    return out


def _bayer_4x4_dither(gray: np.ndarray) -> np.ndarray:
    """Apply ordered 4x4 Bayer dithering to a ``(H, W)`` array in ``[0, 1]``."""
    bayer = (
        np.array(
            [
                [0, 8, 2, 10],
                [12, 4, 14, 6],
                [3, 11, 1, 9],
                [15, 7, 13, 5],
            ],
            dtype=np.float64,
        )
        + 0.5
    ) / 16.0
    h, w = gray.shape
    tiled = np.tile(bayer, (h // 4 + 1, w // 4 + 1))[:h, :w]
    return gray >= tiled


def run_direct_color(
    spec: WavySurfaceSpec,
    image: Image.Image,
    base_black: Filament,
    top_white: Filament,
    shell_thickness_mm: float = 0.64,
) -> ApproachResult:
    """Approach 1: Direct binary surface color (solid black & white pockets)."""
    x_grid, y_grid = spec.grid_xy()
    z_top = spec.eval_z_top(x_grid, y_grid)
    z_bot = spec.eval_z_bottom(x_grid, y_grid)
    z_pocket = z_top - shell_thickness_mm

    target_gray = sample_grayscale_to_grid(image, spec.ny, spec.nx)
    # Cell-centered gray values (ny-1, nx-1)
    cell_gray = 0.25 * (
        target_gray[:-1, :-1]
        + target_gray[:-1, 1:]
        + target_gray[1:, :-1]
        + target_gray[1:, 1:]
    )
    white_mask = cell_gray >= 0.5
    black_mask = ~white_mask

    white_mesh = _build_cell_mask_solid(x_grid, y_grid, z_top, z_pocket, white_mask)
    black_top_mesh = _build_cell_mask_solid(x_grid, y_grid, z_top, z_pocket, black_mask)
    black_base_mesh = build_solid_between_surfaces(x_grid, y_grid, z_pocket, z_bot)

    # Keep Black_Base and Black_Surface as separate watertight solids (same extruder)
    # rather than concatenating coplanar faces at z_pocket, so 3MF reload keeps
    # every mesh strictly 2-manifold and watertight.
    sim_cell = np.where(
        white_mask[..., None],
        np.asarray(top_white.rgb, dtype=np.float64) / 255.0,
        np.asarray(base_black.rgb, dtype=np.float64) / 255.0,
    )
    sim_grid = np.zeros((spec.ny, spec.nx, 3), dtype=np.float64)
    sim_grid[:-1, :-1] = sim_cell
    sim_grid[-1, :-1] = sim_cell[-1, :]
    sim_grid[:-1, -1] = sim_cell[:, -1]
    sim_grid[-1, -1] = sim_cell[-1, -1]

    target_rgb = np.repeat(target_gray[..., None], 3, axis=-1)
    mean_de, p95_de, blurred_de, rmse, full_metrics = _compute_metrics(target_gray, sim_grid)

    return ApproachResult(
        name="direct_color",
        meshes={
            "Black_Base": black_base_mesh,
            "Black_Surface": black_top_mesh,
            "White_Surface": white_mesh,
        },
        simulated_srgb=sim_grid,
        target_srgb=target_rgb,
        thickness_map_mm=np.where(cell_gray >= 0.5, shell_thickness_mm, 0.0),
        max_outer_deviation_mm=0.0,
        mean_delta_e=mean_de,
        p95_delta_e=p95_de,
        blurred_mean_delta_e=blurred_de,
        rmse_luminance=rmse,
        metrics=full_metrics,
    )


def run_spatial_dithering(
    spec: WavySurfaceSpec,
    image: Image.Image,
    base_black: Filament,
    top_white: Filament,
    shell_thickness_mm: float = 0.64,
    method: str = "floyd_steinberg",
) -> ApproachResult:
    """Approach 2: Spatial dithering (binary micro-cells on the curved surface)."""
    x_grid, y_grid = spec.grid_xy()
    z_top = spec.eval_z_top(x_grid, y_grid)
    z_bot = spec.eval_z_bottom(x_grid, y_grid)
    z_pocket = z_top - shell_thickness_mm

    target_gray = sample_grayscale_to_grid(image, spec.ny, spec.nx)
    cell_gray = 0.25 * (
        target_gray[:-1, :-1]
        + target_gray[:-1, 1:]
        + target_gray[1:, :-1]
        + target_gray[1:, 1:]
    )

    if method == "bayer":
        white_mask = _bayer_4x4_dither(cell_gray)
    else:
        white_mask = _floyd_steinberg_dither(cell_gray)
    black_mask = ~white_mask

    white_mesh = _build_cell_mask_solid(x_grid, y_grid, z_top, z_pocket, white_mask)
    black_top_mesh = _build_cell_mask_solid(x_grid, y_grid, z_top, z_pocket, black_mask)
    black_base_mesh = build_solid_between_surfaces(x_grid, y_grid, z_pocket, z_bot)

    sim_cell = np.where(
        white_mask[..., None],
        np.asarray(top_white.rgb, dtype=np.float64) / 255.0,
        np.asarray(base_black.rgb, dtype=np.float64) / 255.0,
    )
    sim_grid = np.zeros((spec.ny, spec.nx, 3), dtype=np.float64)
    sim_grid[:-1, :-1] = sim_cell
    sim_grid[-1, :-1] = sim_cell[-1, :]
    sim_grid[:-1, -1] = sim_cell[:, -1]
    sim_grid[-1, -1] = sim_cell[-1, -1]

    target_rgb = np.repeat(target_gray[..., None], 3, axis=-1)
    mean_de, p95_de, blurred_de, rmse, full_metrics = _compute_metrics(target_gray, sim_grid)

    return ApproachResult(
        name=f"dithering_{method}",
        meshes={
            "Black_Base": black_base_mesh,
            "Black_Surface": black_top_mesh,
            "White_Surface": white_mesh,
        },
        simulated_srgb=sim_grid,
        target_srgb=target_rgb,
        thickness_map_mm=np.where(white_mask, shell_thickness_mm, 0.0),
        max_outer_deviation_mm=0.0,
        mean_delta_e=mean_de,
        p95_delta_e=p95_de,
        blurred_mean_delta_e=blurred_de,
        rmse_luminance=rmse,
        metrics=full_metrics,
    )


def run_optical_conformal(
    spec: WavySurfaceSpec,
    image: Image.Image,
    base_black: Filament,
    top_white: Filament,
    layer_height_mm: float = 0.08,
    min_top_mm: float = 0.08,
    max_top_mm: float = 1.60,
    min_base_mm: float = 1.00,
    slope_compensate: bool = True,
) -> ApproachResult:
    """Approach 3: Conformal optical stratification preserving outer geometry.

    The translucent white top volume keeps the exact outer surface ``z_top(x, y)``
    while its inner interface ``z_interface(x, y)`` varies by optical thickness
    ``t_z(x, y)``. The opaque black substrate shares the exact same interface
    ``z_interface(x, y)`` down to ``z_bottom(x, y)``, guaranteeing complementary
    watertight manifold solids with zero gap and zero overlap.
    """
    x_grid, y_grid = spec.grid_xy()
    z_top = spec.eval_z_top(x_grid, y_grid)
    z_bot = spec.eval_z_bottom(x_grid, y_grid)

    target_gray = sample_grayscale_to_grid(image, spec.ny, spec.nx)

    # Solve optimal normal thickness t_n(x, y) in mm via Beer-Lambert
    t_normal, sim_srgb = solve_two_filament_thickness(
        target_gray_srgb=target_gray,
        base_black=base_black,
        top_white=top_white,
        layer_height_mm=layer_height_mm,
        min_top_mm=min_top_mm,
        max_top_mm=max_top_mm,
        allow_zero_top=False,
    )

    if slope_compensate:
        normals = compute_surface_normals(x_grid, y_grid, z_top)
        nz = np.clip(normals[..., 2], 0.35, 1.0)
        # Optical path along surface normal requires vertical thickness t_z = t_n / n_z
        # Wait: if we carve downward in Z by t_z = t_n / n_z, then the perpendicular
        # distance to the local tangent plane is t_z * n_z = t_n!
        t_z = t_normal / nz
    else:
        t_z = t_normal

    # Safety clamp so black substrate always preserves >= min_base_mm structural wall
    max_allowed_tz = np.maximum(min_top_mm, (z_top - z_bot) - min_base_mm)
    t_z = np.clip(t_z, min_top_mm, max_allowed_tz)

    z_interface = z_top - t_z

    white_mesh = build_solid_between_surfaces(x_grid, y_grid, z_top, z_interface)
    black_mesh = build_solid_between_surfaces(x_grid, y_grid, z_interface, z_bot)

    # Verify outer surface deviation on top surface vertices
    n_pts = spec.ny * spec.nx
    outer_dev = float(np.max(np.abs(white_mesh.vertices[:n_pts, 2] - z_top.ravel())))

    target_rgb = np.repeat(target_gray[..., None], 3, axis=-1)
    mean_de, p95_de, blurred_de, rmse, full_metrics = _compute_metrics(target_gray, sim_srgb)

    return ApproachResult(
        name="optical_conformal",
        meshes={"Black_Substrate": black_mesh, "White_Translucent": white_mesh},
        simulated_srgb=sim_srgb,
        target_srgb=target_rgb,
        thickness_map_mm=t_normal,
        max_outer_deviation_mm=outer_dev,
        mean_delta_e=mean_de,
        p95_delta_e=p95_de,
        blurred_mean_delta_e=blurred_de,
        rmse_luminance=rmse,
        metrics=full_metrics,
    )


def _cell_thickness_to_nodal(t_cell: np.ndarray, white_mask: np.ndarray, min_pos: float) -> np.ndarray:
    """Average active cell thicknesses onto grid nodes for smooth internal interfaces."""
    ny_c, nx_c = t_cell.shape
    ny, nx = ny_c + 1, nx_c + 1
    acc = np.zeros((ny, nx), dtype=np.float64)
    cnt = np.zeros((ny, nx), dtype=np.float64)
    active_t = np.where(white_mask, t_cell, 0.0)
    w = white_mask.astype(np.float64)
    for dj in (0, 1):
        for di in (0, 1):
            acc[dj : dj + ny_c, di : di + nx_c] += active_t
            cnt[dj : dj + ny_c, di : di + nx_c] += w
    nodal = np.where(cnt > 0.0, acc / np.maximum(cnt, 1.0), min_pos)
    return np.maximum(nodal, min_pos)


def run_hybrid_conformal(
    spec: WavySurfaceSpec,
    image: Image.Image,
    base_black: Filament,
    top_white: Filament,
    layer_height_mm: float = 0.08,
    min_top_mm: float = 0.08,
    max_top_mm: float = 1.60,
    min_base_mm: float = 1.00,
    slope_compensate: bool = True,
    optical_model: str = "beer_lambert",
) -> ApproachResult:
    """Approach 4 (Phase 2 Hybrid): Optical stratification with direct black exposure (t = 0).

    Regions where t_normal == 0 expose the black substrate directly on the outer
    surface, eliminating the washed-out shadow floor of continuous white shells.
    Regions where t_normal > 0 modulate internal thickness continuously while keeping
    the outer surface z_top geometrically unchanged (0.0 mm deviation) and guaranteeing
    zero degenerate triangles, zero zero-thickness edges, and 100% watertight meshes.
    """
    x_grid, y_grid = spec.grid_xy()
    z_top = spec.eval_z_top(x_grid, y_grid)
    z_bot = spec.eval_z_bottom(x_grid, y_grid)

    target_gray = sample_grayscale_to_grid(image, spec.ny, spec.nx)
    cell_gray = 0.25 * (
        target_gray[:-1, :-1]
        + target_gray[:-1, 1:]
        + target_gray[1:, :-1]
        + target_gray[1:, 1:]
    )

    if optical_model == "kubelka_munk":
        km_black = KMFilament.from_filament(base_black)
        km_white = KMFilament.from_filament(top_white)
        t_cell, sim_cell = solve_two_filament_km(
            target_gray_srgb=cell_gray,
            base_black=km_black,
            top_white=km_white,
            layer_height_mm=layer_height_mm,
            min_top_mm=min_top_mm,
            max_top_mm=max_top_mm,
            allow_zero_top=True,
        )
    else:
        t_cell, sim_cell = solve_two_filament_thickness(
            target_gray_srgb=cell_gray,
            base_black=base_black,
            top_white=top_white,
            layer_height_mm=layer_height_mm,
            min_top_mm=min_top_mm,
            max_top_mm=max_top_mm,
            allow_zero_top=True,
        )

    white_mask = t_cell > 0.0
    black_exposed_mask = ~white_mask

    if slope_compensate:
        normals = compute_surface_normals(x_grid, y_grid, z_top)
        nz_nodal = np.clip(normals[..., 2], 0.35, 1.0)
        nz_cell = 0.25 * (
            nz_nodal[:-1, :-1]
            + nz_nodal[:-1, 1:]
            + nz_nodal[1:, :-1]
            + nz_nodal[1:, 1:]
        )
        t_z_cell = np.where(white_mask, t_cell / np.maximum(nz_cell, 0.35), 0.0)
    else:
        t_z_cell = t_cell

    # Structural floor below maximum white skin thickness so Black_Base stays thick & solid
    max_shell_tz = float(min(max_top_mm / 0.35, (spec.base_thickness_mm - min_base_mm)))
    max_shell_tz = max(max_shell_tz, min_top_mm + 0.16)
    t_z_cell = np.where(white_mask, np.clip(t_z_cell, min_top_mm, max_shell_tz - 0.16), 0.0)

    z_base_top = z_top - max_shell_tz
    black_base_mesh = build_solid_between_surfaces(x_grid, y_grid, z_base_top, z_bot)

    meshes: dict[str, trimesh.Trimesh] = {"Black_Base": black_base_mesh}

    if np.any(black_exposed_mask):
        black_exposed_mesh = _build_cell_mask_solid(x_grid, y_grid, z_top, z_base_top, black_exposed_mask)
        meshes["Black_Surface"] = black_exposed_mesh

    if np.any(white_mask):
        t_z_nodal = _cell_thickness_to_nodal(t_z_cell, white_mask, min_pos=min_top_mm)
        # Ensure nodal thickness never pierces z_base_top
        t_z_nodal = np.minimum(t_z_nodal, max_shell_tz - 0.16)
        z_int_nodal = z_top - t_z_nodal
        white_mesh = _build_cell_mask_solid(x_grid, y_grid, z_top, z_int_nodal, white_mask)
        black_under_mesh = _build_cell_mask_solid(x_grid, y_grid, z_int_nodal, z_base_top, white_mask)
        meshes["Black_Under_White"] = black_under_mesh
        meshes["White_Translucent"] = white_mesh

    # Map cell simulated colors to (ny, nx, 3) grid for uniform metric evaluation
    sim_grid = np.zeros((spec.ny, spec.nx, 3), dtype=np.float64)
    sim_grid[:-1, :-1] = sim_cell
    sim_grid[-1, :-1] = sim_cell[-1, :]
    sim_grid[:-1, -1] = sim_cell[:, -1]
    sim_grid[-1, -1] = sim_cell[-1, -1]

    # Measure outer top surface deviation across exposed black & white top faces
    outer_dev = 0.0
    for mname in ("Black_Surface", "White_Translucent"):
        if mname in meshes and len(meshes[mname].vertices) > 0:
            # Top vertices are even indices in _build_cell_mask_solid (0, 2, 4, ...)
            tv = meshes[mname].vertices[0::2]
            z_expected = spec.eval_z_top(tv[:, 0], tv[:, 1])
            # Allow tiny saddle nudge (eps <= 0.005 mm) in XY, check Z vs eval_z_top(vx, vy)
            outer_dev = max(outer_dev, float(np.max(np.abs(tv[:, 2] - z_expected))))

    target_rgb = np.repeat(target_gray[..., None], 3, axis=-1)
    mean_de, p95_de, blurred_de, rmse, full_metrics = _compute_metrics(target_gray, sim_grid)

    return ApproachResult(
        name=f"hybrid_{optical_model}",
        meshes=meshes,
        simulated_srgb=sim_grid,
        target_srgb=target_rgb,
        thickness_map_mm=t_cell,
        max_outer_deviation_mm=outer_dev,
        mean_delta_e=mean_de,
        p95_delta_e=p95_de,
        blurred_mean_delta_e=blurred_de,
        rmse_luminance=rmse,
        metrics=full_metrics,
    )
