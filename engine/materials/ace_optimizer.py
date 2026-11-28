"""Multi-objective ACE Pro optimizer for single-hotend filament-change printers.

Adapts StackForge's layer-wise tool-change budget principle (paint_budget.py, MIT)
to single-hotend + ACE Pro printers (Anycubic Kobra 3), explicitly accounting for:
1. Per-swap purge waste (flush_volume_mm3 + prime tower per layer).
2. Per-swap filament change time (~50 s mechanical unload/load/purge on ACE Pro).
3. Color error (CIEDE2000) vs layer filament-change suppression (fallback to substrate
   or top filament on low-benefit layers).
4. Print orientation comparison (tilt angle around X/Y), which drastically changes
   how many Z layers the curved color interface spans.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from engine.geometry.wavy_fixture import WavySurfaceSpec
from engine.optics.beer_lambert import Filament, linear_rgb_to_lab, srgb_to_linear
from engine.optics.metrics import delta_e_2000


@dataclass(frozen=True)
class ACEProCostModel:
    """Physical cost model for Anycubic Kobra 3 + ACE Pro single-hotend swaps."""

    flush_mm3_per_swap: float = 280.0       # Matches AnycubicSlicerNext flush_volumes_matrix
    prime_tower_mm3_per_layer: float = 24.0
    swap_time_s: float = 50.0               # Mechanical retract + cut + load + purge
    filament_density_g_cm3: float = 1.24


def evaluate_orientation_swaps(
    spec: WavySurfaceSpec,
    thickness_map_mm: np.ndarray,
    layer_height_mm: float = 0.08,
    tilt_angles_deg: list[float] | None = None,
    cost_model: ACEProCostModel = ACEProCostModel(),
) -> list[dict[str, float]]:
    """Estimate active Z-layer span, swaps, purge mass, and swap time vs print tilt angle.

    For a curved panel whose top surface Z varies across the plate, tilting the part
    changes the Z-span of the color interface and therefore the number of layers
    requiring both T0 and T1.
    """
    if tilt_angles_deg is None:
        tilt_angles_deg = [0.0, 5.0, 10.0, 15.0, 30.0]

    x_grid, y_grid = spec.grid_xy()
    z_top = spec.eval_z_top(x_grid, y_grid)
    z_bot = spec.eval_z_bottom(x_grid, y_grid)

    # Cell centers for interface
    xc = 0.25 * (x_grid[:-1, :-1] + x_grid[:-1, 1:] + x_grid[1:, :-1] + x_grid[1:, 1:])
    yc = 0.25 * (y_grid[:-1, :-1] + y_grid[:-1, 1:] + y_grid[1:, :-1] + y_grid[1:, 1:])
    zt_c = 0.25 * (z_top[:-1, :-1] + z_top[:-1, 1:] + z_top[1:, :-1] + z_top[1:, 1:])
    zb_c = 0.25 * (z_bot[:-1, :-1] + z_bot[:-1, 1:] + z_bot[1:, :-1] + z_bot[1:, 1:])

    has_white = thickness_map_mm > 0.0
    z_int_c = zt_c - np.where(has_white, thickness_map_mm, 0.0)

    cx = 0.5 * spec.width_mm
    results = []
    for ang in tilt_angles_deg:
        rad = math.radians(ang)
        cos_a = math.cos(rad)
        sin_a = math.sin(rad)

        def rot_z(px: np.ndarray, pz: np.ndarray) -> np.ndarray:
            return (px - cx) * sin_a + pz * cos_a

        z_t_rot = rot_z(xc, zt_c)
        z_i_rot = rot_z(xc, z_int_c)
        z_b_rot = rot_z(xc, zb_c)
        z_min_all = float(np.min(z_b_rot))
        z_t_rot -= z_min_all
        z_i_rot -= z_min_all
        z_b_rot -= z_min_all

        total_z = float(np.max(z_t_rot))
        n_layers = max(1, int(math.ceil(total_z / layer_height_mm)))
        edges = np.arange(n_layers + 1, dtype=np.float64) * layer_height_mm
        mids = 0.5 * (edges[:-1] + edges[1:])

        # Count layers containing both T0 (substrate) and T1 (white skin)
        t0_lo = np.min(z_b_rot)
        swaps = 0
        mixed_layers = 0
        carried = 0  # 0=T0, 1=T1
        for z_m in mids:
            has_t0 = bool(np.any((z_b_rot <= z_m) & (z_m <= z_i_rot)))
            has_t1 = bool(np.any(has_white & (z_i_rot < z_m) & (z_m <= z_t_rot)))
            if has_t0 and has_t1:
                mixed_layers += 1
                swaps += 1  # At least 1 swap inside every mixed layer
                carried = 1 - carried
            elif has_t1 and not has_t0:
                if carried != 1:
                    swaps += 1
                    carried = 1
            elif has_t0 and not has_t1:
                if carried != 0:
                    swaps += 1
                    carried = 0

        flush_g = swaps * (cost_model.flush_mm3_per_swap * cost_model.filament_density_g_cm3 / 1000.0)
        prime_g = mixed_layers * (cost_model.prime_tower_mm3_per_layer * cost_model.filament_density_g_cm3 / 1000.0)
        swap_time_min = swaps * cost_model.swap_time_s / 60.0

        results.append(
            {
                "tilt_deg": ang,
                "total_z_mm": round(total_z, 2),
                "total_layers": n_layers,
                "mixed_layers": mixed_layers,
                "estimated_swaps": swaps,
                "flush_purge_g": round(flush_g, 2),
                "prime_tower_g": round(prime_g, 2),
                "total_waste_g": round(flush_g + prime_g, 2),
                "swap_overhead_min": round(swap_time_min, 1),
            }
        )
    return results


def optimize_layer_swap_budget(
    target_srgb: np.ndarray,
    sim_srgb_with_t1: np.ndarray,
    base_black: Filament,
    z_top_cell: np.ndarray,
    z_int_cell: np.ndarray,
    layer_height_mm: float = 0.08,
    lambdas: list[float] | None = None,
    cost_model: ACEProCostModel = ACEProCostModel(),
) -> list[dict[str, object]]:
    """Compute Pareto frontier trading Delta E00 vs single-hotend swaps by dropping marginal layers.

    On a curved surface, very thin tips/valleys of T1 only cover a handful of cells on
    extreme Z layers while still costing a full ~50s + 0.35g filament swap. For each
    layer budget penalty ``lam`` (Delta E00 penalty per swap), decides whether to keep
    T1 on each Z-band or fold those cells back to T0 (or nearest neighbor thickness).
    """
    if lambdas is None:
        lambdas = [0.0, 0.005, 0.02, 0.08, 0.25, 1.0]

    t_lab = linear_rgb_to_lab(srgb_to_linear(np.clip(target_srgb, 0.0, 1.0)))
    s_lab = linear_rgb_to_lab(srgb_to_linear(np.clip(sim_srgb_with_t1, 0.0, 1.0)))
    b_rgb = np.broadcast_to(np.asarray(base_black.rgb, dtype=np.float64) / 255.0, target_srgb.shape)
    b_lab = linear_rgb_to_lab(srgb_to_linear(b_rgb))

    de_with_t1 = delta_e_2000(t_lab, s_lab)
    de_base_only = delta_e_2000(t_lab, b_lab)

    # Identify each cell's uppermost Z layer where T1 finishes
    z_min = float(np.min(z_int_cell))
    z_max = float(np.max(z_top_cell))
    n_layers = max(1, int(math.ceil((z_max - z_min) / layer_height_mm)))
    has_t1 = z_top_cell > z_int_cell + 1e-6

    # Layer assignment by top Z band of each cell (proxy for layers where T1 only touches few cells)
    layer_idx = np.clip(np.floor((z_top_cell - z_min) / layer_height_mm).astype(np.int64), 0, n_layers - 1)
    n_cells = float(target_srgb.shape[0] * target_srgb.shape[1])

    # Per-layer benefit of keeping T1 vs dropping T1 on that Z-band
    layer_benefit = np.zeros(n_layers, dtype=np.float64)
    layer_active = np.zeros(n_layers, dtype=bool)
    for k in range(n_layers):
        sel = has_t1 & (layer_idx == k)
        if np.any(sel):
            layer_active[k] = True
            # Positive benefit = keeping T1 reduces mean Delta E00
            layer_benefit[k] = float(np.sum(de_base_only[sel] - de_with_t1[sel])) / n_cells

    frontier = []
    base_de = float(np.mean(np.where(has_t1, de_with_t1, de_base_only)))
    for lam in lambdas:
        keep_layer = layer_active & (layer_benefit >= lam)
        keep_cell = has_t1 & keep_layer[layer_idx]
        eff_de = float(np.mean(np.where(keep_cell, de_with_t1, de_base_only)))
        kept_swaps = int(np.sum(keep_layer))
        dropped_layers = int(np.sum(layer_active & ~keep_layer))
        flush_g = kept_swaps * (cost_model.flush_mm3_per_swap * cost_model.filament_density_g_cm3 / 1000.0)
        frontier.append(
            {
                "lambda_de_per_swap": lam,
                "active_t1_layers": kept_swaps,
                "dropped_t1_layers": dropped_layers,
                "mean_delta_e_2000": round(eff_de, 3),
                "delta_e_loss_vs_unconstrained": round(eff_de - base_de, 3),
                "estimated_flush_g": round(flush_g, 2),
                "estimated_swap_min": round(kept_swaps * cost_model.swap_time_s / 60.0, 1),
            }
        )
    return frontier
