"""Quantitative geometric error analysis of vertical thickness compensation t_z = t_n / max(n_z, cos_min).

Evaluates the actual perpendicular distance from the curved outer surface S_top
to the inner interface S_int using a dense 3D point cloud + cKDTree, comparing
intended normal thickness t_n against actual geometric wall thickness across
inclination angles (0..70 deg), curvatures, and target thicknesses.
"""

from __future__ import annotations

import math
import numpy as np
from scipy.spatial import cKDTree


def analyze_slope_compensation_error(
    angles_deg: list[float] | None = None,
    thicknesses_mm: list[float] | None = None,
    cos_min: float = 0.35,
    curvatures_inv_mm: list[float] | None = None,
) -> dict[str, object]:
    """Measure geometric thickness error on planar tilted walls and cylindrical arcs.

    On a planar tilted surface (curvature = 0) with normal angle theta:
        S_top(x) = x * tan(theta)
        S_int(x) = S_top(x) - t_n / cos(theta)
    The true perpendicular distance between the two parallel planes is:
        t_true = (t_n / cos(theta)) * cos(theta) = t_n  (exact when cos(theta) >= cos_min).
    When cos(theta) < cos_min (steep wall > 69.5 deg), clamping over-thins the true
    normal thickness to t_n * cos(theta) / cos_min.
    On curved surfaces (curvature kappa != 0), the vertical offset diverges from the
    true inward normal offset S_top - t_n * n by O(kappa * t_n^2 / cos^2(theta)).
    """
    if angles_deg is None:
        angles_deg = [0.0, 15.0, 30.0, 45.0, 60.0, 70.0]
    if thicknesses_mm is None:
        thicknesses_mm = [0.08, 0.32, 0.64, 1.28]
    if curvatures_inv_mm is None:
        curvatures_inv_mm = [0.0, 0.01, 0.03]  # flat, R=100mm, R=33.3mm

    planar_results = []
    xs = np.linspace(-10.0, 10.0, 801)
    for ang in angles_deg:
        rad = math.radians(ang)
        nz = math.cos(rad)
        tan_a = math.tan(rad)
        for t_n in thicknesses_mm:
            t_z = t_n / max(nz, cos_min)
            top_pts = np.column_stack([xs, xs * tan_a])
            int_pts = np.column_stack([xs, xs * tan_a - t_z])
            # Measure true distance from interior sample points on top surface to interface
            tree = cKDTree(int_pts)
            mid_mask = (xs >= -5.0) & (xs <= 5.0)
            dists, _ = tree.query(top_pts[mid_mask])
            mean_true = float(np.mean(dists))
            planar_results.append(
                {
                    "angle_deg": ang,
                    "nz": round(nz, 4),
                    "target_t_n_mm": t_n,
                    "t_z_mm": round(t_z, 4),
                    "measured_normal_mm": round(mean_true, 4),
                    "abs_error_mm": round(abs(mean_true - t_n), 4),
                    "rel_error_pct": round(100.0 * abs(mean_true - t_n) / t_n, 2),
                }
            )

    curved_results = []
    for kappa in curvatures_inv_mm:
        if kappa == 0.0:
            continue
        R = 1.0 / kappa
        # Upper arc of cylinder centered at (0, 0) for theta in [-55 deg, 55 deg]
        thetas = np.linspace(-math.radians(55.0), math.radians(55.0), 1201)
        x_arc = R * np.sin(thetas)
        z_arc = R * np.cos(thetas)
        top_arc = np.column_stack([x_arc, z_arc])
        nz_arc = np.cos(thetas)
        for t_n in thicknesses_mm:
            t_z_arc = t_n / np.maximum(nz_arc, cos_min)
            int_arc = np.column_stack([x_arc, z_arc - t_z_arc])
            tree = cKDTree(int_arc)
            # Evaluate error at 0 deg, 30 deg, 45 deg
            for eval_deg in (0.0, 30.0, 45.0):
                idx = int(np.argmin(np.abs(thetas - math.radians(eval_deg))))
                dist, _ = tree.query(top_arc[idx])
                curved_results.append(
                    {
                        "radius_mm": round(R, 1),
                        "angle_deg": eval_deg,
                        "target_t_n_mm": t_n,
                        "measured_normal_mm": round(float(dist), 4),
                        "abs_error_mm": round(abs(float(dist) - t_n), 4),
                        "rel_error_pct": round(100.0 * abs(float(dist) - t_n) / t_n, 2),
                    }
                )

    return {
        "cos_min": cos_min,
        "planar_slope_checks": planar_results,
        "curved_arc_checks": curved_results,
    }
