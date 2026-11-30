"""Intelligent Kobra 3 plate-fit evaluation and artwork/clip-aware splitting.

Uses the true 2D convex-hull polygon footprint (never just axis-aligned bounding box),
preserves Anycubic Kobra 3 bed exclusion margins (2.5 mm border on 255x255 mm bed ->
250x250 mm printable area), brim clearance, and a collision-free prime-tower slot.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.spatial import ConvexHull

from engine.printability.printer_profile import DEFAULT_KOBRA3_PROFILE, PrinterProfile


KOBRA3_BED_SIZE_MM: tuple[float, float] = (255.0, 255.0)
KOBRA3_EXCLUDE_BORDER_MM: float = 2.5
KOBRA3_USABLE_MIN_MM: float = 2.5
KOBRA3_USABLE_MAX_MM: float = 252.5
KOBRA3_USABLE_SPAN_MM: float = 250.0
KOBRA3_MAX_Z_MM: float = 260.0


@dataclass(frozen=True)
class PlateFitResult:
    """Result of real 2D polygonal fit check on Kobra 3 printable bed."""

    fits: bool
    best_angle_deg: float
    aabb_unrotated_xy_mm: tuple[float, float]
    rotated_span_xy_mm: tuple[float, float]
    hull_area_mm2: float
    usable_bed_mm: tuple[float, float]
    prime_tower_slot_mm: tuple[float, float, float, float] | None  # (x0, y0, x1, y1)
    min_clearance_mm: float
    reason: str
    placement_translation_xy_mm: tuple[float, float] = (0.0, 0.0)
    placed_bounds_xy_mm: tuple[float, float, float, float] | None = None
    prime_tower_origin_xy_mm: tuple[float, float] | None = None


@dataclass(frozen=True)
class SplitPlan:
    """One printable tile/module inside global (Y, Z) cover coordinates."""

    module_id: int
    row_z: int
    col_y: int
    y_idx_range: tuple[int, int]  # [i0, i1) in grid cells
    z_idx_range: tuple[int, int]  # [j0, j1) in grid cells
    y_bounds_mm: tuple[float, float]
    z_bounds_mm: tuple[float, float]
    fit: PlateFitResult
    active_cells: int
    clip_cells_inside: int
    clip_cells_on_seam: int
    seam_edge_score: float


def _segments_intersect_or_rect_overlaps_poly(
    rect: tuple[float, float, float, float],
    poly: np.ndarray,
) -> bool:
    """Return True if axis-aligned rect (x0,y0,x1,y1) intersects or touches convex polygon."""
    x0, y0, x1, y1 = rect
    # Quick AABB reject
    px_min, py_min = poly.min(axis=0)
    px_max, py_max = poly.max(axis=0)
    if x1 <= px_min or x0 >= px_max or y1 <= py_min or y0 >= py_max:
        return False

    # Separating Axis Theorem (SAT) for convex polygon + axis-aligned rect
    rect_pts = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64)
    edges = np.roll(poly, -1, axis=0) - poly
    axes = np.vstack([
        np.array([[1.0, 0.0], [0.0, 1.0]]),
        np.column_stack([-edges[:, 1], edges[:, 0]]),
    ])
    for ax in axes:
        nrm = float(np.hypot(ax[0], ax[1]))
        if nrm < 1e-12:
            continue
        u = ax / nrm
        p_proj = poly @ u
        r_proj = rect_pts @ u
        if float(p_proj.max()) <= float(r_proj.min()) or float(r_proj.max()) <= float(p_proj.min()):
            return False
    return True


def _point_to_segment_dist(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    dx, dy = bx - ax, by - ay
    l2 = dx * dx + dy * dy
    if l2 <= 1e-18:
        return float(np.hypot(px - ax, py - ay))
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / l2))
    proj_x = ax + t * dx
    proj_y = ay + t * dy
    return float(np.hypot(px - proj_x, py - proj_y))


def _min_distance_poly_to_rect(
    poly: np.ndarray,
    rect: tuple[float, float, float, float],
) -> float:
    """Exact minimum Euclidean distance between a 2D convex polygon and an axis-aligned rectangle."""
    if _segments_intersect_or_rect_overlaps_poly(rect, poly):
        return 0.0
    x0, y0, x1, y1 = rect
    rect_corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    rect_edges = [
        (x0, y0, x1, y0),
        (x1, y0, x1, y1),
        (x1, y1, x0, y1),
        (x0, y1, x0, y0),
    ]
    n_p = len(poly)
    min_d = float("inf")
    for cx, cy in rect_corners:
        for i in range(n_p):
            p0 = poly[i]
            p1 = poly[(i + 1) % n_p]
            d = _point_to_segment_dist(cx, cy, float(p0[0]), float(p0[1]), float(p1[0]), float(p1[1]))
            if d < min_d:
                min_d = d
    for vx, vy in poly:
        fx, fy = float(vx), float(vy)
        for ex0, ey0, ex1, ey1 in rect_edges:
            d = _point_to_segment_dist(fx, fy, ex0, ey0, ex1, ey1)
            if d < min_d:
                min_d = d
    return float(min_d)


def _find_prime_tower_slot(
    placed_hull: np.ndarray,
    brim_mm: float,
    prime_tower_mm: tuple[float, float],
    clearance_mm: float = 4.0,
    printer_profile: PrinterProfile | None = None,
) -> tuple[float, float, float, float] | None:
    """Check 4 usable bed corners using exact Euclidean polygon-to-rect clearance >= brim + clearance."""
    prof = printer_profile or DEFAULT_KOBRA3_PROFILE
    tw, th = prime_tower_mm
    pad = brim_mm + clearance_mm
    # Reserve 10 mm inside usable bed to accommodate prime_tower_brim_width + cone clearance
    ux_min = prof.usable_min_x_mm + 10.0
    ux_max = prof.usable_max_x_mm - 10.0
    uy_min = prof.usable_min_y_mm + 10.0
    uy_max = prof.usable_max_y_mm - 10.0
    if (ux_max - ux_min) < tw or (uy_max - uy_min) < th:
        return None

    candidates = [
        (ux_max - tw, uy_max - th, ux_max, uy_max),  # top-right
        (ux_min, uy_max - th, ux_min + tw, uy_max),  # top-left
        (ux_max - tw, uy_min, ux_max, uy_min + th),  # bottom-right
        (ux_min, uy_min, ux_min + tw, uy_min + th),  # bottom-left
    ]
    for rect in candidates:
        if _min_distance_poly_to_rect(placed_hull, rect) >= pad - 1e-6:
            return tuple(round(v, 4) for v in rect)  # type: ignore[return-value]
    return None


def verify_bed_layout_and_tower_clearance(
    points_xy: np.ndarray,
    z_min_mm: float,
    z_max_mm: float,
    prime_tower_slot_mm: tuple[float, float, float, float] | None,
    *,
    brim_mm: float = 5.0,
    clearance_mm: float = 4.0,
    printer_profile: PrinterProfile | None = None,
) -> tuple[bool, list[str]]:
    """Verify actual exported/reloaded bed bounds, Z envelope, tower bounds, and exact Euclidean clearance."""
    prof = printer_profile or DEFAULT_KOBRA3_PROFILE
    failures: list[str] = []
    pts = np.asarray(points_xy, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 3:
        return False, ["Empty or invalid XY geometry for bed layout verification."]

    ux_min_b = prof.usable_min_x_mm + brim_mm
    ux_max_b = prof.usable_max_x_mm - brim_mm
    uy_min_b = prof.usable_min_y_mm + brim_mm
    uy_max_b = prof.usable_max_y_mm - brim_mm
    xmin, ymin = float(pts[:, 0].min()), float(pts[:, 1].min())
    xmax, ymax = float(pts[:, 0].max()), float(pts[:, 1].max())
    if xmin < ux_min_b - 1e-3 or xmax > ux_max_b + 1e-3 or ymin < uy_min_b - 1e-3 or ymax > uy_max_b + 1e-3:
        failures.append(
            f"Placed XY bounds ({xmin:.3f},{ymin:.3f})..({xmax:.3f},{ymax:.3f}) violate usable+brim "
            f"[{ux_min_b:.1f},{ux_max_b:.1f}]x[{uy_min_b:.1f},{uy_max_b:.1f}] ({prof.name})."
        )
    if z_min_mm < -1e-3 or z_max_mm > prof.max_z_mm + 1e-3:
        failures.append(f"Z envelope [{z_min_mm:.3f}, {z_max_mm:.3f}] exceeds [0, {prof.max_z_mm:.1f}] ({prof.name}).")

    if prime_tower_slot_mm is None:
        failures.append("Missing verified prime_tower_slot_mm.")
    else:
        tx0, ty0, tx1, ty1 = prime_tower_slot_mm
        if (
            tx0 < prof.usable_min_x_mm - 1e-3
            or ty0 < prof.usable_min_y_mm - 1e-3
            or tx1 > prof.usable_max_x_mm + 1e-3
            or ty1 > prof.usable_max_y_mm + 1e-3
        ):
            failures.append(
                f"Prime tower {prime_tower_slot_mm} outside usable bed "
                f"[{prof.usable_min_x_mm},{prof.usable_max_x_mm}]x[{prof.usable_min_y_mm},{prof.usable_max_y_mm}]."
            )
        hull = ConvexHull(pts)
        hull_pts = pts[hull.vertices]
        dist = _min_distance_poly_to_rect(hull_pts, prime_tower_slot_mm)
        req_dist = brim_mm + clearance_mm
        if dist < req_dist - 1e-3:
            failures.append(f"Prime tower clearance {dist:.4f} mm < required {req_dist:.2f} mm (brim+clearance).")

    return len(failures) == 0, failures


def evaluate_plate_fit(
    points_xy: np.ndarray,
    *,
    z_height_mm: float = 4.0,
    brim_mm: float = 5.0,
    prime_tower_mm: tuple[float, float] = (35.0, 35.0),
    angle_step_deg: float = 2.5,
    printer_profile: PrinterProfile | None = None,
) -> PlateFitResult:
    """Evaluate whether a 2D polygon footprint (+brim +prime tower) fits the configured printer bed."""
    prof = printer_profile or DEFAULT_KOBRA3_PROFILE
    pts = np.asarray(points_xy, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 3:
        return PlateFitResult(
            fits=False,
            best_angle_deg=0.0,
            aabb_unrotated_xy_mm=(0.0, 0.0),
            rotated_span_xy_mm=(0.0, 0.0),
            hull_area_mm2=0.0,
            usable_bed_mm=(prof.usable_span_x_mm, prof.usable_span_y_mm),
            prime_tower_slot_mm=None,
            min_clearance_mm=-1.0,
            reason="Invalid or empty 2D point set",
        )

    aabb_span = pts.max(axis=0) - pts.min(axis=0)
    hull = ConvexHull(pts)
    hull_pts = pts[hull.vertices]
    hull_area = float(hull.volume)  # in 2D scipy ConvexHull, .volume is area

    if z_height_mm > prof.max_z_mm:
        return PlateFitResult(
            fits=False,
            best_angle_deg=0.0,
            aabb_unrotated_xy_mm=(round(float(aabb_span[0]), 2), round(float(aabb_span[1]), 2)),
            rotated_span_xy_mm=(round(float(aabb_span[0]), 2), round(float(aabb_span[1]), 2)),
            hull_area_mm2=round(hull_area, 2),
            usable_bed_mm=(prof.usable_span_x_mm, prof.usable_span_y_mm),
            prime_tower_slot_mm=None,
            min_clearance_mm=round(prof.max_z_mm - z_height_mm, 2),
            reason=f"Z height {z_height_mm:.1f} mm exceeds {prof.name} max Z {prof.max_z_mm:.1f} mm",
        )

    best_fit: PlateFitResult | None = None
    best_fallback: PlateFitResult | None = None
    best_max_span = 1e12
    ux_min_b = prof.usable_min_x_mm + brim_mm
    ux_max_b = prof.usable_max_x_mm - brim_mm
    uy_min_b = prof.usable_min_y_mm + brim_mm
    uy_max_b = prof.usable_max_y_mm - brim_mm

    angles = np.arange(0.0, 180.0, angle_step_deg, dtype=np.float64)
    for ang in angles:
        rad = np.radians(float(ang))
        c, s = np.cos(rad), np.sin(rad)
        rot = np.column_stack([hull_pts[:, 0] * c - hull_pts[:, 1] * s, hull_pts[:, 0] * s + hull_pts[:, 1] * c])
        rmin = rot.min(axis=0)
        rmax = rot.max(axis=0)
        span = rmax - rmin

        req = span + 2.0 * brim_mm
        clearance = min(prof.usable_span_x_mm - req[0], prof.usable_span_y_mm - req[1])
        placed_shifts = [
            np.array([ux_min_b - rmin[0], uy_min_b - rmin[1]], dtype=np.float64),
            np.array([0.5 * (prof.bed_x_mm - span[0]) - rmin[0], 0.5 * (prof.bed_y_mm - span[1]) - rmin[1]], dtype=np.float64),
            np.array([ux_min_b - rmin[0], uy_max_b - rmax[1]], dtype=np.float64),
            np.array([ux_max_b - rmax[0], uy_min_b - rmin[1]], dtype=np.float64),
            np.array([ux_max_b - rmax[0], uy_max_b - rmax[1]], dtype=np.float64),
        ]

        tower_slot = None
        chosen_shift = placed_shifts[0]
        chosen_bounds: tuple[float, float, float, float] | None = None
        if clearance >= 0.0:
            for sh in placed_shifts:
                placed = rot + sh
                pmin = placed.min(axis=0)
                pmax = placed.max(axis=0)
                if (
                    float(pmin[0]) >= ux_min_b - 1e-6
                    and float(pmax[0]) <= ux_max_b + 1e-6
                    and float(pmin[1]) >= uy_min_b - 1e-6
                    and float(pmax[1]) <= uy_max_b + 1e-6
                ):
                    slot = _find_prime_tower_slot(placed, brim_mm, prime_tower_mm, printer_profile=prof)
                    if slot is not None:
                        tower_slot = slot
                        chosen_shift = sh
                        chosen_bounds = (
                            round(float(pmin[0]), 6),
                            round(float(pmin[1]), 6),
                            round(float(pmax[0]), 6),
                            round(float(pmax[1]), 6),
                        )
                        break

        res = PlateFitResult(
            fits=bool(clearance >= 0.0 and tower_slot is not None),
            best_angle_deg=round(float(ang), 2),
            aabb_unrotated_xy_mm=(round(float(aabb_span[0]), 2), round(float(aabb_span[1]), 2)),
            rotated_span_xy_mm=(round(float(span[0]), 2), round(float(span[1]), 2)),
            hull_area_mm2=round(hull_area, 2),
            usable_bed_mm=(prof.usable_span_x_mm, prof.usable_span_y_mm),
            prime_tower_slot_mm=tower_slot,
            min_clearance_mm=round(float(clearance * 0.5), 2),
            reason=f"Fits {prof.name} usable bed with brim & prime tower"
            if (clearance >= 0.0 and tower_slot is not None)
            else (
                "No collision-free prime-tower slot"
                if clearance >= 0.0
                else f"Span+brim ({req[0]:.1f}x{req[1]:.1f} mm) exceeds {prof.usable_span_x_mm:.0f}x{prof.usable_span_y_mm:.0f} mm ({prof.name})"
            ),
            placement_translation_xy_mm=(round(float(chosen_shift[0]), 6), round(float(chosen_shift[1]), 6)),
            placed_bounds_xy_mm=chosen_bounds,
            prime_tower_origin_xy_mm=(tower_slot[0], tower_slot[1]) if tower_slot is not None else None,
        )
        max_s = max(float(span[0]), float(span[1]))
        if res.fits:
            # Prefer larger clearance, and tie-break toward 0/90 deg clean print orientation
            score = res.min_clearance_mm - (0.01 if ang % 90.0 == 0 else 0.25)
            if best_fit is None or score > (best_fit.min_clearance_mm - (0.01 if best_fit.best_angle_deg % 90.0 == 0 else 0.25)):
                best_fit = res
        elif max_s < best_max_span:
            best_max_span = max_s
            best_fallback = res

    assert best_fit is not None or best_fallback is not None
    return best_fit if best_fit is not None else best_fallback  # type: ignore[return-value]


def _choose_cut_index(
    active_range: tuple[int, int],
    target_frac: float,
    coords_mm: np.ndarray,
    clip_line_density: np.ndarray,
    edge_line_density: np.ndarray,
    roi_line_density: np.ndarray,
    search_window_mm: float = 28.0,
) -> int:
    """Pick optimal cut line inside [i0, i1) avoiding clips & facial ROI and preferring artwork edges."""
    i0, i1 = active_range
    c_mid = i0 + int(round((i1 - i0) * target_frac))
    target_mm = float(coords_mm[min(max(c_mid, i0), i1 - 1)])
    cand = np.where((coords_mm >= target_mm - search_window_mm) & (coords_mm <= target_mm + search_window_mm))[0]
    cand = cand[(cand > i0 + 8) & (cand < i1 - 8)]
    if len(cand) == 0:
        return int(c_mid)

    # Cost function: heavily penalize slicing through clips (+50/cell) and facial ROI (+30/cell),
    # gently reward high artwork edge density (-1.5) and proximity to balanced split.
    best_idx = int(c_mid)
    best_cost = 1e12
    for idx in cand:
        dist_pen = 0.04 * abs(float(coords_mm[idx]) - target_mm)
        clip_pen = 50.0 * float(clip_line_density[idx])
        roi_pen = 30.0 * float(roi_line_density[idx])
        edge_bonus = 1.5 * float(edge_line_density[idx])
        cost = dist_pen + clip_pen + roi_pen - edge_bonus
        if cost < best_cost:
            best_cost = cost
            best_idx = int(idx)
    return best_idx


def _mask_points_xy(
    sub_mask: np.ndarray,
    ys_mm: np.ndarray,
    zs_mm: np.ndarray,
) -> np.ndarray:
    """Collect boundary & active sample points (y, z) -> 2D bed plane coordinates."""
    jj, ii = np.nonzero(sub_mask)
    if len(jj) == 0:
        return np.zeros((0, 2), dtype=np.float64)
    return np.column_stack([ys_mm[ii], zs_mm[jj]])


def find_optimal_split_lines(
    mask_2d: np.ndarray,
    ys_mm: np.ndarray,
    zs_mm: np.ndarray,
    *,
    clip_mask_2d: np.ndarray | None = None,
    artwork_edge_map: np.ndarray | None = None,
    roi_protect_mask: np.ndarray | None = None,
    brim_mm: float = 5.0,
    prime_tower_mm: tuple[float, float] = (35.0, 35.0),
) -> tuple[list[SplitPlan], dict[str, object]]:
    """Split a full cover surface into the minimum number of Kobra-3-printable modules."""
    ny, nx = mask_2d.shape
    clip = np.zeros_like(mask_2d, dtype=bool) if clip_mask_2d is None else clip_mask_2d.astype(bool)
    edges = np.zeros_like(mask_2d, dtype=np.float64) if artwork_edge_map is None else artwork_edge_map.astype(np.float64)
    roi = np.zeros_like(mask_2d, dtype=bool) if roi_protect_mask is None else roi_protect_mask.astype(bool)

    clip_z = clip.sum(axis=1).astype(np.float64)
    clip_y = clip.sum(axis=0).astype(np.float64)
    edge_z = edges.mean(axis=1)
    edge_y = edges.mean(axis=0)
    roi_z = roi.sum(axis=1).astype(np.float64)
    roi_y = roi.sum(axis=0).astype(np.float64)

    # First evaluate candidate grid splits (n_z_cuts, n_y_cuts) ordered by fewest modules
    split_candidates = [(1, 1), (2, 1), (1, 2), (2, 2), (3, 1), (1, 3), (3, 2), (2, 3), (3, 3)]

    for n_z, n_y in split_candidates:
        z_cuts = [0]
        for k in range(1, n_z):
            cut_j = _choose_cut_index((0, ny), k / n_z, zs_mm, clip_z, edge_z, roi_z)
            z_cuts.append(cut_j)
        z_cuts.append(ny)

        y_cuts = [0]
        for k in range(1, n_y):
            cut_i = _choose_cut_index((0, nx), k / n_y, ys_mm, clip_y, edge_y, roi_y)
            y_cuts.append(cut_i)
        y_cuts.append(nx)

        # Ensure strictly increasing cut indices
        if any(z_cuts[k] >= z_cuts[k + 1] for k in range(len(z_cuts) - 1)):
            continue
        if any(y_cuts[k] >= y_cuts[k + 1] for k in range(len(y_cuts) - 1)):
            continue

        plans: list[SplitPlan] = []
        all_fit = True
        mod_id = 1
        for rz in range(n_z):
            j0, j1 = z_cuts[rz], z_cuts[rz + 1]
            for cy in range(n_y):
                i0, i1 = y_cuts[cy], y_cuts[cy + 1]
                sub = mask_2d[j0:j1, i0:i1]
                active = int(sub.sum())
                if active == 0:
                    continue
                pts = _mask_points_xy(sub, ys_mm[i0:i1], zs_mm[j0:j1])
                fit = evaluate_plate_fit(pts, brim_mm=brim_mm, prime_tower_mm=prime_tower_mm)
                if not fit.fits:
                    all_fit = False
                    break

                seam_clips = 0
                edge_score = 0.0
                if rz > 0:
                    seam_clips += int(clip[j0, i0:i1].sum())
                    edge_score += float(edges[j0, i0:i1].mean())
                if cy > 0:
                    seam_clips += int(clip[j0:j1, i0].sum())
                    edge_score += float(edges[j0:j1, i0].mean())

                plans.append(
                    SplitPlan(
                        module_id=mod_id,
                        row_z=rz,
                        col_y=cy,
                        y_idx_range=(i0, i1),
                        z_idx_range=(j0, j1),
                        y_bounds_mm=(round(float(pts[:, 0].min()), 2), round(float(pts[:, 0].max()), 2)),
                        z_bounds_mm=(round(float(pts[:, 1].min()), 2), round(float(pts[:, 1].max()), 2)),
                        fit=fit,
                        active_cells=active,
                        clip_cells_inside=int(clip[j0:j1, i0:i1].sum()),
                        clip_cells_on_seam=seam_clips,
                        seam_edge_score=round(edge_score, 4),
                    )
                )
                mod_id += 1
            if not all_fit:
                break

        if all_fit and plans:
            summary = {
                "grid": f"{n_z}x{n_y}",
                "module_count": len(plans),
                "z_cut_mm": [round(float(zs_mm[j]), 2) for j in z_cuts[1:-1]],
                "y_cut_mm": [round(float(ys_mm[i]), 2) for i in y_cuts[1:-1]],
                "total_clip_cells_on_seams": sum(p.clip_cells_on_seam for p in plans),
                "all_modules_fit_kobra3": True,
            }
            return plans, summary

    raise RuntimeError("Could not find a valid Kobra 3 plate splitting plan.")


def verify_assembly_continuity(
    mask_2d: np.ndarray,
    plans: list[SplitPlan],
) -> dict[str, object]:
    """Verify exact partition of active cover cells across split modules (0 gaps, 0 overlaps)."""
    coverage = np.zeros_like(mask_2d, dtype=np.int32)
    for p in plans:
        j0, j1 = p.z_idx_range
        i0, i1 = p.y_idx_range
        coverage[j0:j1, i0:i1] += mask_2d[j0:j1, i0:i1].astype(np.int32)

    active_total = int(mask_2d.sum())
    covered_once = int(((coverage == 1) & mask_2d).sum())
    uncovered = int(((coverage == 0) & mask_2d).sum())
    overlapped = int((coverage > 1).sum())

    return {
        "active_cells_total": active_total,
        "covered_exactly_once": covered_once,
        "uncovered_gap_cells": uncovered,
        "overlapped_cells": overlapped,
        "continuous_assembly_ok": bool(uncovered == 0 and overlapped == 0 and covered_once == active_total),
    }
