"""Explicit persistent Region-of-Interest (ROI) definitions, validation, and grid rasterization.

Supports rectangular and polygonal ROIs in normalized [0, 1]^2 coordinates, with coordinate-space
mapping aligned to StudioProject image transforms (offset_xy, scale, rotation_deg) or direct UV grid.
NEVER injects an implicit or hidden default ROI when no region is enabled.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

import numpy as np


@dataclass
class ExplicitRoiRegion:
    """Validated ROI region in normalized [0, 1]^2 coordinates."""

    name: str
    shape: str  # "rect" | "polygon"
    points: list[list[float]]  # rect: [[u0, v0], [u1, v1]]; polygon: [[u, v], ...]
    priority_weight: float = 1.0
    enabled: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | "ExplicitRoiRegion") -> "ExplicitRoiRegion":
        if isinstance(raw, ExplicitRoiRegion):
            return validate_roi_regions([raw])[0]
        if not isinstance(raw, dict):
            raise TypeError(f"ROI region must be a dict or ExplicitRoiRegion, got {type(raw).__name__}")
        shape = str(raw.get("shape", "")).strip().lower()
        name = str(raw.get("name", "ROI")).strip() or "ROI"
        pts_raw = raw.get("points")
        if pts_raw is None and shape == "rect" and all(k in raw for k in ("u0", "v0", "u1", "v1")):
            pts_raw = [[raw["u0"], raw["v0"]], [raw["u1"], raw["v1"]]]
        if not isinstance(pts_raw, (list, tuple)):
            raise ValueError(f"ROI {name!r}: 'points' must be a list of [u, v] pairs.")
        # Accept flat [u0, v0, u1, v1] for rects as convenience while validating strictly
        if shape == "rect" and len(pts_raw) == 4 and all(not isinstance(x, (list, tuple)) for x in pts_raw):
            pts = [[pts_raw[0], pts_raw[1]], [pts_raw[2], pts_raw[3]]]
        else:
            pts = [list(p) for p in pts_raw]
        weight_raw = raw.get("priority_weight", 1.0)
        if isinstance(weight_raw, bool):
            raise TypeError("ROI priority_weight cannot be a bool.")
        weight = float(weight_raw)
        enabled = bool(raw.get("enabled", True))
        return validate_roi_regions([
            cls(name=name, shape=shape, points=pts, priority_weight=weight, enabled=enabled)
        ])[0]


def _polygon_area_2d(pts: np.ndarray) -> float:
    x = pts[:, 0]
    y = pts[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def validate_roi_regions(raw_regions: list[ExplicitRoiRegion | dict[str, Any]] | None) -> list[ExplicitRoiRegion]:
    """Validate and normalize a list of explicit ROI regions."""
    if not raw_regions:
        return []
    out: list[ExplicitRoiRegion] = []
    for idx, item in enumerate(raw_regions):
        if isinstance(item, dict):
            reg = ExplicitRoiRegion.from_dict(item)
            out.append(reg)
            continue
        if not isinstance(item, ExplicitRoiRegion):
            raise TypeError(f"ROI[{idx}] has unsupported type {type(item).__name__}")
        shape = str(item.shape).strip().lower()
        if shape not in {"rect", "polygon"}:
            raise ValueError(f"ROI[{idx}] unsupported shape {item.shape!r}; expected 'rect' or 'polygon'.")
        if isinstance(item.priority_weight, bool) or not math.isfinite(float(item.priority_weight)) or float(item.priority_weight) <= 0.0:
            raise ValueError(f"ROI[{idx}] priority_weight must be finite > 0, got {item.priority_weight!r}.")

        clean_pts: list[list[float]] = []
        for p_idx, pair in enumerate(item.points):
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise ValueError(f"ROI[{idx}].points[{p_idx}] must be [u, v].")
            u_raw, v_raw = pair[0], pair[1]
            if isinstance(u_raw, bool) or isinstance(v_raw, bool):
                raise TypeError(f"ROI[{idx}].points[{p_idx}] coordinates cannot be bool.")
            u, v = float(u_raw), float(v_raw)
            if not (math.isfinite(u) and math.isfinite(v)):
                raise ValueError(f"ROI[{idx}].points[{p_idx}] contains NaN/Inf.")
            if u < 0.0 or u > 1.0 or v < 0.0 or v > 1.0:
                raise ValueError(f"ROI[{idx}].points[{p_idx}] ({u}, {v}) must lie within normalized [0, 1]^2.")
            clean_pts.append([round(u, 6), round(v, 6)])

        if shape == "rect":
            if len(clean_pts) != 2:
                raise ValueError(f"ROI[{idx}] rect requires exactly 2 corner points [[u0, v0], [u1, v1]].")
            (u0, v0), (u1, v1) = clean_pts
            if u1 <= u0 + 1e-5 or v1 <= v0 + 1e-5:
                raise ValueError(f"ROI[{idx}] degenerate rect bounds: ({u0}, {v0}) -> ({u1}, {v1}).")
        else:
            if len(clean_pts) < 3:
                raise ValueError(f"ROI[{idx}] polygon requires at least 3 vertices, got {len(clean_pts)}.")
            area = _polygon_area_2d(np.asarray(clean_pts, dtype=np.float64))
            if area <= 1e-6:
                raise ValueError(f"ROI[{idx}] degenerate polygon with zero/tiny area ({area:.3e}).")

        out.append(
            ExplicitRoiRegion(
                name=(str(item.name).strip() or f"ROI_{idx + 1}"),
                shape=shape,
                points=clean_pts,
                priority_weight=float(item.priority_weight),
                enabled=bool(item.enabled),
            )
        )
    return out


def _points_in_polygon_2d(u_arr: np.ndarray, v_arr: np.ndarray, poly_uv: np.ndarray) -> np.ndarray:
    """Vectorized even-odd ray-casting point-in-polygon with boundary inclusion."""
    n = len(poly_uv)
    inside = np.zeros(u_arr.shape, dtype=bool)
    on_edge = np.zeros(u_arr.shape, dtype=bool)
    eps = 1e-9

    x = u_arr
    y = v_arr
    for i in range(n):
        j = (i - 1) % n
        xi, yi = float(poly_uv[i, 0]), float(poly_uv[i, 1])
        xj, yj = float(poly_uv[j, 0]), float(poly_uv[j, 1])

        # Boundary segment distance check
        dx, dy = xj - xi, yj - yi
        seg2 = dx * dx + dy * dy
        if seg2 > 0.0:
            t = np.clip(((x - xi) * dx + (y - yi) * dy) / seg2, 0.0, 1.0)
            dist2 = (x - (xi + t * dx)) ** 2 + (y - (yi + t * dy)) ** 2
            on_edge |= dist2 <= 1e-12

        cond_y = (yi > y) != (yj > y)
        x_int = (xj - xi) * (y - yi) / ((yj - yi) if abs(yj - yi) > 1e-15 else 1e-15) + xi
        inside ^= cond_y & (x < x_int + eps)

    return inside | on_edge


def _canvas_uv_to_image_uv(
    u_canvas: np.ndarray,
    v_canvas: np.ndarray,
    *,
    offset_xy: tuple[float, float] = (0.0, 0.0),
    scale: float = 1.0,
    rotation_deg: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map normalized grid coordinates (u_canvas right, v_canvas bottom->top) back into source image UV [0, 1]^2."""
    sc = max(float(scale), 0.05)
    # In apply_image_transform_to_grid, image Y is top-down before np.flipud;
    # so after flipud, v_canvas=1 corresponds to top edge y_top=0, and py shifts down (+y_top).
    y_top = 1.0 - v_canvas
    cx = 0.5 + float(offset_xy[0]) * 0.5
    cy = 0.5 + float(offset_xy[1]) * 0.5
    u_rot = (u_canvas - cx) / sc + 0.5
    v_rot_top = (y_top - cy) / sc + 0.5

    if abs(float(rotation_deg)) > 1e-6:
        # Reverse PIL rotate(-rotation_deg) around center (0.5, 0.5)
        ang = math.radians(float(rotation_deg))
        ca, sa = math.cos(ang), math.sin(ang)
        du = u_rot - 0.5
        dv = v_rot_top - 0.5
        u_img = 0.5 + du * ca + dv * sa
        v_img_top = 0.5 - du * sa + dv * ca
    else:
        u_img = u_rot
        v_img_top = v_rot_top

    v_img = 1.0 - v_img_top
    in_bounds = (u_img >= 0.0) & (u_img <= 1.0) & (v_img >= 0.0) & (v_img <= 1.0)
    return u_img, v_img, in_bounds


def rasterize_roi_regions(
    regions: list[ExplicitRoiRegion | dict[str, Any]] | None,
    ny: int,
    nx: int,
    *,
    image_offset_xy: tuple[float, float] = (0.0, 0.0),
    image_scale: float = 1.0,
    image_rotation_deg: float = 0.0,
    coord_space: str = "image",
) -> tuple[np.ndarray, dict[str, object]]:
    """Rasterize validated explicit ROI regions onto a (ny, nx) boolean grid.

    When no enabled region is provided, returns an all-False mask with
    ``roi_defined=False`` and ``roi_scope="UNIFORM_FULL_SURFACE"`` (zero hidden ROI).
    """
    if coord_space not in {"image", "uv_grid"}:
        raise ValueError(f"Unsupported ROI coord_space={coord_space!r}; expected 'image' or 'uv_grid'.")

    validated = validate_roi_regions(regions)
    active = [r for r in validated if r.enabled]
    if not active:
        return np.zeros((ny, nx), dtype=bool), {
            "roi_defined": False,
            "roi_scope": "UNIFORM_FULL_SURFACE",
            "roi_area_fraction": 0.0,
            "active_region_count": 0,
            "coord_space": coord_space,
            "region_names": [],
        }

    us = (np.arange(nx, dtype=np.float64) + 0.5) / max(nx, 1)
    vs = (np.arange(ny, dtype=np.float64) + 0.5) / max(ny, 1)
    uu, vv = np.meshgrid(us, vs)

    if coord_space == "image":
        u_eval, v_eval, in_bounds = _canvas_uv_to_image_uv(
            uu,
            vv,
            offset_xy=image_offset_xy,
            scale=image_scale,
            rotation_deg=image_rotation_deg,
        )
    else:
        u_eval, v_eval = uu, vv
        in_bounds = np.ones((ny, nx), dtype=bool)

    mask = np.zeros((ny, nx), dtype=bool)
    for reg in active:
        if reg.shape == "rect":
            (u0, v0), (u1, v1) = reg.points
            rm = (u_eval >= u0) & (u_eval <= u1) & (v_eval >= v0) & (v_eval <= v1) & in_bounds
        else:
            poly = np.asarray(reg.points, dtype=np.float64)
            rm = _points_in_polygon_2d(u_eval, v_eval, poly) & in_bounds
        mask |= rm

    area_frac = float(np.mean(mask))
    return mask, {
        "roi_defined": True,
        "roi_scope": "EXPLICIT_USER_ROI",
        "roi_area_fraction": round(area_frac, 4),
        "active_region_count": len(active),
        "coord_space": coord_space,
        "region_names": [r.name for r in active],
    }
