"""Explicit persistent Region-of-Interest (ROI) definitions, validation, and aligned rasterization.

Single source of truth for transforming 2D artwork AND image-space ROIs onto the target (ny, nx)
grid (including aspect-fit, expanded rotated bounds, offset_xy, and scale), while keeping UV-grid
ROIs unambiguously in canvas [0, 1]^2 coordinates.
NEVER injects an implicit or hidden default ROI when no region is enabled.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw


@dataclass
class ExplicitRoiRegion:
    """Validated ROI region in normalized [0, 1]^2 coordinates."""

    name: str
    shape: str  # "rect" | "polygon"
    points: list[list[float]]  # rect: [[u0, v0], [u1, v1]]; polygon: [[u, v], ...]
    priority_weight: float = 1.0
    enabled: bool = True
    coord_space: str | None = None  # optional per-region override: "image" | "uv_grid"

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
        if shape == "rect" and len(pts_raw) == 4 and all(not isinstance(x, (list, tuple)) for x in pts_raw):
            pts = [[pts_raw[0], pts_raw[1]], [pts_raw[2], pts_raw[3]]]
        else:
            pts = [list(p) for p in pts_raw]
        weight_raw = raw.get("priority_weight", 1.0)
        if isinstance(weight_raw, bool):
            raise TypeError("ROI priority_weight cannot be a bool.")
        weight = float(weight_raw)
        enabled = bool(raw.get("enabled", True))
        cs_raw = raw.get("coord_space")
        cs = str(cs_raw).strip().lower() if cs_raw is not None else None
        return validate_roi_regions([
            cls(name=name, shape=shape, points=pts, priority_weight=weight, enabled=enabled, coord_space=cs)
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
            out.append(ExplicitRoiRegion.from_dict(item))
            continue
        if not isinstance(item, ExplicitRoiRegion):
            raise TypeError(f"ROI[{idx}] has unsupported type {type(item).__name__}")
        shape = str(item.shape).strip().lower()
        if shape not in {"rect", "polygon"}:
            raise ValueError(f"ROI[{idx}] unsupported shape {item.shape!r}; expected 'rect' or 'polygon'.")
        if isinstance(item.priority_weight, bool) or not math.isfinite(float(item.priority_weight)) or float(item.priority_weight) <= 0.0:
            raise ValueError(f"ROI[{idx}] priority_weight must be finite > 0, got {item.priority_weight!r}.")
        cs = str(item.coord_space).strip().lower() if item.coord_space is not None else None
        if cs is not None and cs not in {"image", "uv_grid"}:
            raise ValueError(f"ROI[{idx}] unsupported coord_space={cs!r}; expected 'image', 'uv_grid', or None.")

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
                coord_space=cs,
            )
        )
    return out


def _draw_region_on_mask_image(reg: ExplicitRoiRegion, mask_img: Image.Image) -> None:
    """Draw a normalized [0, 1]^2 region (v=0 bottom, u=0 left) onto a PIL 'L' mask image (top-down y)."""
    w, h = mask_img.size
    draw = ImageDraw.Draw(mask_img)
    if reg.shape == "rect":
        (u0, v0), (u1, v1) = reg.points
        x0 = max(0, min(w - 1, int(math.floor(u0 * w))))
        x1 = max(x0, min(w - 1, int(math.ceil(u1 * w)) - 1))
        y0 = max(0, min(h - 1, int(math.floor((1.0 - v1) * h))))
        y1 = max(y0, min(h - 1, int(math.ceil((1.0 - v0) * h)) - 1))
        draw.rectangle([x0, y0, x1, y1], fill=255)
    else:
        poly_px = [
            (
                max(0.0, min(float(w - 1), float(u) * (w - 1))),
                max(0.0, min(float(h - 1), (1.0 - float(v)) * (h - 1))),
            )
            for u, v in reg.points
        ]
        draw.polygon(poly_px, fill=255)


def _transform_pil_canvas(
    src_img: Image.Image,
    nx: int,
    ny: int,
    *,
    offset_xy: tuple[float, float] = (0.0, 0.0),
    scale: float = 1.0,
    rotation_deg: float = 0.0,
    is_mask: bool = False,
) -> Image.Image:
    """Exact shared transform matching PIL aspect-fit + expanded rotation + offset onto (nx, ny) canvas."""
    img = src_img
    if abs(float(rotation_deg)) > 1e-3:
        img = img.rotate(
            -float(rotation_deg),
            resample=Image.Resampling.NEAREST if is_mask else Image.Resampling.BICUBIC,
            expand=True,
            fillcolor=0 if is_mask else (24, 24, 26),
        )
    sw, sh = img.size
    fit_ratio = min(nx / max(sw, 1), ny / max(sh, 1)) * max(float(scale), 0.05)
    nw = max(4, int(round(sw * fit_ratio)))
    nh = max(4, int(round(sh * fit_ratio)))
    resized = img.resize((nw, nh), Image.Resampling.NEAREST if is_mask else Image.Resampling.LANCZOS)
    canvas = Image.new("L" if is_mask else "RGB", (nx, ny), 0 if is_mask else (24, 24, 26))
    px = int(round((nx - nw) * 0.5 + float(offset_xy[0]) * nx * 0.5))
    py = int(round((ny - nh) * 0.5 + float(offset_xy[1]) * ny * 0.5))
    canvas.paste(resized, (px, py))
    return canvas


def transform_artwork_and_roi_to_grid(
    image_or_path: Path | Image.Image,
    nx: int,
    ny: int,
    *,
    offset_xy: tuple[float, float] = (0.0, 0.0),
    scale: float = 1.0,
    rotation_deg: float = 0.0,
    roi_regions: list[ExplicitRoiRegion | dict[str, Any]] | None = None,
    default_coord_space: str = "image",
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    """Transform source artwork AND aligned image-space/uv-grid ROIs onto the identical (ny, nx) grid."""
    if default_coord_space not in {"image", "uv_grid"}:
        raise ValueError(f"Unsupported ROI coord_space={default_coord_space!r}; expected 'image' or 'uv_grid'.")

    src = Image.open(image_or_path).convert("RGB") if not isinstance(image_or_path, Image.Image) else image_or_path.convert("RGB")
    art_canvas = _transform_pil_canvas(
        src, nx, ny, offset_xy=offset_xy, scale=scale, rotation_deg=rotation_deg, is_mask=False
    )
    art_nodal = np.flipud(np.asarray(art_canvas, dtype=np.float64) / 255.0)

    roi_mask, roi_summary = rasterize_roi_regions(
        roi_regions,
        ny,
        nx,
        image_offset_xy=offset_xy,
        image_scale=scale,
        image_rotation_deg=rotation_deg,
        coord_space=default_coord_space,
        source_image_size=src.size,
    )
    return art_nodal, roi_mask, roi_summary


def rasterize_roi_regions(
    regions: list[ExplicitRoiRegion | dict[str, Any]] | None,
    ny: int,
    nx: int,
    *,
    image_offset_xy: tuple[float, float] = (0.0, 0.0),
    image_scale: float = 1.0,
    image_rotation_deg: float = 0.0,
    coord_space: str = "image",
    source_image_size: tuple[int, int] | None = None,
) -> tuple[np.ndarray, dict[str, object]]:
    """Rasterize validated explicit ROI regions onto a (ny, nx) boolean grid.

    Uses the exact PIL aspect-fit + expanded-bounds transform when ``coord_space == 'image'``.
    When no enabled region is provided, returns all-False with ``roi_scope='UNIFORM_FULL_SURFACE'``.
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

    src_w, src_h = source_image_size if source_image_size is not None else (max(nx * 2, 128), max(ny * 2, 128))
    mask_total = np.zeros((ny, nx), dtype=bool)
    used_spaces: set[str] = set()

    img_space_regs = []
    uv_space_regs = []
    for reg in active:
        r_space = reg.coord_space or coord_space
        used_spaces.add(r_space)
        if r_space == "image":
            img_space_regs.append(reg)
        else:
            uv_space_regs.append(reg)

    if img_space_regs:
        src_mask_img = Image.new("L", (int(src_w), int(src_h)), 0)
        for reg in img_space_regs:
            _draw_region_on_mask_image(reg, src_mask_img)
        tx_mask_img = _transform_pil_canvas(
            src_mask_img,
            nx,
            ny,
            offset_xy=image_offset_xy,
            scale=image_scale,
            rotation_deg=image_rotation_deg,
            is_mask=True,
        )
        mask_total |= np.flipud(np.asarray(tx_mask_img, dtype=np.uint8) > 127)

    if uv_space_regs:
        uv_mask_img = Image.new("L", (nx, ny), 0)
        for reg in uv_space_regs:
            _draw_region_on_mask_image(reg, uv_mask_img)
        mask_total |= np.flipud(np.asarray(uv_mask_img, dtype=np.uint8) > 127)

    area_frac = float(np.mean(mask_total))
    return mask_total, {
        "roi_defined": True,
        "roi_scope": "EXPLICIT_USER_ROI",
        "roi_area_fraction": round(area_frac, 4),
        "active_region_count": len(active),
        "coord_space": "+".join(sorted(used_spaces)) if len(used_spaces) > 1 else next(iter(used_spaces)),
        "region_names": [r.name for r in active],
    }
