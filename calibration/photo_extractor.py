"""Calibrated photo patch extractor for Coupon V1 / V2 physical measurements.

Provides deterministic 4-point homography perspective rectification, white-reference
neutral balance, lighting uniformity assessment, robust trimmed-mean patch sampling,
specular glare detection, and measurement uncertainty quantification.
NEVER fabricates physical measurements.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from PIL import Image

from engine.optics.beer_lambert import linear_rgb_to_lab, srgb_to_linear


@dataclass
class PatchMeasurement:
    patch_id: str
    srgb_255: tuple[int, int, int]
    lab_mean: tuple[float, float, float]
    lab_std: tuple[float, float, float]
    de76_uncertainty: float
    glare_fraction: float
    glare_warning: bool
    n_valid_pixels: int


def compute_homography(src_pts: np.ndarray, dst_pts: np.ndarray) -> np.ndarray:
    """Solve 3x3 projective homography H mapping dst_pts -> src_pts (or src -> dst)."""
    A = []
    for (x, y), (u, v) in zip(src_pts, dst_pts):
        A.append([-x, -y, -1.0, 0.0, 0.0, 0.0, u * x, u * y, u])
        A.append([0.0, 0.0, 0.0, -x, -y, -1.0, v * x, v * y, v])
    _, _, vt = np.linalg.svd(np.asarray(A, dtype=np.float64))
    H = vt[-1].reshape(3, 3)
    return H / H[2, 2]


def perspective_rectify(
    image: Image.Image,
    quad_corners_xy: list[tuple[float, float]],
    out_size: tuple[int, int] = (800, 600),
) -> Image.Image:
    """Rectify quadrilateral coupon corners [TL, TR, BR, BL] into a flat out_size image."""
    w, h = out_size
    dst_pts = np.array([[0.0, 0.0], [w - 1.0, 0.0], [w - 1.0, h - 1.0], [0.0, h - 1.0]], dtype=np.float64)
    src_pts = np.asarray(quad_corners_xy, dtype=np.float64)
    # PIL Image.transform(PERSPECTIVE) expects inverse mapping dst -> src
    H = compute_homography(dst_pts, src_pts)
    coeffs = (H / H[2, 2]).ravel()[:8].tolist()
    return image.convert("RGB").transform((w, h), Image.Transform.PERSPECTIVE, coeffs, resample=Image.Resampling.BILINEAR)


def apply_neutral_white_balance(
    img_rgb01: np.ndarray,
    white_ref_bbox: tuple[int, int, int, int] | None = None,
    target_white_level: float = 0.92,
) -> tuple[np.ndarray, dict[str, object]]:
    """Scale R,G,B channels using a neutral reference patch and check lighting uniformity."""
    h, w, _ = img_rgb01.shape
    if white_ref_bbox is not None:
        x0, y0, x1, y1 = white_ref_bbox
        ref = img_rgb01[max(0, y0) : min(h, y1), max(0, x0) : min(w, x1)]
    else:
        # Use 4 corner borders if no explicit ref box is given
        ref = np.vstack([
            img_rgb01[4:16, 4:16].reshape(-1, 3),
            img_rgb01[4:16, -16:-4].reshape(-1, 3),
            img_rgb01[-16:-4, 4:16].reshape(-1, 3),
            img_rgb01[-16:-4, -16:-4].reshape(-1, 3),
        ])

    corner_means = [
        float(np.mean(img_rgb01[4:16, 4:16])),
        float(np.mean(img_rgb01[4:16, -16:-4])),
        float(np.mean(img_rgb01[-16:-4, 4:16])),
        float(np.mean(img_rgb01[-16:-4, -16:-4])),
    ]
    uniformity_cv = float(np.std(corner_means) / max(np.mean(corner_means), 1e-6))

    ref_mean = np.maximum(np.median(ref.reshape(-1, 3), axis=0), 1e-4)
    gains = target_white_level / ref_mean
    # Restrict extreme gains to catch badly exposed frames safely
    gains = np.clip(gains, 0.5, 2.2)
    balanced = np.clip(img_rgb01 * gains[None, None, :], 0.0, 1.0)
    return balanced, {
        "wb_gains_rgb": [round(float(g), 3) for g in gains],
        "lighting_uniformity_cv": round(uniformity_cv, 4),
        "lighting_uniformity_ok": bool(uniformity_cv < 0.10),
    }


def extract_patch_color_stats(
    balanced_rgb01: np.ndarray,
    patch_id: str,
    bbox: tuple[int, int, int, int],
    *,
    glare_threshold: float = 0.97,
    trim_frac: float = 0.10,
) -> PatchMeasurement:
    """Sample patch center robustly, rejecting specular highlights/glare and computing Lab uncertainty."""
    x0, y0, x1, y1 = bbox
    crop = balanced_rgb01[y0:y1, x0:x1]
    if crop.size == 0:
        raise ValueError(f"Empty crop for patch {patch_id}: {bbox}")

    flat = crop.reshape(-1, 3)
    max_ch = np.max(flat, axis=1)
    glare_mask = max_ch >= glare_threshold
    glare_frac = float(np.mean(glare_mask))
    valid_px = flat[~glare_mask] if np.sum(~glare_mask) >= max(10, int(0.3 * len(flat))) else flat

    # Trimmed mean on luminance order to reject dust/edge outliers
    lum = 0.2126 * valid_px[:, 0] + 0.7152 * valid_px[:, 1] + 0.0722 * valid_px[:, 2]
    order = np.argsort(lum)
    k_trim = int(len(order) * trim_frac)
    kept_idx = order[k_trim : len(order) - k_trim] if len(order) - 2 * k_trim >= 4 else order
    kept = valid_px[kept_idx]

    lab_px = linear_rgb_to_lab(srgb_to_linear(kept))
    lab_mean = np.mean(lab_px, axis=0)
    lab_std = np.std(lab_px, axis=0)
    mean_rgb = np.mean(kept, axis=0)
    de76_unc = float(np.sqrt(np.sum(lab_std ** 2)))

    return PatchMeasurement(
        patch_id=patch_id,
        srgb_255=tuple(int(np.clip(round(v * 255.0), 0, 255)) for v in mean_rgb),
        lab_mean=(round(float(lab_mean[0]), 3), round(float(lab_mean[1]), 3), round(float(lab_mean[2]), 3)),
        lab_std=(round(float(lab_std[0]), 3), round(float(lab_std[1]), 3), round(float(lab_std[2]), 3)),
        de76_uncertainty=round(de76_unc, 3),
        glare_fraction=round(glare_frac, 4),
        glare_warning=bool(glare_frac > 0.08),
        n_valid_pixels=int(len(kept)),
    )


def extract_grid_coupon_photo(
    photo_path: str | Path,
    quad_corners_xy: list[tuple[float, float]],
    rows: int,
    cols: int,
    *,
    patch_ids: list[str] | None = None,
    thickness_mm_list: list[float] | None = None,
    white_ref_bbox: tuple[int, int, int, int] | None = None,
    out_csv_path: str | Path | None = None,
) -> dict[str, object]:
    """Full photo calibration extraction pipeline -> rectified grid patches + uncertainty + CSV."""
    raw = Image.open(photo_path).convert("RGB")
    rect_w, rect_h = 800, 600
    rect = perspective_rectify(raw, quad_corners_xy, out_size=(rect_w, rect_h))
    arr01 = np.asarray(rect, dtype=np.float64) / 255.0
    balanced, wb_info = apply_neutral_white_balance(arr01, white_ref_bbox=white_ref_bbox)

    cell_w = rect_w / cols
    cell_h = rect_h / rows
    measurements: list[PatchMeasurement] = []
    idx = 0
    for r in range(rows):
        for c in range(cols):
            pid = patch_ids[idx] if (patch_ids and idx < len(patch_ids)) else f"P_{r}_{c}"
            # Sample inner 50% of cell to avoid border shadow/bleed
            cx0 = int((c + 0.25) * cell_w)
            cx1 = int((c + 0.75) * cell_w)
            cy0 = int((r + 0.25) * cell_h)
            cy1 = int((r + 0.75) * cell_h)
            measurements.append(extract_patch_color_stats(balanced, pid, (cx0, cy0, cx1, cy1)))
            idx += 1

    if out_csv_path is not None:
        out_p = Path(out_csv_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with out_p.open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow([
                "patch_id", "modeled_white_mm", "measured_L_star", "measured_a_star",
                "measured_b_star", "measured_hex", "de76_uncertainty", "glare_warning",
            ])
            for k, m in enumerate(measurements):
                t_mm = thickness_mm_list[k] if (thickness_mm_list and k < len(thickness_mm_list)) else round(0.08 * k, 2)
                hx = f"#{m.srgb_255[0]:02X}{m.srgb_255[1]:02X}{m.srgb_255[2]:02X}"
                w.writerow([
                    m.patch_id, t_mm, m.lab_mean[0], m.lab_mean[1], m.lab_mean[2],
                    hx, m.de76_uncertainty, m.glare_warning,
                ])

    return {
        "source_photo": str(photo_path),
        "wb_and_lighting": wb_info,
        "patch_count": len(measurements),
        "glare_warnings_count": sum(1 for m in measurements if m.glare_warning),
        "mean_de76_uncertainty": round(float(np.mean([m.de76_uncertainty for m in measurements])), 3),
        "patches": [
            {
                "patch_id": m.patch_id,
                "lab_mean": m.lab_mean,
                "de76_uncertainty": m.de76_uncertainty,
                "glare_warning": m.glare_warning,
            }
            for m in measurements
        ],
    }
