"""Comprehensive optical & perceptual quality metrics for SurfaceForge.

Implements:
- Linear luminance RMSE
- CIE76 Delta E (mean and p95)
- CIEDE2000 Delta E (Sharma, Wu, Dalal 2005 exact formulation)
- S-CIELAB-lite blurred Delta E (Gaussian linear-light low-pass)
- Structural Similarity Index (SSIM) on luminance/grayscale
- Sobel edge-preservation score (gradient correlation & gradient RMSE)
"""

from __future__ import annotations

import math
import numpy as np
from scipy.ndimage import gaussian_filter, sobel

from engine.optics.beer_lambert import delta_e_76, linear_rgb_to_lab, srgb_to_linear


def delta_e_2000(lab1: np.ndarray, lab2: np.ndarray, kl: float = 1.0, kc: float = 1.0, kh: float = 1.0) -> np.ndarray:
    """Compute exact CIEDE2000 color difference between two CIELAB arrays (..., 3)."""
    l1, a1, b1 = lab1[..., 0], lab1[..., 1], lab1[..., 2]
    l2, a2, b2 = lab2[..., 0], lab2[..., 1], lab2[..., 2]

    c1 = np.hypot(a1, b1)
    c2 = np.hypot(a2, b2)
    c_bar = 0.5 * (c1 + c2)
    c_bar7 = c_bar**7
    g = 0.5 * (1.0 - np.sqrt(c_bar7 / (c_bar7 + 25.0**7)))

    a1p = (1.0 + g) * a1
    a2p = (1.0 + g) * a2
    c1p = np.hypot(a1p, b1)
    c2p = np.hypot(a2p, b2)

    h1p = np.degrees(np.arctan2(b1, a1p)) % 360.0
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360.0

    dl_p = l2 - l1
    dc_p = c2p - c1p

    c_prod = c1p * c2p
    dh_raw = h2p - h1p
    dh_p = np.where(
        c_prod == 0.0,
        0.0,
        np.where(np.abs(dh_raw) <= 180.0, dh_raw, np.where(dh_raw > 180.0, dh_raw - 360.0, dh_raw + 360.0)),
    )
    dH_p = 2.0 * np.sqrt(c_prod) * np.sin(np.radians(0.5 * dh_p))

    l_bar_p = 0.5 * (l1 + l2)
    c_bar_p = 0.5 * (c1p + c2p)

    h_sum = h1p + h2p
    h_bar_p = np.where(
        c_prod == 0.0,
        h_sum,
        np.where(
            np.abs(h1p - h2p) <= 180.0,
            0.5 * h_sum,
            np.where(h_sum < 360.0, 0.5 * (h_sum + 360.0), 0.5 * (h_sum - 360.0)),
        ),
    )

    t = (
        1.0
        - 0.17 * np.cos(np.radians(h_bar_p - 30.0))
        + 0.24 * np.cos(np.radians(2.0 * h_bar_p))
        + 0.32 * np.cos(np.radians(3.0 * h_bar_p + 6.0))
        - 0.20 * np.cos(np.radians(4.0 * h_bar_p - 63.0))
    )

    d_theta = 30.0 * np.exp(-(((h_bar_p - 275.0) / 25.0) ** 2))
    c_bar_p7 = c_bar_p**7
    r_c = 2.0 * np.sqrt(c_bar_p7 / (c_bar_p7 + 25.0**7))

    l_term = (l_bar_p - 50.0) ** 2
    s_l = 1.0 + (0.015 * l_term) / np.sqrt(20.0 + l_term)
    s_c = 1.0 + 0.045 * c_bar_p
    s_h = 1.0 + 0.015 * c_bar_p * t
    r_t = -np.sin(np.radians(2.0 * d_theta)) * r_c

    dl_s = dl_p / (kl * s_l)
    dc_s = dc_p / (kc * s_c)
    dh_s = dH_p / (kh * s_h)
    return np.sqrt(np.maximum(dl_s**2 + dc_s**2 + dh_s**2 + r_t * dc_s * dh_s, 0.0))


def ssim_gray(img1: np.ndarray, img2: np.ndarray, sigma: float = 1.5, data_range: float = 1.0) -> float:
    """Compute global mean SSIM between two 2D images in [0, data_range]."""
    x = np.asarray(img1, dtype=np.float64)
    y = np.asarray(img2, dtype=np.float64)
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2

    mu_x = gaussian_filter(x, sigma=sigma, mode="nearest")
    mu_y = gaussian_filter(y, sigma=sigma, mode="nearest")
    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y

    sig_x2 = np.maximum(gaussian_filter(x * x, sigma=sigma, mode="nearest") - mu_x2, 0.0)
    sig_y2 = np.maximum(gaussian_filter(y * y, sigma=sigma, mode="nearest") - mu_y2, 0.0)
    sig_xy = gaussian_filter(x * y, sigma=sigma, mode="nearest") - mu_xy

    num = (2.0 * mu_xy + c1) * (2.0 * sig_xy + c2)
    den = (mu_x2 + mu_y2 + c1) * (sig_x2 + sig_y2 + c2)
    ssim_map = num / np.maximum(den, 1e-12)
    return float(np.mean(ssim_map))


def edge_preservation_score(target_gray: np.ndarray, sim_gray: np.ndarray) -> dict[str, float]:
    """Measure edge preservation using Sobel gradient magnitude correlation and RMSE."""
    t = np.asarray(target_gray, dtype=np.float64)
    s = np.asarray(sim_gray, dtype=np.float64)
    gt = np.hypot(sobel(t, axis=0), sobel(t, axis=1))
    gs = np.hypot(sobel(s, axis=0), sobel(s, axis=1))

    gt_flat = gt.ravel()
    gs_flat = gs.ravel()
    std_t = float(np.std(gt_flat))
    std_s = float(np.std(gs_flat))
    if std_t < 1e-12 or std_s < 1e-12:
        corr = 0.0
    else:
        corr = float(np.corrcoef(gt_flat, gs_flat)[0, 1])
    grad_rmse = float(np.sqrt(np.mean((gt_flat - gs_flat) ** 2)))
    return {
        "edge_grad_corr": corr,
        "edge_grad_rmse": grad_rmse,
    }


def evaluate_image_metrics(
    target_srgb: np.ndarray,
    sim_srgb: np.ndarray,
    blur_sigma_px: float = 1.5,
) -> dict[str, float]:
    """Compute the full Phase 2 metric suite between target and simulated sRGB (H, W, 3)."""
    t_srgb = np.clip(np.asarray(target_srgb, dtype=np.float64), 0.0, 1.0)
    s_srgb = np.clip(np.asarray(sim_srgb, dtype=np.float64), 0.0, 1.0)
    if t_srgb.ndim == 2:
        t_srgb = np.repeat(t_srgb[..., None], 3, axis=-1)
    if s_srgb.ndim == 2:
        s_srgb = np.repeat(s_srgb[..., None], 3, axis=-1)

    t_lin = srgb_to_linear(t_srgb)
    s_lin = srgb_to_linear(s_srgb)

    t_lab = linear_rgb_to_lab(t_lin)
    s_lab = linear_rgb_to_lab(s_lin)

    de76 = delta_e_76(t_lab, s_lab)
    de00 = delta_e_2000(t_lab, s_lab)

    t_blur = gaussian_filter(t_lin, sigma=(blur_sigma_px, blur_sigma_px, 0.0), mode="nearest")
    s_blur = gaussian_filter(s_lin, sigma=(blur_sigma_px, blur_sigma_px, 0.0), mode="nearest")
    t_blur_lab = linear_rgb_to_lab(t_blur)
    s_blur_lab = linear_rgb_to_lab(s_blur)
    de76_blur = delta_e_76(t_blur_lab, s_blur_lab)
    de00_blur = delta_e_2000(t_blur_lab, s_blur_lab)

    t_lum = 0.2126 * t_lin[..., 0] + 0.7152 * t_lin[..., 1] + 0.0722 * t_lin[..., 2]
    s_lum = 0.2126 * s_lin[..., 0] + 0.7152 * s_lin[..., 1] + 0.0722 * s_lin[..., 2]
    rmse_lum = float(np.sqrt(np.mean((t_lum - s_lum) ** 2)))

    t_gray = 0.2126 * t_srgb[..., 0] + 0.7152 * t_srgb[..., 1] + 0.0722 * t_srgb[..., 2]
    s_gray = 0.2126 * s_srgb[..., 0] + 0.7152 * s_srgb[..., 1] + 0.0722 * s_srgb[..., 2]

    ssim_val = ssim_gray(t_gray, s_gray)
    edge_stats = edge_preservation_score(t_gray, s_gray)

    return {
        "rmse_luminance": rmse_lum,
        "mean_delta_e_76": float(np.mean(de76)),
        "p95_delta_e_76": float(np.percentile(de76, 95)),
        "mean_delta_e_2000": float(np.mean(de00)),
        "p95_delta_e_2000": float(np.percentile(de00, 95)),
        "blurred_delta_e_76": float(np.mean(de76_blur)),
        "blurred_delta_e_2000": float(np.mean(de00_blur)),
        "ssim": ssim_val,
        "edge_grad_corr": edge_stats["edge_grad_corr"],
        "edge_grad_rmse": edge_stats["edge_grad_rmse"],
    }
