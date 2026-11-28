"""Beer-Lambert front-lit optical filament painting model and CIELAB metrics.

Models multi-layer translucent filament stacks over an opaque or semi-opaque
substrate under front illumination, using double-pass Beer-Lambert attenuation.

Physical model notes:
- For a top layer of thickness ``t`` (mm) with attenuation coefficient ``alpha`` (1/mm)
  over a substrate of reflectance ``R_sub``:
      T(t) = exp(-2 * alpha * t)
      R_eff(t) = R_top * (1 - T(t)) + R_sub * T(t)
  where ``alpha = ln(100) / TD`` (so at thickness ``t = TD``, single-pass
  transmission drops to 1%, i.e., ``exp(-alpha * TD) = 0.01``).
- Double-pass (``2 * t``) approximates light entering the translucent layer,
  reflecting off the substrate, and exiting through the same layer.
- Limitation vs full Kubelka-Munk: ignores internal scattering albedo of the
  translucent filament separately from absorption; calibrated per-filament TD
  compensates empirically for standard PLA/PETG filaments.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Filament:
    """Filament optical and physical specification."""

    name: str
    rgb: tuple[int, int, int]
    td_mm: float
    min_thickness_mm: float = 0.08
    max_thickness_mm: float = 1.60

    @property
    def linear_rgb(self) -> np.ndarray:
        srgb = np.asarray(self.rgb, dtype=np.float64) / 255.0
        return srgb_to_linear(srgb)

    @property
    def luminance(self) -> float:
        lin = self.linear_rgb
        return float(0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2])

    @property
    def alpha(self) -> float:
        if self.td_mm <= 0.0:
            raise ValueError(f"Transmission distance must be positive, got {self.td_mm}")
        return math.log(100.0) / self.td_mm


def srgb_to_linear(srgb: np.ndarray) -> np.ndarray:
    """Convert sRGB values in [0, 1] to linear-light RGB."""
    arr = np.clip(np.asarray(srgb, dtype=np.float64), 0.0, 1.0)
    return np.where(arr <= 0.04045, arr / 12.92, ((arr + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(linear: np.ndarray) -> np.ndarray:
    """Convert linear-light RGB in [0, 1] to sRGB."""
    arr = np.clip(np.asarray(linear, dtype=np.float64), 0.0, 1.0)
    return np.where(arr <= 0.0031308, arr * 12.92, 1.055 * (arr ** (1.0 / 2.4)) - 0.055)


def linear_rgb_to_lab(linear_rgb: np.ndarray) -> np.ndarray:
    """Convert linear RGB (..., 3) to CIELAB (D65/2-deg)."""
    rgb = np.asarray(linear_rgb, dtype=np.float64)
    # sRGB D65 matrix
    m = np.array(
        [
            [0.4124564, 0.3575761, 0.1804375],
            [0.2126729, 0.7151522, 0.0721750],
            [0.0193339, 0.1191920, 0.9503041],
        ],
        dtype=np.float64,
    )
    xyz = rgb @ m.T
    # D65 white point
    xn, yn, zn = 0.95047, 1.00000, 1.08883
    xyz_scaled = xyz / np.array([xn, yn, zn], dtype=np.float64)

    delta = 6.0 / 29.0
    delta3 = delta**3
    f = np.where(
        xyz_scaled > delta3,
        np.cbrt(np.maximum(xyz_scaled, 0.0)),
        xyz_scaled / (3.0 * delta * delta) + 4.0 / 29.0,
    )
    L = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


def delta_e_76(lab1: np.ndarray, lab2: np.ndarray) -> np.ndarray:
    """Compute CIE76 Delta E between two CIELAB arrays."""
    diff = np.asarray(lab1, dtype=np.float64) - np.asarray(lab2, dtype=np.float64)
    return np.sqrt(np.sum(diff * diff, axis=-1))


def predict_stack_linear_rgb(
    layers: list[tuple[Filament, np.ndarray]],
    base_filament: Filament,
) -> np.ndarray:
    """Simulate front-lit linear RGB for an ordered stack of filament layers.

    Args:
        layers: Bottom-to-top list of ``(filament, thickness_mm_array)``.
        base_filament: Opaque bottom substrate filament.

    Returns:
        Predicted linear RGB array of shape ``(..., 3)``.
    """
    if not layers:
        return base_filament.linear_rgb

    ref_shape = np.asarray(layers[0][1], dtype=np.float64).shape
    r_eff = np.broadcast_to(base_filament.linear_rgb, (*ref_shape, 3)).copy()

    for filament, thickness in layers:
        t = np.maximum(np.asarray(thickness, dtype=np.float64), 0.0)
        trans = np.exp(-2.0 * filament.alpha * t)[..., None]
        r_top = filament.linear_rgb
        # Zero thickness means no layer deposited -> pure substrate below
        r_eff = np.where(t[..., None] > 0.0, r_top * (1.0 - trans) + r_eff * trans, r_eff)
    return r_eff


def solve_two_filament_thickness(
    target_gray_srgb: np.ndarray,
    base_black: Filament,
    top_white: Filament,
    layer_height_mm: float = 0.08,
    min_top_mm: float = 0.08,
    max_top_mm: float | None = None,
    allow_zero_top: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Invert the 2-filament Beer-Lambert model for grayscale images.

    Maps sRGB grayscale values in [0, 1] to quantized top-filament thicknesses
    ``t_mm`` and returns ``(t_mm, simulated_srgb_rgb)``.

    When ``allow_zero_top=False``, thickness is clamped to ``[min_top_mm, max_top_mm]``
    so the top white shell remains geometrically continuous everywhere (preserving
    the outer curved surface without pinholes).
    """
    if max_top_mm is None:
        max_top_mm = top_white.max_thickness_mm

    target_srgb = np.clip(np.asarray(target_gray_srgb, dtype=np.float64), 0.0, 1.0)
    target_lin = srgb_to_linear(target_srgb)

    r_sub = base_black.luminance
    r_top = top_white.luminance
    if r_top <= r_sub:
        raise ValueError("Top filament must have higher luminance than base filament.")

    # Candidate discrete thickness levels aligned to layer_height_mm
    n_min = 0 if allow_zero_top else max(1, int(round(min_top_mm / layer_height_mm)))
    n_max = max(n_min, int(round(max_top_mm / layer_height_mm)))
    levels = np.arange(n_min, n_max + 1, dtype=np.float64) * layer_height_mm
    if not allow_zero_top and levels[0] < min_top_mm:
        levels[0] = min_top_mm

    # Predict linear RGB and luminance for every candidate level
    level_lin_rgb = predict_stack_linear_rgb([(top_white, levels)], base_black)
    level_lum = (
        0.2126 * level_lin_rgb[:, 0]
        + 0.7152 * level_lin_rgb[:, 1]
        + 0.0722 * level_lin_rgb[:, 2]
    )

    # Match in perceptual CIELAB L* (or Euclidean linear/Lab) for smooth visual tone
    target_rgb_3 = np.repeat(target_lin[..., None], 3, axis=-1)
    target_lab = linear_rgb_to_lab(target_rgb_3)
    level_lab = linear_rgb_to_lab(level_lin_rgb)

    # Nearest level in L* (since neutral grayscale has a*~0, b*~0)
    diff = np.abs(target_lab[..., 0:1] - level_lab[:, 0])
    best_idx = np.argmin(diff, axis=-1)

    t_out = levels[best_idx]
    sim_lin = level_lin_rgb[best_idx]
    sim_srgb = linear_to_srgb(sim_lin)
    return t_out, sim_srgb
