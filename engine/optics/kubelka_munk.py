"""Two-flux Kubelka-Munk optical model for front-lit translucent filament stacks.

Clean-room implementation of the Kubelka-Munk two-flux layer equations
(Kubelka 1948 / StackForge spectral equations, MIT):
    a = 1 + K/S,  b = sqrt(a^2 - 1) = sqrt(q*(q+2)),  x = b * S * h
    R0 = tanh(x) / (a * tanh(x) + b)   [limit S->0 handled continuously]
    T  = sech(x) / (a * tanh(x) + b)
    R_over = R0 + T^2 * Rg / (1 - R0 * Rg)

Supports both 3-channel (linear RGB effective K, S fitted from RGB + TD) and
arbitrary N-band spectral stacks (e.g. 36 bands 380-730 nm).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from engine.optics.beer_lambert import (
    Filament,
    linear_rgb_to_lab,
    linear_to_srgb,
    srgb_to_linear,
)

S_MIN = 1e-9


@dataclass(frozen=True)
class KMFilament:
    """Filament optical specification in Kubelka-Munk (K, S) space (3-channel or spectral)."""

    name: str
    rgb: tuple[int, int, int]
    td_mm: float
    K: np.ndarray  # shape (C,) absorption (1/mm)
    S: np.ndarray  # shape (C,) scattering (1/mm)
    min_thickness_mm: float = 0.08
    max_thickness_mm: float = 1.60

    @classmethod
    def from_filament(
        cls,
        filament: Filament,
        scatter_strength: float = 0.85,
    ) -> "KMFilament":
        """Derive physically consistent effective (K, S) per RGB channel from (RGB, TD).

        For an infinitely thick layer:
            R_inf = 1 + q - sqrt(q*(q+2))  =>  q = K/S = (1 - R_inf)^2 / (2 * R_inf)
        And at thickness t = TD, two-way backing visibility drops to ~0.01:
            b * S * TD ~ ln(20) * scatter_strength  (calibrated to match TD opacity)
        """
        r_inf = np.clip(filament.linear_rgb, 1e-3, 0.995)
        q = (1.0 - r_inf) ** 2 / (2.0 * r_inf)
        b = np.sqrt(q * (q + 2.0))
        # Ensure S remains positive even for very bright whites (small q, small b)
        # Solve S so that backing(K, S, TD) <= 0.01 (approx exp(-2*b*S*TD) ~ 0.01)
        # Using empirical effective attenuation scale ln(100)/(2*TD) modulated by scatter_strength
        alpha_eff = math.log(100.0) / max(filament.td_mm, 1e-4)
        # For high scattering white, S dominates; for dark black, K dominates.
        s_vec = np.maximum(scatter_strength * alpha_eff / np.maximum(b, 0.35), 0.15)
        k_vec = q * s_vec
        return cls(
            name=filament.name,
            rgb=filament.rgb,
            td_mm=filament.td_mm,
            K=k_vec,
            S=s_vec,
            min_thickness_mm=filament.min_thickness_mm,
            max_thickness_mm=filament.max_thickness_mm,
        )

    @property
    def infinite_reflectance(self) -> np.ndarray:
        return r_infinity(self.K, self.S)


def r_infinity(K: np.ndarray, S: np.ndarray) -> np.ndarray:
    """Reflectance of an infinitely thick layer."""
    k = np.maximum(np.asarray(K, dtype=np.float64), 0.0)
    s = np.maximum(np.asarray(S, dtype=np.float64), S_MIN)
    q = k / s
    return 1.0 + q - np.sqrt(q * (q + 2.0))


def layer_rt(
    K: np.ndarray,
    S: np.ndarray,
    h: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute intrinsic reflectance R0 and single-pass transmittance T for thickness h (mm).

    Supports broadcasting between ``K, S`` of shape ``(C,)`` and ``h`` of shape ``(..., 1)``
    or scalar. Stable in the pure-absorber limit ``S -> 0``.
    """
    k = np.maximum(np.asarray(K, dtype=np.float64), 0.0)
    s = np.maximum(np.asarray(S, dtype=np.float64), S_MIN)
    h_arr = np.maximum(np.asarray(h, dtype=np.float64), 0.0)

    q = k / s
    a = 1.0 + q
    b = np.sqrt(q * (q + 2.0))
    x = b * s * h_arr
    th = np.tanh(x)
    tb = np.where(b > 1e-7, th / np.where(b > 1e-7, b, 1.0), s * h_arr)
    # Numerically stable sech(x) = 2*exp(-x)/(1+exp(-2x))
    sech = 2.0 * np.exp(-x) / (1.0 + np.exp(-2.0 * x))
    den = a * tb + 1.0
    r0 = tb / den
    t_pass = sech / den
    return r0, t_pass


def over_background(rg: np.ndarray, r0: np.ndarray, t_pass: np.ndarray) -> np.ndarray:
    """Reflectance of layer (R0, T) over substrate reflectance Rg."""
    rg_arr = np.asarray(rg, dtype=np.float64)
    return r0 + (t_pass * t_pass) * rg_arr / np.maximum(1.0 - r0 * rg_arr, 1e-12)


def predict_stack_km(
    layers: list[tuple[KMFilament, np.ndarray]],
    base_filament: KMFilament,
) -> np.ndarray:
    """Predict linear RGB reflectance for a bottom-up Kubelka-Munk filament stack."""
    base_r = np.clip(srgb_to_linear(np.asarray(base_filament.rgb, dtype=np.float64) / 255.0), 0.0, 1.0)
    if not layers:
        return base_r

    ref_shape = np.asarray(layers[0][1], dtype=np.float64).shape
    c = base_filament.K.shape[0]
    rg = np.broadcast_to(base_r, (*ref_shape, c)).copy()

    for fil, thickness in layers:
        t = np.maximum(np.asarray(thickness, dtype=np.float64), 0.0)[..., None]
        r0, t_pass = layer_rt(fil.K, fil.S, t)
        r_layer = over_background(rg, r0, t_pass)
        rg = np.where(t > 0.0, r_layer, rg)
    return rg


def solve_two_filament_km(
    target_gray_srgb: np.ndarray,
    base_black: KMFilament,
    top_white: KMFilament,
    layer_height_mm: float = 0.08,
    min_top_mm: float = 0.08,
    max_top_mm: float | None = None,
    allow_zero_top: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve quantized top-filament thickness (mm) under Kubelka-Munk model.

    When ``allow_zero_top=True`` (Hybrid mode), candidate thickness level ``0.0 mm``
    is included so pure dark tones directly expose the black substrate.
    """
    if max_top_mm is None:
        max_top_mm = top_white.max_thickness_mm

    target_srgb = np.clip(np.asarray(target_gray_srgb, dtype=np.float64), 0.0, 1.0)
    target_lin = srgb_to_linear(target_srgb)

    n_min = max(1, int(round(min_top_mm / layer_height_mm)))
    n_max = max(n_min, int(round(max_top_mm / layer_height_mm)))
    pos_levels = np.arange(n_min, n_max + 1, dtype=np.float64) * layer_height_mm
    if pos_levels[0] < min_top_mm:
        pos_levels[0] = min_top_mm

    levels = np.concatenate([[0.0], pos_levels]) if allow_zero_top else pos_levels

    level_lin_rgb = predict_stack_km([(top_white, levels)], base_black)
    target_rgb_3 = np.repeat(target_lin[..., None], 3, axis=-1)
    target_lab = linear_rgb_to_lab(target_rgb_3)
    level_lab = linear_rgb_to_lab(level_lin_rgb)

    diff = np.abs(target_lab[..., 0:1] - level_lab[:, 0])
    best_idx = np.argmin(diff, axis=-1)

    t_out = levels[best_idx]
    sim_lin = level_lin_rgb[best_idx]
    sim_srgb = linear_to_srgb(sim_lin)
    return t_out, sim_srgb
