"""Mathematical and optical simulation tests for Beer-Lambert filament model."""

import numpy as np
import pytest

from engine.optics.beer_lambert import (
    Filament,
    delta_e_76,
    linear_rgb_to_lab,
    predict_stack_linear_rgb,
    solve_two_filament_thickness,
    srgb_to_linear,
)


def test_beer_lambert_monotonic_luminance():
    black = Filament(name="Black", rgb=(20, 20, 20), td_mm=0.35)
    white = Filament(name="White", rgb=(245, 245, 245), td_mm=2.20)
    thicknesses = np.linspace(0.0, 2.0, 25)
    lin = predict_stack_linear_rgb([(white, thicknesses)], black)
    lum = 0.2126 * lin[:, 0] + 0.7152 * lin[:, 1] + 0.0722 * lin[:, 2]
    assert np.all(np.diff(lum) > 0.0), "Luminance must increase monotonically with white thickness"
    assert np.isclose(lum[0], black.luminance, atol=1e-6)
    assert lum[-1] > 0.85 * white.luminance


def test_solve_two_filament_quantized_and_bounded():
    black = Filament(name="Black", rgb=(24, 24, 26), td_mm=0.35)
    white = Filament(name="White", rgb=(242, 240, 234), td_mm=2.20)
    gray = np.linspace(0.0, 1.0, 64)
    t_mm, sim_srgb = solve_two_filament_thickness(
        gray,
        base_black=black,
        top_white=white,
        layer_height_mm=0.08,
        min_top_mm=0.08,
        max_top_mm=1.60,
        allow_zero_top=False,
    )
    assert t_mm.shape == (64,)
    assert sim_srgb.shape == (64, 3)
    assert np.all(t_mm >= 0.08 - 1e-9)
    assert np.all(t_mm <= 1.60 + 1e-9)
    # Every thickness is an exact multiple of 0.08 mm
    steps = np.round(t_mm / 0.08)
    assert np.allclose(t_mm, steps * 0.08, atol=1e-9)


def test_cielab_delta_e_zero_for_identical_colors():
    lin = srgb_to_linear(np.array([[0.5, 0.5, 0.5]]))
    lab = linear_rgb_to_lab(lin)
    de = delta_e_76(lab, lab)
    assert float(de[0]) == pytest.approx(0.0, abs=1e-9)
