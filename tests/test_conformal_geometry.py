"""Geometric tests for wavy fixture and all three conformal painting approaches."""

import numpy as np

from engine.geometry.conformal_layers import (
    run_direct_color,
    run_optical_conformal,
    run_spatial_dithering,
)
from engine.geometry.wavy_fixture import (
    WavySurfaceSpec,
    generate_calibration_grayscale_image,
    generate_wavy_panel_mesh,
)
from engine.optics.beer_lambert import Filament


def _make_fixtures():
    spec = WavySurfaceSpec(width_mm=60.0, height_mm=60.0, base_thickness_mm=3.2, nx=48, ny=48)
    img = generate_calibration_grayscale_image(size=96)
    black = Filament(name="Black", rgb=(24, 24, 26), td_mm=0.35)
    white = Filament(name="White", rgb=(242, 240, 234), td_mm=2.20)
    return spec, img, black, white


def test_wavy_panel_is_watertight_manifold():
    spec, _, _, _ = _make_fixtures()
    panel = generate_wavy_panel_mesh(spec)
    assert panel.is_watertight
    assert panel.is_winding_consistent
    assert panel.volume > 0.0
    expected_approx_vol = spec.width_mm * spec.height_mm * spec.base_thickness_mm
    assert np.isclose(panel.volume, expected_approx_vol, rtol=0.02)


def test_optical_conformal_preserves_outer_surface_and_volume():
    spec, img, black, white = _make_fixtures()
    panel = generate_wavy_panel_mesh(spec)
    res = run_optical_conformal(spec, img, black, white)

    assert res.max_outer_deviation_mm < 1e-6
    for name, mesh in res.meshes.items():
        assert mesh.is_watertight, f"{name} is not watertight"
        assert mesh.is_winding_consistent, f"{name} winding inconsistent"
        assert mesh.volume > 0.0

    total_vol = sum(m.volume for m in res.meshes.values())
    assert np.isclose(total_vol, panel.volume, atol=1e-2)


def test_direct_color_and_dithering_watertight_and_volume_conserving():
    spec, img, black, white = _make_fixtures()
    panel = generate_wavy_panel_mesh(spec)

    for runner in (run_direct_color, run_spatial_dithering):
        res = runner(spec, img, black, white)
        for name, mesh in res.meshes.items():
            assert mesh.is_watertight, f"{res.name}:{name} not watertight"
            assert mesh.volume > 0.0
        total_vol = sum(m.volume for m in res.meshes.values())
        assert np.isclose(total_vol, panel.volume, rtol=1e-3), f"{res.name} volume drift"
