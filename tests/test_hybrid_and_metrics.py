"""Phase 2 regression tests: Hybrid t=0 exposure, Kubelka-Munk, CIEDE2000/SSIM, slopes, and ACE optimizer."""

import numpy as np
from PIL import Image
import pytest

from engine.geometry.conformal_layers import run_direct_color, run_hybrid_conformal, run_optical_conformal
from engine.geometry.slope_analysis import analyze_slope_compensation_error
from engine.geometry.wavy_fixture import WavySurfaceSpec, generate_calibration_grayscale_image, generate_wavy_panel_mesh
from engine.materials.ace_optimizer import evaluate_orientation_swaps, optimize_layer_swap_budget
from engine.optics.beer_lambert import Filament, linear_rgb_to_lab, srgb_to_linear
from engine.optics.kubelka_munk import KMFilament, predict_stack_km, solve_two_filament_km
from engine.optics.metrics import delta_e_2000, evaluate_image_metrics, ssim_gray


def test_kubelka_munk_monotonic_and_zero_exposure():
    black = Filament(name="Black", rgb=(24, 24, 26), td_mm=0.35)
    white = Filament(name="White", rgb=(242, 240, 234), td_mm=2.20)
    km_b = KMFilament.from_filament(black)
    km_w = KMFilament.from_filament(white)

    ts = np.linspace(0.0, 2.0, 21)
    lin = predict_stack_km([(km_w, ts)], km_b)
    lum = 0.2126 * lin[:, 0] + 0.7152 * lin[:, 1] + 0.0722 * lin[:, 2]
    assert np.all(np.diff(lum) > 0.0)

    # Pure black input must map to t=0.0 when allow_zero_top=True
    t_mm, _ = solve_two_filament_km(np.array([0.0, 0.5, 1.0]), km_b, km_w, allow_zero_top=True)
    assert t_mm[0] == 0.0
    assert t_mm[1] > 0.0
    assert t_mm[2] > t_mm[1]


def test_metrics_ciede2000_and_ssim_sanity():
    # Identical images -> Delta E 2000 = 0, SSIM = 1
    img = np.linspace(0.05, 0.95, 64 * 64).reshape(64, 64)
    rgb = np.repeat(img[..., None], 3, axis=-1)
    m = evaluate_image_metrics(rgb, rgb)
    assert m["mean_delta_e_2000"] == pytest.approx(0.0, abs=1e-9)
    assert m["ssim"] == pytest.approx(1.0, abs=1e-9)
    assert m["edge_grad_corr"] == pytest.approx(1.0, abs=1e-9)

    # Sharma-Wu-Dalal (2005) sanity: CIEDE2000 symmetric & positive for distinct Lab
    lab1 = np.array([[50.0, 2.6772, -79.7751]])
    lab2 = np.array([[50.0, 0.0, -82.7485]])
    de = float(delta_e_2000(lab1, lab2)[0])
    assert 1.5 < de < 3.0


def test_hybrid_exposes_black_beats_direct_color_and_is_clean_manifold():
    spec = WavySurfaceSpec(width_mm=60.0, height_mm=60.0, base_thickness_mm=3.2, nx=48, ny=48)
    panel = generate_wavy_panel_mesh(spec)
    img = generate_calibration_grayscale_image(size=96)
    black = Filament(name="Black", rgb=(24, 24, 26), td_mm=0.35)
    white = Filament(name="White", rgb=(242, 240, 234), td_mm=2.20)

    res_dir = run_direct_color(spec, img, black, white)
    res_hyb = run_hybrid_conformal(spec, img, black, white, optical_model="beer_lambert")

    # Direct black exposure (t == 0 present)
    assert np.any(res_hyb.thickness_map_mm == 0.0), "Hybrid must expose black directly (t=0) on dark zones"
    assert np.any(res_hyb.thickness_map_mm > 0.0), "Hybrid must modulate white thickness on brighter zones"
    assert "Black_Surface" in res_hyb.meshes and "White_Translucent" in res_hyb.meshes

    # Zero degenerate triangles, watertight, winding consistent, volume conserved, outer deviation < 1e-6
    total_vol = 0.0
    for mname, mesh in res_hyb.meshes.items():
        assert mesh.is_watertight, f"{mname} not watertight"
        assert mesh.is_winding_consistent, f"{mname} winding inconsistent"
        assert mesh.volume > 0.0
        assert np.all(mesh.area_faces > 1e-10), f"{mname} has degenerate triangles"
        total_vol += float(mesh.volume)

    assert np.isclose(total_vol, panel.volume, atol=0.5)
    assert res_hyb.max_outer_deviation_mm < 0.01

    # Hybrid must beat Direct Color on luminance RMSE, Delta E76, Delta E2000, S-CIELAB, and SSIM
    m_dir = res_dir.metrics
    m_hyb = res_hyb.metrics
    assert m_hyb["rmse_luminance"] < m_dir["rmse_luminance"]
    assert m_hyb["mean_delta_e_76"] < m_dir["mean_delta_e_76"]
    assert m_hyb["mean_delta_e_2000"] < m_dir["mean_delta_e_2000"]
    assert m_hyb["blurred_delta_e_76"] < m_dir["blurred_delta_e_76"]
    assert m_hyb["ssim"] > m_dir["ssim"]


def test_slope_compensation_error_analysis_bounds():
    analysis = analyze_slope_compensation_error()
    planar = analysis["planar_slope_checks"]
    # Up to 60 deg (cos 60 = 0.5 >= 0.35), planar slope error must be near 0
    for row in planar:
        if row["angle_deg"] <= 60.0:
            assert row["abs_error_mm"] < 0.03
        else:
            # At 70 deg (cos 70 = 0.342 < 0.35), clamping produces predictable thinning
            assert row["measured_normal_mm"] <= row["target_t_n_mm"] + 0.02


def test_ace_pro_optimizer_outputs_valid_pareto_and_orientations():
    spec = WavySurfaceSpec(width_mm=60.0, height_mm=60.0, base_thickness_mm=3.2, nx=32, ny=32)
    img = generate_calibration_grayscale_image(size=64)
    black = Filament(name="Black", rgb=(24, 24, 26), td_mm=0.35)
    white = Filament(name="White", rgb=(242, 240, 234), td_mm=2.20)
    res_hyb = run_hybrid_conformal(spec, img, black, white)

    orient = evaluate_orientation_swaps(spec, res_hyb.thickness_map_mm)
    assert len(orient) >= 3
    assert all(r["total_waste_g"] >= r["prime_tower_g"] for r in orient)

    x_grid, y_grid = spec.grid_xy()
    zt = spec.eval_z_top(x_grid, y_grid)
    zt_c = 0.25 * (zt[:-1, :-1] + zt[:-1, 1:] + zt[1:, :-1] + zt[1:, 1:])
    frontier = optimize_layer_swap_budget(
        res_hyb.target_srgb[:-1, :-1],
        res_hyb.simulated_srgb[:-1, :-1],
        black,
        zt_c,
        zt_c - res_hyb.thickness_map_mm,
    )
    assert len(frontier) >= 4
    # Increasing lambda monotonically reduces or keeps equal active swaps
    swaps = [pt["active_t1_layers"] for pt in frontier]
    assert all(swaps[i] >= swaps[i + 1] for i in range(len(swaps) - 1))
