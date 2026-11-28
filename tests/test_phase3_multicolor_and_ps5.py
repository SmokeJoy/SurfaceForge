"""Phase 3 regression tests: PS5 real patch extraction, Jason & Lucia Hybrid, 8-slot multicolor LUT, and optical fitting."""

import csv
import numpy as np
from PIL import Image
import pytest

from calibration.fit_optical_params import fit_beer_lambert_td, fit_from_csv, fit_kubelka_munk_ks
from engine.geometry.conformal_layers import run_hybrid_conformal
from engine.geometry.ps5_patch import DEFAULT_PS5_OPPOSTA_SUP, extract_ps5_cover_patch
from engine.geometry.wavy_fixture import WavySurfaceSpec
from engine.optics.beer_lambert import Filament, linear_rgb_to_lab, predict_stack_linear_rgb
from engine.optics.multifilament import (
    build_multifilament_gamut,
    default_vice_city_8_palette,
    run_multicolor_hybrid_conformal,
)


@pytest.mark.skipif(not DEFAULT_PS5_OPPOSTA_SUP.is_file(), reason="PS5 reference mesh not available")
def test_ps5_cover_patch_extraction_and_hybrid_jason_lucia():
    spec, stats = extract_ps5_cover_patch(nx=48, ny=48)
    assert stats["ray_hit_coverage_pct"] >= 99.0
    assert 2.2 <= stats["wall_thickness_median_mm"] <= 3.5

    img = Image.new("L", (64, 64))
    arr = np.tile(np.linspace(0, 255, 64, dtype=np.uint8), (64, 1))
    img = Image.fromarray(arr, mode="L")
    black = Filament("Black", (24, 24, 26), td_mm=0.35)
    white = Filament("White", (242, 240, 234), td_mm=2.20)

    res = run_hybrid_conformal(spec, img, black, white, layer_height_mm=0.08, optical_model="beer_lambert")
    assert res.max_outer_deviation_mm < 0.01
    for mname, mesh in res.meshes.items():
        assert mesh.is_watertight, f"{mname} not watertight"
        assert mesh.is_winding_consistent
        assert np.all(mesh.area_faces > 1e-10)


def test_8slot_multicolor_engine_beats_direct_and_respects_budget():
    palette = default_vice_city_8_palette()
    gamut_bl = build_multifilament_gamut(palette, model="beer_lambert", layer_height_mm=0.12, max_top_layers=5)
    gamut_km = build_multifilament_gamut(palette, model="kubelka_munk", layer_height_mm=0.12, max_top_layers=5)
    assert len(gamut_bl.srgb) == len(gamut_km.srgb) > 8

    # Synthetic gradient spanning turquoise -> purple -> pink -> orange -> yellow + black/white
    yy, xx = np.mgrid[0:64, 0:64].astype(np.float64)
    u = xx / 63.0
    v = yy / 63.0
    rgb = np.stack([u, 0.5 * (1.0 - v) + 0.5 * u, 1.0 - u], axis=-1)
    img = Image.fromarray(np.round(rgb * 255.0).astype(np.uint8), mode="RGB")

    spec = WavySurfaceSpec(width_mm=50.0, height_mm=50.0, base_thickness_mm=3.0, nx=32, ny=32)
    res_dir = run_multicolor_hybrid_conformal(spec, img, palette, max_top_layers=0, selective_dither_de=0.0)
    res_hyb = run_multicolor_hybrid_conformal(spec, img, palette, model="beer_lambert", layer_height_mm=0.12, max_top_layers=5)

    assert len(res_hyb.used_filament_indices) <= 8
    assert res_hyb.max_outer_deviation_mm < 0.01
    for mname, (mesh, f_idx) in res_hyb.meshes.items():
        assert 0 <= f_idx < 8
        assert mesh.is_watertight, f"{mname} not watertight"
        assert np.all(mesh.area_faces > 1e-10)

    # 8-color optical layering must reduce Delta E 2000 vs 8-color direct solid quantization
    assert res_hyb.metrics["mean_delta_e_2000"] < res_dir.metrics["mean_delta_e_2000"]


def test_optical_fitting_recovers_synthetic_parameters(tmp_path):
    true_td = 3.10
    base = Filament("Base", (24, 24, 26), td_mm=0.35)
    top = Filament("Top", (242, 240, 234), td_mm=true_td)
    ts = np.array([0.08, 0.16, 0.24, 0.32, 0.48, 0.64, 0.96, 1.28])
    lab_true = linear_rgb_to_lab(predict_stack_linear_rgb([(top, ts)], base))

    csv_p = tmp_path / "meas.csv"
    with csv_p.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["patch_id", "modeled_white_mm", "measured_L_star", "measured_a_star", "measured_b_star"])
        for i, (t, lab) in enumerate(zip(ts, lab_true)):
            w.writerow([f"P{i}", f"{t:.3f}", f"{lab[0]:.3f}", f"{lab[1]:.3f}", f"{lab[2]:.3f}"])

    out = fit_from_csv(csv_p)
    assert out["beer_lambert"]["fitted_td_mm"] == pytest.approx(true_td, abs=0.05)
    assert out["beer_lambert"]["rmse_delta_e_76"] < 0.25
    assert out["kubelka_munk"]["rmse_delta_e_76"] < 4.0

    # Also verify exact Kubelka-Munk K/S recovery on KM-generated data
    from engine.optics.kubelka_munk import KMFilament, predict_stack_km

    km_b = KMFilament.from_filament(base)
    km_w = KMFilament.from_filament(Filament("NeutralWhite", (240, 240, 240), td_mm=2.5))
    lab_km = linear_rgb_to_lab(predict_stack_km([(km_w, ts)], km_b))
    km_res = fit_kubelka_munk_ks(ts, lab_km, base_rgb=base.rgb, top_rgb=(240, 240, 240))
    assert km_res["rmse_delta_e_76"] < 0.25
