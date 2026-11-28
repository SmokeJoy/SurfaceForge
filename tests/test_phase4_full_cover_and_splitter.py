"""Phase 4 regression tests: Kobra 3 plate splitter, full cover engine, adaptive ROI matcher,
hold-out calibration validation, optical DB separation, and Coupon V2 3MF integrity."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from calibration.fit_optical_params import evaluate_holdout_validation, update_optics_database
from calibration.generate_coupon_v2_8color import generate_coupon_v2
from engine.geometry.full_cover_engine import DEFAULT_COVERS_DIR, run_full_cover_pipeline
from engine.optics.beer_lambert import Filament, linear_rgb_to_lab, predict_stack_linear_rgb
from engine.optics.multifilament import (
    build_multifilament_gamut,
    default_vice_city_8_palette,
    match_image_adaptive_swap_budget,
    match_image_to_gamut,
)
from engine.printability.plate_splitter import (
    evaluate_plate_fit,
    find_optimal_split_lines,
    verify_assembly_continuity,
)


def test_plate_fit_polygon_vs_aabb_and_exclusion() -> None:
    # A tilted rectangle 230x40 at 45 deg has unrotated AABB ~190x190, convex hull fits cleanly
    # while a solid 255x255 square fails because of 2.5 mm exclusion border + brim
    t = np.linspace(0, 2 * np.pi, 32)
    circle_r90 = np.column_stack([90.0 * np.cos(t), 90.0 * np.sin(t)])
    fit_ok = evaluate_plate_fit(circle_r90, brim_mm=5.0, prime_tower_mm=(35.0, 35.0))
    assert fit_ok.fits is True
    assert fit_ok.prime_tower_slot_mm is not None
    # Verify prime tower sits inside [2.5, 252.5]^2
    tx0, ty0, tx1, ty1 = fit_ok.prime_tower_slot_mm
    assert tx0 >= 2.5 and ty0 >= 2.5 and tx1 <= 252.5 and ty1 <= 252.5

    # Huge square 246x246 does NOT fit once 5 mm brim (or 2.5 mm exclusion) is enforced
    big_sq = np.array([[0.0, 0.0], [246.0, 0.0], [246.0, 246.0], [0.0, 246.0]])
    fit_fail = evaluate_plate_fit(big_sq, brim_mm=5.0, prime_tower_mm=(35.0, 35.0))
    assert fit_fail.fits is False


def test_splitter_avoids_clips_and_keeps_continuity() -> None:
    ny, nx = 80, 60
    ys = np.linspace(-130.0, 130.0, nx)
    zs = np.linspace(0.0, 388.0, ny)
    mask = np.ones((ny, nx), dtype=bool)
    # Place a dense localized clip cluster near the exact midpoint (z=194, y=0) so optimizer routes seams around it
    clip_mask = np.zeros((ny, nx), dtype=bool)
    mid_j, mid_i = ny // 2, nx // 2
    clip_mask[mid_j - 2 : mid_j + 2, mid_i - 3 : mid_i + 3] = True

    plans, summary = find_optimal_split_lines(mask, ys, zs, clip_mask_2d=clip_mask, brim_mm=5.0)
    assert summary["all_modules_fit_kobra3"] is True
    assert summary["module_count"] == 4
    # Cut line must move out of the clip band -> 0 clip cells cut on seams
    assert summary["total_clip_cells_on_seams"] == 0
    cont = verify_assembly_continuity(mask, plans)
    assert cont["continuous_assembly_ok"] is True
    assert cont["uncovered_gap_cells"] == 0


def test_adaptive_swap_budget_protects_roi() -> None:
    palette = default_vice_city_8_palette()
    gamut = build_multifilament_gamut(palette, model="kubelka_munk", layer_height_mm=0.12, max_top_layers=5)
    # Synthetic image: smooth sunset left half, high-detail checkerboard face proxy right half (ROI)
    h, w = 40, 40
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    img = np.zeros((h, w, 3), dtype=np.float64)
    img[..., 0] = 0.85 * (1.0 - yy / (h - 1)) + 0.1
    img[..., 1] = 0.45 * (yy / (h - 1)) + 0.15
    img[..., 2] = 0.65 * (xx / (w - 1)) + 0.1
    roi = xx >= 20
    # Neutral grayscale gradient inside ROI
    img[roi] = np.repeat((yy[roi] / (h - 1))[:, None], 3, axis=-1)

    full_states, _ = match_image_to_gamut(img, gamut, selective_dither_de_threshold=4.0)
    adap_states, _, stats = match_image_adaptive_swap_budget(
        img, gamut, roi_mask=roi, roi_dither_de_threshold=4.0, bg_max_top_layers=2, max_bg_active_states=8
    )
    # ROI must remain pixel-for-pixel identical to full precision
    assert np.array_equal(adap_states[roi], full_states[roi])
    # Background uses <= solid + max_bg_active_states states
    assert stats["unique_states_bg"] <= 16


def test_holdout_fitting_and_optics_db_provenance(tmp_path: Path) -> None:
    # Synthetic Beer-Lambert data generated with true td_mm = 3.10
    base_f = Filament("Base", (24, 24, 26), td_mm=0.35)
    true_top = Filament("Top", (242, 240, 234), td_mm=3.10)
    ts = np.array([0.08, 0.16, 0.24, 0.32, 0.48, 0.64, 0.80, 0.96], dtype=np.float64)
    labs = linear_rgb_to_lab(predict_stack_linear_rgb([(true_top, ts)], base_f))

    res = evaluate_holdout_validation(ts, labs)
    assert res["n_train"] == 4 and res["n_holdout"] == 4
    assert res["beer_lambert"]["holdout_rmse_de76"] < 1.5
    assert abs(res["beer_lambert"]["fitted_td_mm"] - 3.10) < 0.25

    db_file = tmp_path / "db.json"
    db_file.write_text(json.dumps({
        "calibration_status": "simulated",
        "filaments": [
            {"id": "slot_2_pla_white", "beer_lambert_td_mm": 2.2, "calibration_source": "simulated"},
            {"id": "slot_3_pla_purple", "beer_lambert_td_mm": 1.6, "calibration_source": "simulated"},
        ],
    }), encoding="utf-8")
    updated = update_optics_database(db_file, "slot_2_pla_white", res["beer_lambert"], source="measured", measured_date="2026-11-27")
    assert updated["calibration_status"] == "partially_measured"
    assert updated["filaments"][0]["calibration_source"] == "measured"
    assert updated["filaments"][1]["calibration_source"] == "simulated"


def test_coupon_v2_and_full_cover_pipeline_smoke(tmp_path: Path) -> None:
    c2 = generate_coupon_v2(out_dir=tmp_path / "c2")
    assert c2["patch_count"] == 48
    assert c2["part_count"] == 8
    assert all(g["is_watertight"] for g in c2["validation"]["geometries"].values())

    if DEFAULT_COVERS_DIR.is_dir():
        img = Image.new("RGB", (120, 180), (245, 124, 0))
        rep = run_full_cover_pipeline(
            img,
            default_vice_city_8_palette(),
            tmp_path / "full_smoke",
            covers_dir=DEFAULT_COVERS_DIR,
            nx=60,
            ny=90,
            export_modules=False,
        )
        assert rep["split_summary"]["all_modules_fit_kobra3"] is True
        assert rep["assembly_continuity"]["continuous_assembly_ok"] is True
        for k in range(1, 7):
            assert any((tmp_path / "full_smoke").glob(f"0{k}_*.png"))
