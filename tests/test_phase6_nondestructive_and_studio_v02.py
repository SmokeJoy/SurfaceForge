"""Phase 6 Automated Test Suite: Non-Destructive Engine, Presets, Photo Extractor & Studio v0.2 Alpha."""
from __future__ import annotations

import json
import os
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import pytest

from calibration.photo_extractor import extract_grid_coupon_photo
from engine.geometry.general_fixtures import ALL_FIXTURE_NAMES, build_fixture
from engine.geometry.nondestructive_engine import (
    apply_nondestructive_surface_painting,
    trimesh_to_manifold,
)
from engine.optics.multifilament import default_vice_city_8_palette
from engine.optics.quality_presets import QUALITY_PRESETS, get_quality_preset


def _sample_artwork(w: int = 128, h: int = 96) -> Image.Image:
    im = Image.new("RGB", (w, h), (235, 130, 175))
    dr = ImageDraw.Draw(im)
    dr.rectangle([16, 16, w - 16, h - 16], fill=(40, 185, 220))
    dr.ellipse([w // 4, h // 5, 3 * w // 4, 4 * h // 5], fill=(245, 220, 72))
    return im


def test_quality_presets_available_and_ordered() -> None:
    fast = get_quality_preset("FAST")
    bal = get_quality_preset("balanced")
    ultra = get_quality_preset("ULTRA_DETAIL")
    assert fast.layer_height_mm > bal.layer_height_mm > ultra.layer_height_mm
    assert fast.optical_mode == "direct_bg_optical_roi"
    assert bal.optical_mode == "hybrid_adaptive_roi"
    assert ultra.max_top_layers >= 8
    assert len(QUALITY_PRESETS) == 3


def test_photo_extractor_perspective_wb_and_glare(tmp_path: Path) -> None:
    # Build synthetic flat coupon photo 2x4 grid with neutral bright border for WB
    img = Image.new("RGB", (320, 180), (230, 232, 235))
    dr = ImageDraw.Draw(img)
    patch_cols = [
        (30, 30, 32), (240, 240, 238), (40, 195, 220), (225, 65, 145),
        (240, 210, 50), (210, 145, 110), (205, 60, 60), (125, 128, 135),
    ]
    for r in range(2):
        for c in range(4):
            x0, y0 = 32 + c * 64, 26 + r * 64
            dr.rectangle([x0, y0, x0 + 54, y0 + 54], fill=patch_cols[r * 4 + c])
    # Inject a bright specular glare spot inside patch (0, 0)
    dr.rectangle([45, 38, 60, 50], fill=(254, 254, 254))
    photo_p = tmp_path / "coupon_test.png"
    img.save(photo_p)
    csv_p = tmp_path / "extracted.csv"
    res = extract_grid_coupon_photo(
        photo_p,
        quad_corners_xy=[(24, 18), (296, 18), (296, 162), (24, 162)],
        rows=2,
        cols=4,
        out_csv_path=csv_p,
    )
    assert len(res["patches"]) == 8
    assert csv_p.is_file()
    assert res["wb_and_lighting"]["lighting_uniformity_ok"] is True


@pytest.mark.parametrize("fname", ["shell_with_clips", "plate_with_holes", "cylinder"])
def test_nondestructive_engine_watertight_and_complementary(fname: str) -> None:
    fx = build_fixture(fname)
    orig_mf = trimesh_to_manifold(fx.mesh)
    filaments = default_vice_city_8_palette()
    res = apply_nondestructive_surface_painting(
        fx.mesh,
        _sample_artwork(),
        filaments,
        paint_mask=fx.paint_mask,
        protected_mask=fx.protected_mask,
        optical_model="kubelka_munk",
        matching_mode="hybrid_adaptive_roi",
        layer_height_mm=0.12,
        max_top_layers=4,
        nx=48,
        ny=36,
        orig_manifold=orig_mf,
    )
    assert all(m.is_watertight for m, _ in res.meshes.values())
    assert res.collision_audit["collision_free_and_complementary"] is True
    assert float(res.collision_audit["max_core_material_overlap_mm3"]) < 0.05
    if fname == "plate_with_holes":
        # Contains 1.1 mm thin-wall recess triggering safety fallback without piercing CAD
        assert int(res.thickness_audit["thin_wall_fallback_cells"]) > 0
    elif fname == "cylinder":
        # Uniform 4.0 mm hollow sleeve: signed radial rays measure ~4.0 mm wall cleanly (no false thin-wall trigger)
        assert int(res.thickness_audit["valid_surface_cells"]) > 0
        assert 3.5 <= float(res.thickness_audit["wall_thickness_median_mm"]) <= 4.5
    if fx.protected_test_cutter is not None:
        union_mf = res.core_manifold
        for mmf in res.material_manifolds.values():
            union_mf = union_mf + mmf
        orig_prot = float((orig_mf ^ fx.protected_test_cutter).volume())
        out_prot = float((union_mf ^ fx.protected_test_cutter).volume())
        assert (out_prot / orig_prot) >= 0.995


def test_all_seven_fixtures_construct_valid_manifolds() -> None:
    assert len(ALL_FIXTURE_NAMES) == 7
    for name in ALL_FIXTURE_NAMES:
        fx = build_fixture(name)
        assert fx.mesh.is_watertight
        mf = trimesh_to_manifold(fx.mesh, allow_repair=False)
        assert mf.volume() > 100.0


def test_studio_v02_project_io_and_undo_redo(tmp_path: Path) -> None:
    from PySide6.QtWidgets import QApplication
    from desktop.main_window import MainWindow
    from desktop.project_io import StudioProject

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])

    proj = StudioProject.default_vice_city_8slot()
    proj.quality_preset = "FAST"
    proj.image_rotation_deg = 15.0
    pfile = tmp_path / "test.sfproj.json"
    proj.save(pfile)
    reloaded = StudioProject.load(pfile)
    assert reloaded.version == "0.6.0-alpha"
    assert reloaded.quality_preset == "FAST"
    assert reloaded.image_rotation_deg == 15.0

    win = MainWindow(initial_project=reloaded)
    win.sp_scale.setValue(1.5)
    win._push_undo_snapshot()
    assert win.sp_scale.value() == pytest.approx(1.5)
    assert win.undo() is True
    assert win.sp_scale.value() == pytest.approx(1.0)
    assert win.redo() is True
    assert win.sp_scale.value() == pytest.approx(1.5)
    win.close()
