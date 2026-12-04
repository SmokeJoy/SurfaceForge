"""Phase 5 regression tests: baseline manifest, geometry verification, Strategia D,
Anycubic versioned profiles, Cover_Disc engine, and SurfaceForge Studio v0.1 headless GUI."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from desktop.app import main as studio_main
from desktop.project_io import StudioProject
from desktop.workers import EngineRunWorker
from engine.geometry.disc_cover_engine import run_disc_cover_pipeline
from engine.geometry.full_cover_engine import DEFAULT_COVERS_DIR
from engine.optics.multifilament import (
    build_multifilament_gamut,
    default_vice_city_8_palette,
    match_image_direct_bg_optical_roi,
)
from engine.slicer.anycubic_profiles import PROFILES_DIR, PresetStore, build_versioned_kobra3_8slot_profiles
from scripts.freeze_baseline import generate_phase4_baseline


def test_phase4_baseline_manifest_and_versioned_profiles(tmp_path: Path) -> None:
    man = generate_phase4_baseline(out_path=tmp_path / "baseline.json")
    assert man["baseline_tag"] == "0.4.0-phase4-baseline"
    assert man["file_count"] >= 45
    assert "engine/optics/multifilament.py" in man["files"]

    # Always validate committed versioned Kobra 3 Dual-ACE profiles
    p_man = json.loads((PROFILES_DIR / "profile_manifest.json").read_text(encoding="utf-8"))
    assert p_man["n_slots"] == 8
    assert p_man["flush_matrix_len"] == 64
    m04 = json.loads((PROFILES_DIR / "machine_kobra3_dual_ace_04_v1.json").read_text(encoding="utf-8"))
    # bed_exclude_area must NEVER be disabled
    assert len(m04["bed_exclude_area"]) >= 16

    if PresetStore is not None:
        built = build_versioned_kobra3_8slot_profiles(out_dir=tmp_path / "profiles")
        assert built["n_slots"] == 8
        assert (tmp_path / "profiles" / "machine_kobra3_dual_ace_04_v1.json").is_file()


def test_direct_bg_optical_roi_collapses_background_to_solid_slots() -> None:
    palette = default_vice_city_8_palette()
    gamut = build_multifilament_gamut(palette, model="kubelka_munk", layer_height_mm=0.12, max_top_layers=4)
    h, w = 36, 36
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    img = np.zeros((h, w, 3), dtype=np.float64)
    img[..., 0] = yy / (h - 1)
    img[..., 1] = 0.3
    img[..., 2] = 0.7 * (1.0 - yy / (h - 1))
    roi = (xx >= 10) & (xx <= 26) & (yy >= 10) & (yy <= 26)

    states, _, stats = match_image_direct_bg_optical_roi(img, gamut, roi_mask=roi)
    assert stats["bg_mode"] == "direct_solid_only"
    # Every background pixel must map to top_idx < 0 (pure solid filament, 0 translucent layers)
    assert np.all(gamut.top_idx[states[~roi]] == -1)


def test_disc_cover_pipeline_protects_slot_and_fits_kobra3(tmp_path: Path) -> None:
    if not DEFAULT_COVERS_DIR.is_dir():
        return
    img = Image.new("RGB", (120, 180), (0, 172, 193))
    rep = run_disc_cover_pipeline(
        img,
        default_vice_city_8_palette(),
        tmp_path / "disc_smoke",
        covers_dir=DEFAULT_COVERS_DIR,
        nx=60,
        ny=90,
        export_modules=False,
    )
    assert rep["split_summary"]["all_modules_fit_kobra3"] is True
    assert rep["assembly_continuity"]["continuous_assembly_ok"] is True
    for k in range(1, 7):
        assert any((tmp_path / "disc_smoke").glob(f"0{k}_*.png"))


def test_studio_project_io_and_headless_gui_pipeline(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.setenv("SURFACEFORGE_NO_EXEC", "1")

    proj = StudioProject.default_vice_city_8slot()
    proj.model_path = str(ROOT / "examples" / "shell_with_clips_fixture.stl")
    proj.image_path = str(ROOT / "examples" / "demo_sunset_geometric_artwork.png")
    proj.output_dir = str(tmp_path / "studio_out")
    sfproj_path = tmp_path / "test.sfproj.json"
    proj.save(sfproj_path)

    loaded = StudioProject.load(sfproj_path)
    assert loaded.name == proj.name
    assert len(loaded.filaments) == 8

    # Verify headless MainWindow startup
    rc = studio_main([str(sfproj_path)])
    assert rc == 0

    # Verify EngineRunWorker runs synchronously via run() -> exports valid 3MF & 3D data
    worker = EngineRunWorker(loaded)
    results = []
    errors = []
    worker.finished_ok.connect(results.append)
    worker.failed.connect(errors.append)
    worker.run()
    assert not errors
    assert len(results) == 1
    out = results[0]
    assert len(out["exported_3mf"]) >= 1
    assert Path(out["exported_3mf"][0]).is_file()
    assert out["metrics"]["ssim"] > 0.5
