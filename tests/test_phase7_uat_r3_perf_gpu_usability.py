"""P7-UAT-R3 tests: GPU compute/viewport, mouse pick 'replace', fail-closed zero-face block, UI splitters & RLE."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from desktop.project_io import DecorRegionProjectConfig, StudioProject
from engine.compute.gpu_backend import detect_compute_devices, resolve_compute_backend
from engine.export.threemf import MaterialSpec, export_multimaterial_3mf, validate_3mf_archive
from engine.geometry.surface_selection import decode_face_ids_rle, encode_face_ids_rle
from engine.geometry.universal_fixtures import make_oblique_curved_multiface_fixture
from engine.optics.multifilament import (
    build_multifilament_gamut,
    default_vice_city_8_palette,
    match_image_to_gamut,
)


def _make_asymmetric_quadrant_image(path: Path, size: int = 128) -> Image.Image:
    h = size
    half = h // 2
    arr = np.zeros((h, h, 3), dtype=np.uint8)
    arr[:half, :half] = [235, 30, 35]    # Top-Left: Red
    arr[:half, half:] = [30, 215, 65]    # Top-Right: Green
    arr[half:, :half] = [30, 95, 240]    # Bottom-Left: Blue
    arr[half:, half:] = [245, 215, 25]   # Bottom-Right: Yellow
    im = Image.fromarray(arr)
    im.save(path)
    return im


def test_uat_r3_rle_compression_and_project_roundtrip(tmp_path: Path) -> None:
    raw = list(range(100, 50100)) + list(range(80000, 130000))
    runs = encode_face_ids_rle(raw)
    assert len(runs) == 2
    assert decode_face_ids_rle(runs) == raw

    proj = StudioProject()
    proj.decor_regions = [DecorRegionProjectConfig(region_id="reg_1", face_ids=raw)]
    p = tmp_path / "dense_sel.sfproj.json"
    proj.save(p)
    assert p.stat().st_size < 16_384  # RLE keeps 100k face IDs tiny instead of >1 MB JSON array

    reloaded = StudioProject.load(p)
    assert len(reloaded.decor_regions) == 1
    assert reloaded.decor_regions[0].face_ids == raw


def test_uat_r3_real_qmouseevent_pick_populates_region_via_replace(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", os.environ.get("QT_QPA_PLATFORM", "offscreen"))
    monkeypatch.setenv("SURFACEFORGE_NO_DIALOGS", "1")
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QMouseEvent
    from PySide6.QtWidgets import QApplication
    from desktop.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    fix = make_oblique_curved_multiface_fixture()
    stl_p = tmp_path / "panel.stl"
    fix["mesh"].export(stl_p)
    art_p = tmp_path / "art.png"
    _make_asymmetric_quadrant_image(art_p)

    proj = StudioProject()
    proj.filaments = StudioProject.default_vice_city_8slot().filaments
    proj.model_path = str(stl_p)
    proj.image_path = str(art_p)
    proj.output_dir = str(tmp_path / "out")

    win = MainWindow(initial_project=proj)
    try:
        win.resize(1320, 860)
        win.show()
        for _ in range(4):
            app.processEvents()

        assert win._loaded_mesh is not None
        assert len(win.project.decor_regions) == 0

        win.viewport3d.set_angles(-26.0, 22.0)
        win.viewport3d.set_tool_mode("patch")
        win.viewport3d.sp_patch_angle.setValue(45.0)
        app.processEvents()

        seed_f = int(fix["front_seed_face"])
        pt = win._loaded_mesh.triangles_center[seed_f : seed_f + 1]
        uv_px, valid = win.viewport3d.project_world_points(pt)
        assert bool(valid[0])

        canvas_host = win.viewport3d._canvas_host
        pos_in_vp = QPointF(canvas_host.mapTo(win.viewport3d, QPointF(float(uv_px[0, 0]), float(uv_px[0, 1])).toPoint()))
        press_ev = QMouseEvent(
            QMouseEvent.Type.MouseButtonPress,
            pos_in_vp,
            win.viewport3d.mapToGlobal(pos_in_vp.toPoint()),
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        win.viewport3d.mousePressEvent(press_ev)
        app.processEvents()

        assert len(win.project.decor_regions) == 1
        assert len(win.project.decor_regions[0].face_ids) > 10
        assert "0 facce" not in win.lbl_selection_coverage.text()
    finally:
        win.close()


def test_uat_r3_zero_selected_faces_fail_closed_blocks_silent_legacy_fallback(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", os.environ.get("QT_QPA_PLATFORM", "offscreen"))
    monkeypatch.setenv("SURFACEFORGE_NO_DIALOGS", "1")
    from PySide6.QtWidgets import QApplication
    from desktop.main_window import MainWindow
    from desktop.workers import EngineRunWorker

    app = QApplication.instance() or QApplication([])
    fix = make_oblique_curved_multiface_fixture()
    stl_p = tmp_path / "panel.stl"
    fix["mesh"].export(stl_p)
    art_p = tmp_path / "art.png"
    _make_asymmetric_quadrant_image(art_p)
    out_dir = tmp_path / "out_fail_closed"

    proj = StudioProject()
    proj.filaments = StudioProject.default_vice_city_8slot().filaments
    proj.model_path = str(stl_p)
    proj.image_path = str(art_p)
    proj.output_dir = str(out_dir)
    proj.selection_workflow_mode = "selected_surfaces"
    proj.decor_regions = []

    # 1. Worker must fail closed synchronously with zero exported 3MFs
    worker = EngineRunWorker(proj)
    errs: list[str] = []
    oks: list[dict] = []
    worker.failed.connect(errs.append)
    worker.finished_ok.connect(oks.append)
    worker.run()
    assert not oks
    assert len(errs) == 1
    assert "selected_surfaces" in errs[0] or "Seleziona" in errs[0]
    assert not out_dir.exists() or list(out_dir.glob("*.3mf")) == []

    # 2. MainWindow pre-run guard must block without spawning worker
    win = MainWindow(initial_project=proj)
    try:
        win._on_run_engine()
        assert win._engine_worker is None
        assert "Bloccato" in win.statusBar().currentMessage()
    finally:
        win.close()


def test_uat_r3_asymmetric_coverage_orientation_and_solid_final_view(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", os.environ.get("QT_QPA_PLATFORM", "offscreen"))
    monkeypatch.setenv("SURFACEFORGE_NO_DIALOGS", "1")
    from PySide6.QtCore import QEventLoop, QPointF, QTimer, Qt
    from PySide6.QtGui import QMouseEvent
    from PySide6.QtWidgets import QApplication
    from desktop.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    fix = make_oblique_curved_multiface_fixture()
    stl_p = tmp_path / "panel.stl"
    fix["mesh"].export(stl_p)
    art_p = tmp_path / "asym_art.png"
    _make_asymmetric_quadrant_image(art_p, size=128)
    out_dir = tmp_path / "out_asym"

    proj = StudioProject()
    proj.filaments = StudioProject.default_vice_city_8slot().filaments
    proj.model_path = str(stl_p)
    proj.image_path = str(art_p)
    proj.output_dir = str(out_dir)
    proj.resolution_mm_per_px = 2.0
    proj.selection_workflow_mode = "selected_surfaces"
    proj.export_mode = "integral"

    win = MainWindow(initial_project=proj)
    try:
        win.resize(1320, 860)
        win.show()
        for _ in range(4):
            app.processEvents()

        win.viewport3d.set_angles(-26.0, 22.0)
        win.viewport3d.set_tool_mode("patch")
        win.viewport3d.sp_patch_angle.setValue(45.0)
        app.processEvents()

        seed_f = int(fix["front_seed_face"])
        pt = win._loaded_mesh.triangles_center[seed_f : seed_f + 1]  # type: ignore[union-attr]
        uv_px, _ = win.viewport3d.project_world_points(pt)
        pos_vp = QPointF(win.viewport3d._canvas_host.mapTo(win.viewport3d, QPointF(float(uv_px[0, 0]), float(uv_px[0, 1])).toPoint()))
        win.viewport3d.mousePressEvent(
            QMouseEvent(
                QMouseEvent.Type.MouseButtonPress,
                pos_vp,
                win.viewport3d.mapToGlobal(pos_vp.toPoint()),
                Qt.MouseButton.LeftButton,
                Qt.MouseButton.LeftButton,
                Qt.KeyboardModifier.NoModifier,
            )
        )
        app.processEvents()
        win.cb_fit_mode.setCurrentText("contain")
        win._sync_project_from_ui()
        win._on_run_engine()
        assert win._engine_worker is not None

        loop = QEventLoop()
        res_box: dict[str, object] = {}
        win._engine_worker.finished_ok.connect(lambda d: (res_box.update({"ok": d}), loop.quit()))
        win._engine_worker.failed.connect(lambda e: (res_box.update({"err": e}), loop.quit()))
        QTimer.singleShot(180000, loop.quit)
        loop.exec()
        app.processEvents()

        assert "ok" in res_box, f"Engine failed: {res_box.get('err')}"
        res = res_box["ok"]
        assert isinstance(res, dict)

        # Final viewport must remain solid triangulated material geometry (NEVER dot cloud)
        assert win.viewport3d.view_mode() == "final_materials"
        assert len(win.viewport3d._final_meshes) >= 2

        cov = res["coverage_audit"]
        assert float(cov["painted_coverage_pct"]) > 65.0

        # Quadrant color sanity between target and simulated sRGB grids (origin bottom-left)
        tgt = np.asarray(res["target_srgb"])
        sim = np.asarray(res["simulated_srgb"])
        hh, ww, _ = tgt.shape
        q_tl_tgt = tgt[hh // 2 :, : ww // 2].mean(axis=(0, 1))
        q_bl_tgt = tgt[: hh // 2, : ww // 2].mean(axis=(0, 1))
        assert q_tl_tgt[0] > q_tl_tgt[2]  # TL Red > Blue
        assert q_bl_tgt[2] > q_bl_tgt[0]  # BL Blue > Red

        q_tl_sim = sim[hh // 2 :, : ww // 2].mean(axis=(0, 1))
        q_bl_sim = sim[: hh // 2, : ww // 2].mean(axis=(0, 1))
        assert q_tl_sim[0] > q_bl_sim[0]
        assert q_bl_sim[2] > q_tl_sim[2]
    finally:
        win.close()


def test_uat_r3_ui_unrestricted_splitter_fullscreen_and_reset(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", os.environ.get("QT_QPA_PLATFORM", "offscreen"))
    monkeypatch.setenv("SURFACEFORGE_NO_DIALOGS", "1")
    from PySide6.QtWidgets import QApplication
    from desktop.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    proj = StudioProject()
    proj.filaments = StudioProject.default_vice_city_8slot().filaments
    proj.output_dir = str(tmp_path / "out_ui")

    win = MainWindow(initial_project=proj)
    try:
        win.resize(1380, 880)
        win.show()
        for _ in range(4):
            app.processEvents()

        # Verify the 455/580 width clamp is completely removed
        assert win.left_tabs.minimumWidth() <= 300
        assert win.left_tabs.maximumWidth() >= 10000

        win.main_splitter.setSizes([270, 1100])
        app.processEvents()
        assert win.left_tabs.width() < 400

        win.main_splitter.setSizes([680, 690])
        app.processEvents()
        assert win.left_tabs.width() > 580

        win.btn_fullscreen_3d.setChecked(True)
        app.processEvents()
        assert win.left_tabs.isHidden()

        win.reset_layout()
        app.processEvents()
        assert not win.left_tabs.isHidden()
        assert not win.btn_fullscreen_3d.isChecked()
    finally:
        win.close()


def test_uat_r3_gpu_compute_lut_parity_with_cpu() -> None:
    if "offscreen" in os.environ.get("QT_QPA_PLATFORM", "").lower():
        devs = detect_compute_devices()
        if not devs.get("gl43_compute_available"):
            pytest.skip("OpenGL 4.3 Compute skipped in offscreen QPA mode")

    fils = default_vice_city_8_palette()[:4]
    gamut = build_multifilament_gamut(fils, max_top_layers=4, layer_height_mm=0.12)
    rng = np.random.default_rng(7)
    img = rng.uniform(0.05, 0.95, size=(48, 48, 3)).astype(np.float64)

    cpu_idx, cpu_srgb = match_image_to_gamut(img, gamut, compute_backend="cpu_numpy")
    gpu_idx, gpu_srgb = match_image_to_gamut(img, gamut, compute_backend="gpu_auto")

    resolved = resolve_compute_backend("gpu_auto")
    if resolved["backend"] == "gpu_opengl_compute":
        exact = float(np.mean(cpu_idx == gpu_idx))
        max_rgb = float(np.max(np.abs(cpu_srgb - gpu_srgb)))
        assert exact >= 0.999
        assert max_rgb <= 1e-4


def test_uat_r3_streaming_3mf_roundtrip_and_worker_cancel(tmp_path: Path) -> None:
    from desktop.workers import EngineRunWorker

    fix = make_oblique_curved_multiface_fixture()
    m = fix["mesh"]
    specs = [MaterialSpec("PLA_Test", (240, 240, 240), 1)]
    out_3mf = tmp_path / "stream_test.3mf"
    export_multimaterial_3mf([("Panel_F1", m, specs[0])], out_3mf)
    stats = validate_3mf_archive(out_3mf)
    assert stats["xml_mesh_objects"] == 1
    assert stats["reloaded_geometries"] == 1
    geoms = stats["geometries"]
    assert isinstance(geoms, dict) and geoms["Panel_F1"]["faces"] == len(m.faces)

    # Cooperative worker cancellation emits cancelled cleanly with zero output files
    stl_p = tmp_path / "cancel_mesh.stl"
    m.export(stl_p)
    art_p = tmp_path / "cancel_art.png"
    _make_asymmetric_quadrant_image(art_p, size=64)
    proj = StudioProject()
    proj.filaments = StudioProject.default_vice_city_8slot().filaments
    proj.model_path = str(stl_p)
    proj.image_path = str(art_p)
    proj.output_dir = str(tmp_path / "out_cancel")
    proj.decor_regions = [DecorRegionProjectConfig(region_id="r1", face_ids=[int(fix["front_seed_face"])])]

    worker = EngineRunWorker(proj)
    cancelled_events: list[bool] = []
    worker.cancelled.connect(lambda: cancelled_events.append(True))
    worker.cancel()
    worker.run()
    assert cancelled_events == [True]
    assert not Path(proj.output_dir).exists() or list(Path(proj.output_dir).glob("*.3mf")) == []
