"""Entry point for SurfaceForge Studio."""

from __future__ import annotations

import faulthandler
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time

from desktop.runtime_paths import (
    discover_anycubic_slicer_exe,
    get_bundle_root,
    get_user_data_dir,
    is_frozen,
    resolve_resource_path,
)

ROOT = get_bundle_root()
if not is_frozen() and str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PySide6.QtCore import QEventLoop, QPoint, QTimer
from PySide6.QtGui import QIcon, QPainter, QPixmap
from PySide6.QtWidgets import QApplication
from desktop import STUDIO_VERSION, __version__
from desktop.build_info import get_build_metadata
from desktop.logging_utils import setup_studio_logging
from desktop.main_window import MainWindow
from desktop.project_io import StudioProject


def _pump_qt(app: QApplication, ticks: int = 8) -> None:
    for _ in range(ticks):
        app.processEvents()
        time.sleep(0.02)


def _grab_window_with_gl(win: MainWindow) -> QPixmap:
    """Grab MainWindow pixmap and composite active OpenGL 3D framebuffer on Windows."""
    from PySide6.QtCore import Qt

    pix = win.grab()
    glc = getattr(win.viewport3d, "_gl_canvas", None)
    if glc is not None and glc.isVisible() and glc.is_gl_ready():
        try:
            fb_img = glc.grabFramebuffer()
            if not fb_img.isNull():
                fb_pix = QPixmap.fromImage(fb_img).scaled(
                    glc.size(),
                    Qt.AspectRatioMode.IgnoreAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
                offset = glc.mapTo(win, QPoint(0, 0))
                painter = QPainter(pix)
                painter.drawPixmap(offset, fb_pix)
                painter.end()
        except Exception:
            pass
    return pix


def _wait_worker(app: QApplication, worker, timeout_ms: int = 180000) -> tuple[str, object]:
    loop = QEventLoop()
    outcome: dict[str, object] = {"state": "timeout", "payload": "Worker timeout"}

    def on_ok(payload) -> None:
        outcome["state"] = "ok"
        outcome["payload"] = payload
        loop.quit()

    def on_fail(err: str) -> None:
        outcome["state"] = "failed"
        outcome["payload"] = err
        loop.quit()

    def on_cancel() -> None:
        outcome["state"] = "cancelled"
        outcome["payload"] = "cancelled"
        loop.quit()

    worker.finished_ok.connect(on_ok)
    worker.failed.connect(on_fail)
    worker.cancelled.connect(on_cancel)
    QTimer.singleShot(timeout_ms, loop.quit)
    loop.exec()
    _pump_qt(app, 6)
    return str(outcome["state"]), outcome["payload"]


def _run_beta_smoke(app: QApplication, win: MainWindow, smoke_dir: Path, logger) -> int:
    smoke_dir.mkdir(parents=True, exist_ok=True)
    _pump_qt(app, 12)
    win.grab().save(str(smoke_dir / "01_beta_main_window.png"))

    win._on_run_engine()
    if win._engine_worker is None:
        logger.error("Beta smoke: EngineRunWorker non avviato.")
        return 2
    st_eng, pl_eng = _wait_worker(app, win._engine_worker, timeout_ms=240000)
    if st_eng != "ok":
        logger.error("Beta smoke Engine fallito (%s): %s", st_eng, pl_eng)
        return 3

    win.left_tabs.setCurrentIndex(0)
    win.right_tabs.setCurrentIndex(1)
    _pump_qt(app, 10)
    win.grab().save(str(smoke_dir / "02_beta_uv_roi_overlay.png"))

    win.left_tabs.setCurrentIndex(2)
    _pump_qt(app, 6)
    win._on_compare_pareto()
    if win._pareto_worker is None:
        logger.error("Beta smoke: ParetoBenchmarkWorker non avviato.")
        return 4
    st_par, pl_par = _wait_worker(app, win._pareto_worker, timeout_ms=240000)
    if st_par != "ok":
        logger.error("Beta smoke Pareto fallito (%s): %s", st_par, pl_par)
        return 5

    slicer_summary: dict[str, object] = {"executed": False}
    if discover_anycubic_slicer_exe() is not None and win._last_exported_3mfs:
        win._on_slice_offline()
        if win._slicer_worker is not None:
            st_sl, pl_sl = _wait_worker(app, win._slicer_worker, timeout_ms=300000)
            if st_sl != "ok":
                logger.error("Beta smoke Slicer fallito (%s): %s", st_sl, pl_sl)
                return 6
            mods = list(pl_sl.get("modules") or []) if isinstance(pl_sl, dict) else []
            slicer_summary = {
                "executed": True,
                "module_count": int(pl_sl.get("module_count", 0)) if isinstance(pl_sl, dict) else 0,
                "total_time_normal": pl_sl.get("total_time_normal") if isinstance(pl_sl, dict) else None,
                "tool_changes": pl_sl.get("tool_changes") if isinstance(pl_sl, dict) else None,
                "total_slicer_filament_g": pl_sl.get("total_slicer_filament_g") if isinstance(pl_sl, dict) else None,
                "all_slot_verifications_passed": all(
                    bool((m.get("slot_verification") or {}).get("passed", False)) for m in mods
                ),
                "all_dialects_supported": all(
                    bool(m.get("dialect_supported", False)) and bool(m.get("metrics_valid", False)) for m in mods
                ),
            }

    win.left_tabs.setCurrentIndex(2)
    win.right_tabs.setCurrentIndex(0)
    _pump_qt(app, 10)
    win.grab().save(str(smoke_dir / "03_beta_pareto_and_slicer_report.png"))

    eng_dict = pl_eng if isinstance(pl_eng, dict) else {}
    par_dict = pl_par if isinstance(pl_par, dict) else {}
    summary = {
        "studio_version": STUDIO_VERSION,
        "core_version": __version__,
        "is_frozen": is_frozen(),
        "engine_used": eng_dict.get("engine_used"),
        "is_functional_printable": bool(eng_dict.get("is_functional_printable", False)),
        "exported_3mf_count": len(list(eng_dict.get("exported_3mf") or [])),
        "exported_3mf_names": [Path(p).name for p in list(eng_dict.get("exported_3mf") or [])],
        "metrics": eng_dict.get("metrics"),
        "collision_audit": eng_dict.get("collision_audit"),
        "thickness_audit": eng_dict.get("thickness_audit"),
        "smart_hybrid_stats": eng_dict.get("smart_hybrid_stats"),
        "pareto_candidates": [
            {
                "name": c.get("name"),
                "roi_or_global_delta_e": c.get("roi_or_global_delta_e"),
                "global_delta_e": c.get("global_delta_e"),
                "estimated_total_swaps": c.get("estimated_total_swaps"),
                "gate_passed": c.get("gate_passed"),
                "is_pareto_nondominated": c.get("is_pareto_nondominated"),
            }
            for c in list(par_dict.get("candidates") or [])
        ],
        "slicer_offline": slicer_summary,
        "screenshots": [
            "01_beta_main_window.png",
            "02_beta_uv_roi_overlay.png",
            "03_beta_pareto_and_slicer_report.png",
        ],
    }
    (smoke_dir / "smoke_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if not summary["is_functional_printable"] or summary["exported_3mf_count"] == 0:
        return 7
    if slicer_summary.get("executed") and (
        not slicer_summary.get("all_slot_verifications_passed")
        or not slicer_summary.get("all_dialects_supported")
    ):
        return 8
    return 0


def _run_universal_smoke(app: QApplication, win: MainWindow, smoke_dir: Path, logger) -> int:
    import numpy as np
    from PIL import Image
    from engine.geometry.surface_selection import grow_contiguous_patch, pick_visible_face
    from engine.geometry.universal_fixtures import (
        make_large_shell_388mm_fixture,
        make_oblique_curved_multiface_fixture,
    )

    smoke_dir.mkdir(parents=True, exist_ok=True)
    assets_dir = smoke_dir / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    fix_ob = make_oblique_curved_multiface_fixture()
    ob_stl = assets_dir / "oblique_multiface.stl"
    fix_ob["mesh"].export(str(ob_stl))

    fix_388 = make_large_shell_388mm_fixture()
    shell_388_stl = assets_dir / "shell_388mm.stl"
    fix_388["mesh"].export(str(shell_388_stl))

    # Generate two visually distinct deterministic artworks for multi-region E2E
    yy, xx = np.mgrid[0:128, 0:128]
    art1 = np.zeros((128, 128, 3), dtype=np.uint8)
    art1[..., 0] = np.clip(35 + (xx * 180) // 127, 0, 255)
    art1[..., 1] = np.clip(45 + ((127 - yy) * 140) // 127, 0, 255)
    art1[..., 2] = np.clip(180 - (xx * 90) // 127, 0, 255)
    ring1 = ((xx - 64) ** 2 + (yy - 64) ** 2) < (24 ** 2)
    art1[ring1] = [245, 195, 55]
    art1_p = assets_dir / "artwork_primary.png"
    Image.fromarray(art1).save(art1_p)

    art2 = np.zeros((128, 128, 3), dtype=np.uint8)
    art2[..., 0] = np.clip(220 - (yy * 120) // 127, 0, 255)
    art2[..., 1] = np.clip(90 + (xx * 130) // 127, 0, 255)
    art2[..., 2] = 65
    stripe2 = ((xx // 16 + yy // 16) % 2) == 0
    art2[stripe2] = np.clip(art2[stripe2].astype(np.int32) + 25, 0, 255).astype(np.uint8)
    art2_p = assets_dir / "artwork_secondary.png"
    Image.fromarray(art2).save(art2_p)

    # 1. Load oblique curved mesh, pick patch via viewport raycast + patch grow
    win.left_tabs.setCurrentIndex(0)
    win.right_tabs.setCurrentIndex(0)
    win._handle_dropped_file(str(ob_stl))
    win.viewport3d.set_angles(-26.0, 22.0)
    win.viewport3d.set_tool_mode("patch")
    _pump_qt(app, 10)

    assert win._loaded_mesh is not None
    seed_front = int(fix_ob["front_seed_face"])
    pt_front = win._loaded_mesh.triangles_center[seed_front : seed_front + 1]
    uv_pts, _ = win.viewport3d.project_world_points(pt_front)
    ray_o, ray_d = win.viewport3d.pixel_to_world_ray(float(uv_pts[0, 0]), float(uv_pts[0, 1]))
    hit_front, _ = pick_visible_face(win._loaded_mesh, ray_o, ray_d)
    if hit_front is None or hit_front < 0:
        hit_front = seed_front
    patch_front = grow_contiguous_patch(win._loaded_mesh, hit_front, angle_threshold_deg=40.0)
    win.viewport3d.region_faces_picked.emit(patch_front, "set")
    _pump_qt(app, 10)
    win.grab().save(str(smoke_dir / "01_solid_mesh_selection_oblique.png"))

    # 2. Apply primary artwork + offset/scale/rot and capture live 3D texture preview
    win._handle_dropped_file(str(art1_p))
    win.sp_off_x.setValue(0.06)
    win.sp_off_y.setValue(-0.04)
    win.sp_scale.setValue(1.10)
    win.sp_rot.setValue(12.0)
    win.cb_fit_mode.setCurrentText("cover")
    _pump_qt(app, 10)
    win.grab().save(str(smoke_dir / "02_live_texture_preview_oblique.png"))

    # 3. Add 2nd disjoint region with second artwork -> integral multi-region export (no bed limit)
    win._on_add_decor_region()
    seed_side = int(fix_ob["side_seed_face"])
    patch_side = [
        int(f) for f in grow_contiguous_patch(win._loaded_mesh, seed_side, angle_threshold_deg=30.0)
        if f not in set(patch_front)
    ]
    if not patch_side:
        patch_side = [seed_side]
    win.viewport3d.region_faces_picked.emit(patch_side, "set")
    win._handle_dropped_file(str(art2_p))
    win.sp_res_mm_px.setValue(2.5)
    win.ed_outdir.setText(str(smoke_dir / "exports_oblique"))
    idx_int = win.cb_export_mode.findData("integral")
    if idx_int >= 0:
        win.cb_export_mode.setCurrentIndex(idx_int)
    win._sync_project_from_ui()
    _pump_qt(app, 6)

    win._on_run_engine()
    if win._engine_worker is None:
        logger.error("Universal smoke: EngineRunWorker oblique non avviato.")
        return 11
    st_ob, pl_ob = _wait_worker(app, win._engine_worker, timeout_ms=240000)
    if st_ob != "ok" or not isinstance(pl_ob, dict):
        logger.error("Universal smoke: run oblique fallito (%s): %s", st_ob, pl_ob)
        return 12
    win.left_tabs.setCurrentIndex(2)
    win.right_tabs.setCurrentIndex(0)
    _pump_qt(app, 10)
    win.grab().save(str(smoke_dir / "03_multi_region_two_images_integral.png"))

    # 4. Load 388mm shell, select top dome, integral export + optional Plate Prep on Large Format 400
    win.left_tabs.setCurrentIndex(0)
    win._handle_dropped_file(str(shell_388_stl))
    win.viewport3d.set_angles(-30.0, 26.0)
    _pump_qt(app, 8)
    invalidated_old_regions = len(win.project.decor_regions) == 0

    assert win._loaded_mesh is not None
    seed_388 = int(np.argmax(win._loaded_mesh.face_normals[:, 2]))
    patch_388 = grow_contiguous_patch(win._loaded_mesh, seed_388, angle_threshold_deg=55.0)
    win.viewport3d.region_faces_picked.emit(patch_388, "set")
    win._handle_dropped_file(str(art1_p))
    win.sp_res_mm_px.setValue(3.8)
    win.ed_outdir.setText(str(smoke_dir / "exports_388mm"))
    if idx_int >= 0:
        win.cb_export_mode.setCurrentIndex(idx_int)
    win._sync_project_from_ui()

    win._on_run_engine()
    if win._engine_worker is None:
        return 13
    st_388, pl_388 = _wait_worker(app, win._engine_worker, timeout_ms=240000)
    if st_388 != "ok" or not isinstance(pl_388, dict):
        logger.error("Universal smoke: run 388mm fallito (%s): %s", st_388, pl_388)
        return 14

    idx_lf = win.cb_printer_profile.findData("Large Format 400")
    if idx_lf >= 0:
        win.cb_printer_profile.setCurrentIndex(idx_lf)
    win._on_split_plates()
    if win._split_worker is None:
        return 15
    st_sp, pl_sp = _wait_worker(app, win._split_worker, timeout_ms=240000)
    if st_sp != "ok" or not isinstance(pl_sp, dict):
        logger.error("Universal smoke: plate split 388mm fallito (%s): %s", st_sp, pl_sp)
        return 16

    win.left_tabs.setCurrentIndex(2)
    _pump_qt(app, 10)
    win.grab().save(str(smoke_dir / "04_large_388mm_integral_and_plate_prep.png"))

    bmeta = get_build_metadata()
    report = {
        "studio_version": STUDIO_VERSION,
        "core_version": __version__,
        "build_sha": bmeta["build_sha"],
        "build_sha_full": bmeta["build_sha_full"],
        "build_meta_source": bmeta["source"],
        "is_frozen": is_frozen(),
        "oblique_multiregion": {
            "picked_front_faces": len(patch_front),
            "picked_side_faces": len(patch_side),
            "export_kind": pl_ob.get("export_kind"),
            "machine_fit_certified": bool(pl_ob.get("machine_fit_certified", False)),
            "unselected_faces_intact": pl_ob.get("unselected_faces_intact"),
            "region_audit": pl_ob.get("region_audit"),
            "exported_3mf_names": [Path(p).name for p in list(pl_ob.get("exported_3mf") or [])],
            "metrics": pl_ob.get("metrics"),
        },
        "large_388mm": {
            "invalidated_old_selections_on_mesh_swap": invalidated_old_regions,
            "picked_faces": len(patch_388),
            "integral_export_kind": pl_388.get("export_kind"),
            "integral_machine_fit_certified": bool(pl_388.get("machine_fit_certified", False)),
            "integral_bbox_mm": (pl_388.get("split_summary") or {}).get("original_extents_mm"),
            "plate_split_profile": pl_sp.get("printer_profile"),
            "plate_split_all_fit_bed": bool(pl_sp.get("all_modules_fit_bed", False)),
            "plate_split_certified": bool(pl_sp.get("machine_fit_certified", False)),
            "plate_split_modules": (pl_sp.get("split_summary") or {}).get("module_count"),
            "plate_split_3mf_names": [Path(p).name for p in list(pl_sp.get("exported_3mf") or [])],
        },
        "screenshots": [
            "01_solid_mesh_selection_oblique.png",
            "02_live_texture_preview_oblique.png",
            "03_multi_region_two_images_integral.png",
            "04_large_388mm_integral_and_plate_prep.png",
        ],
    }
    (smoke_dir / "universal_smoke_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


def _run_uat_r3_smoke(app: QApplication, win: MainWindow, smoke_dir: Path, logger) -> int:
    """Native Windows/GPU smoke verification of P7-UAT-R3 UX, mouse pick, GPU view, splitter & solid output."""
    from PIL import Image, ImageDraw
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QMouseEvent
    import numpy as np
    from engine.geometry.universal_fixtures import make_oblique_curved_multiface_fixture

    smoke_dir.mkdir(parents=True, exist_ok=True)
    os.environ["SURFACEFORGE_USER_DATA_DIR"] = str(smoke_dir)
    assets_dir = smoke_dir / "_assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    # Clear legacy/demo regions to test clean selected_surfaces UX from scratch
    win.project.selection_workflow_mode = "selected_surfaces"
    win.project.decor_regions = []
    win._active_region_idx = -1

    fix = make_oblique_curved_multiface_fixture()
    stl_p = assets_dir / "uat_r3_curved_panel.stl"
    fix["mesh"].export(stl_p)

    # Asymmetric high-contrast artwork (TL=Red, TR=Green, BL=Blue, BR=Yellow + asym notch)
    art = np.zeros((256, 256, 3), dtype=np.uint8)
    art[:128, :128] = [235, 35, 45]    # Top-Left Red
    art[:128, 128:] = [35, 210, 75]    # Top-Right Green
    art[128:, :128] = [35, 110, 240]   # Bottom-Left Blue
    art[128:, 128:] = [245, 205, 30]   # Bottom-Right Yellow
    pil_art = Image.fromarray(art)
    draw = ImageDraw.Draw(pil_art)
    draw.rectangle([16, 16, 86, 86], outline=(255, 255, 255), width=5)
    draw.ellipse([104, 104, 152, 152], fill=(245, 245, 245))
    art_p = assets_dir / "uat_r3_asym_quadrants.png"
    pil_art.save(art_p)

    win.left_tabs.setCurrentIndex(0)
    win.right_tabs.setCurrentIndex(0)
    win.ed_model.setText(str(stl_p))
    win._load_mesh_into_studio(stl_p, check_invalidation=True, sync=True)
    win.viewport3d.set_angles(-26.0, 22.0)
    win.viewport3d.set_tool_mode("patch")
    win.viewport3d.sp_patch_angle.setValue(42.0)
    _pump_qt(app, 14)

    assert win._loaded_mesh is not None
    seed_f = int(fix["front_seed_face"])
    pt = win._loaded_mesh.triangles_center[seed_f : seed_f + 1]
    uv_px, _ = win.viewport3d.project_world_points(pt)
    target_pt = QPointF(float(uv_px[0, 0]), float(uv_px[0, 1]))
    canvas_w = win.viewport3d._canvas_host
    pos_in_vp = QPointF(canvas_w.mapTo(win.viewport3d, target_pt.toPoint()))
    press_ev = QMouseEvent(
        QMouseEvent.Type.MouseButtonPress,
        pos_in_vp,
        win.viewport3d.mapToGlobal(pos_in_vp.toPoint()),
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    rel_ev = QMouseEvent(
        QMouseEvent.Type.MouseButtonRelease,
        pos_in_vp,
        win.viewport3d.mapToGlobal(pos_in_vp.toPoint()),
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
    )
    win.viewport3d.mousePressEvent(press_ev)
    win.viewport3d.mouseReleaseEvent(rel_ev)
    _pump_qt(app, 10)

    picked_count = sum(len(r.face_ids) for r in win.project.decor_regions)
    if picked_count <= 0:
        logger.error("UAT-R3 smoke: real QMouseEvent click seleziono 0 facce.")
        return 21

    win._handle_dropped_file(str(art_p))
    win.cb_fit_mode.setCurrentText("contain")
    win.sp_res_mm_px.setValue(2.5)
    win.ed_outdir.setText("exports_uat_r3")
    _pump_qt(app, 14)
    _grab_window_with_gl(win).save(str(smoke_dir / "01_initial_selection_live.png"))

    # Resize main splitter freely (narrow -> wide) and verify fullscreen 3D toggle
    win.main_splitter.setSizes([270, max(500, win.width() - 270)])
    _pump_qt(app, 6)
    narrow_w = win.left_tabs.width()
    win.main_splitter.setSizes([520, max(450, win.width() - 520)])
    _pump_qt(app, 6)
    wide_w = win.left_tabs.width()
    win.btn_fullscreen_3d.setChecked(True)
    _pump_qt(app, 10)
    _grab_window_with_gl(win).save(str(smoke_dir / "02_resized_fullscreen.png"))
    win.btn_fullscreen_3d.setChecked(False)
    win.reset_layout()
    _pump_qt(app, 8)

    # Run non-destructive engine & capture solid colored final materials
    win._sync_project_from_ui()
    win._on_run_engine()
    if win._engine_worker is None:
        logger.error("UAT-R3 smoke: EngineRunWorker non avviato.")
        return 22
    st_eng, pl_eng = _wait_worker(app, win._engine_worker, timeout_ms=240000)
    if st_eng != "ok" or not isinstance(pl_eng, dict):
        logger.error("UAT-R3 smoke: engine fallito (%s): %s", st_eng, pl_eng)
        return 23

    win.right_tabs.setCurrentIndex(0)
    win.left_tabs.setCurrentIndex(2)
    _pump_qt(app, 14)
    _grab_window_with_gl(win).save(str(smoke_dir / "03_final_solid_materials.png"))

    win.right_tabs.setCurrentIndex(1)
    win.compare_splitter.setSizes([420, 420])
    _pump_qt(app, 10)
    _grab_window_with_gl(win).save(str(smoke_dir / "04_comparison_tab.png"))

    bmeta = get_build_metadata()
    st_prof = dict(pl_eng.get("stage_profile") or {})
    final_view_mode_before_release = win.viewport3d.view_mode()
    final_solid_parts_before_release = len(win.viewport3d._final_meshes)
    post_release_mem = win.release_final_result_memory()
    report = {
        "studio_version": STUDIO_VERSION,
        "core_version": __version__,
        "build_sha": bmeta["build_sha"],
        "build_sha_full": bmeta["build_sha_full"],
        "build_meta_source": bmeta["source"],
        "is_frozen": is_frozen(),
        "gpu_rendering_active": win.viewport3d.is_gpu_rendering_active(),
        "gpu_renderer_name": win.viewport3d.gpu_renderer_name(),
        "picked_faces_via_real_click": picked_count,
        "splitter_narrow_width_px": narrow_w,
        "splitter_wide_width_px": wide_w,
        "final_view_mode": final_view_mode_before_release,
        "final_solid_mesh_parts": final_solid_parts_before_release,
        "ed_model_name": Path(win.ed_model.text()).name if win.ed_model.text().strip() else "",
        "compute_backend_used": pl_eng.get("compute_backend_used"),
        "compute_backend_details": pl_eng.get("compute_backend_details"),
        "coverage_audit": pl_eng.get("coverage_audit"),
        "stage_profile": st_prof,
        "parent_watchdog": st_prof.get("parent_watchdog"),
        "parent_reload_memory": st_prof.get("parent_reload_memory"),
        "post_release_memory": post_release_mem,
        "metrics_simulated": pl_eng.get("metrics"),
        "exported_3mf_names": [Path(p).name for p in list(pl_eng.get("exported_3mf") or [])],
        "screenshots": [
            "01_initial_selection_live.png",
            "02_resized_fullscreen.png",
            "03_final_solid_materials.png",
            "04_comparison_tab.png",
        ],
    }
    (smoke_dir / "uat_r3_smoke_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


def _resolve_smoke_isolated_user_data_dir(
    args: list[str],
    env: dict[str, str] | None = None,
) -> str | None:
    """Return an isolated user-data dir path when running any smoke mode without an explicit override."""
    env_map = os.environ if env is None else env
    if str(env_map.get("SURFACEFORGE_USER_DATA_DIR", "")).strip():
        return None
    smoke_dir_str = str(env_map.get("SURFACEFORGE_BETA_SMOKE_DIR", "")).strip()
    univ_smoke_dir_str = str(env_map.get("SURFACEFORGE_UNIVERSAL_SMOKE_DIR", "")).strip()
    uat_r3_smoke_dir_str = str(env_map.get("SURFACEFORGE_UAT_R3_SMOKE_DIR", "")).strip()
    i = 0
    while i < len(args):
        if args[i] == "--beta-smoke-dir" and i + 1 < len(args):
            smoke_dir_str = args[i + 1].strip()
            i += 2
            continue
        if args[i] == "--universal-smoke-dir" and i + 1 < len(args):
            univ_smoke_dir_str = args[i + 1].strip()
            i += 2
            continue
        if args[i] == "--uat-r3-smoke-dir" and i + 1 < len(args):
            uat_r3_smoke_dir_str = args[i + 1].strip()
            i += 2
            continue
        i += 1
    active_smoke = uat_r3_smoke_dir_str or univ_smoke_dir_str or smoke_dir_str
    if not active_smoke:
        return None
    return str(Path(active_smoke).expanduser() / "_smoke_userdata")


def main(argv: list[str] | None = None) -> int:
    multiprocessing.freeze_support()
    args = list(argv) if argv is not None else list(sys.argv[1:])

    # Dedicated isolated engine subprocess entry point (works identically under PyInstaller EXE & python -m)
    for idx_a, tok in enumerate(args):
        if tok == "--engine-worker-job" and idx_a + 1 < len(args):
            from desktop.isolated_engine_worker import run_isolated_engine_job

            return int(run_isolated_engine_job(Path(args[idx_a + 1])))

    smoke_ud = _resolve_smoke_isolated_user_data_dir(args)
    if smoke_ud:
        os.environ["SURFACEFORGE_USER_DATA_DIR"] = smoke_ud
        os.environ.setdefault("SURFACEFORGE_NO_DIALOGS", "1")
    logger = setup_studio_logging()
    bmeta_boot = get_build_metadata()
    try:
        fh_dir = get_user_data_dir() / "diagnostics"
        fh_dir.mkdir(parents=True, exist_ok=True)
        fh_main = open(fh_dir / f"faulthandler_main_{os.getpid()}.log", "a", encoding="utf-8", errors="replace")
        faulthandler.enable(file=fh_main, all_threads=True)
    except Exception:
        pass

    smoke_dir_str = os.environ.get("SURFACEFORGE_BETA_SMOKE_DIR", "").strip()
    univ_smoke_dir_str = os.environ.get("SURFACEFORGE_UNIVERSAL_SMOKE_DIR", "").strip()
    uat_r3_smoke_dir_str = os.environ.get("SURFACEFORGE_UAT_R3_SMOKE_DIR", "").strip()
    proj_arg: str | None = None
    i = 0
    while i < len(args):
        if args[i] == "--beta-smoke-dir" and i + 1 < len(args):
            smoke_dir_str = args[i + 1]
            i += 2
            continue
        if args[i] == "--universal-smoke-dir" and i + 1 < len(args):
            univ_smoke_dir_str = args[i + 1]
            i += 2
            continue
        if args[i] == "--uat-r3-smoke-dir" and i + 1 < len(args):
            uat_r3_smoke_dir_str = args[i + 1]
            i += 2
            continue
        if not args[i].startswith("-") and proj_arg is None:
            proj_arg = args[i]
        i += 1

    app = QApplication.instance() or QApplication(sys.argv)
    icon_p = resolve_resource_path("desktop/assets/surfaceforge_icon.ico")
    if not icon_p.is_file():
        icon_p = resolve_resource_path("desktop/assets/surfaceforge_icon.png")
    if icon_p.is_file():
        app.setWindowIcon(QIcon(str(icon_p)))

    proj = None
    demo_pub = resolve_resource_path("examples/demo_curved_shell_8slot.sfproj.json")
    if proj_arg and Path(proj_arg).is_file():
        proj = StudioProject.load(proj_arg)
    elif demo_pub.is_file():
        proj = StudioProject.load(demo_pub)

    logger.info(
        "Avvio SurfaceForge Studio v%s (project=%s, frozen=%s, pid=%d, build_sha=%s)",
        STUDIO_VERSION,
        proj.name if proj else "default",
        is_frozen(),
        os.getpid(),
        bmeta_boot.get("build_sha", "unknown"),
    )
    win = MainWindow(initial_project=proj)
    win.show()

    if uat_r3_smoke_dir_str:
        return _run_uat_r3_smoke(app, win, Path(uat_r3_smoke_dir_str), logger)
    if univ_smoke_dir_str:
        return _run_universal_smoke(app, win, Path(univ_smoke_dir_str), logger)
    if smoke_dir_str:
        return _run_beta_smoke(app, win, Path(smoke_dir_str), logger)
    if os.environ.get("SURFACEFORGE_NO_EXEC") == "1":
        return 0
    return int(app.exec())


if __name__ == "__main__":
    multiprocessing.freeze_support()
    raise SystemExit(main())
