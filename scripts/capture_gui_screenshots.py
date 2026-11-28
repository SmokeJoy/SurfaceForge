"""Real GUI Screenshot & End-to-End GUI -> Engine -> 3MF -> Offline Anycubic Slicer Test (Studio v0.2 Alpha)."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PySide6.QtCore import QEventLoop, QTimer
from PySide6.QtWidgets import QApplication

from desktop.main_window import MainWindow
from desktop.project_io import StudioProject


def _process_events(ms: int = 250) -> None:
    loop = QEventLoop()
    QTimer.singleShot(ms, loop.quit)
    loop.exec()


def main() -> None:
    out_dir = ROOT / "evidence" / "phase6_gui_screenshots"
    out_dir.mkdir(parents=True, exist_ok=True)
    os.environ["SURFACEFORGE_NO_DIALOGS"] = "1"

    app = QApplication.instance() or QApplication(sys.argv)
    proj = StudioProject.load(ROOT / "examples" / "demo_curved_shell_8slot.sfproj.json")
    proj.quality_preset = "FAST"
    proj.layer_height_mm = 0.16
    proj.infill_density = "15%"
    proj.optical_mode = "direct_bg_optical_roi"
    proj.output_dir = "evidence/phase6_gui_screenshots/_e2e_exports"

    win = MainWindow(initial_project=proj)
    win.show()
    _process_events(350)

    # 1. Run Engine synchronously via Qt signal completion loop
    done_engine = {"ok": False, "err": None, "res": None}
    loop_eng = QEventLoop()
    win._on_run_engine()
    assert win._engine_worker is not None
    win._engine_worker.finished_ok.connect(lambda r: (done_engine.update({"ok": True, "res": r}), loop_eng.quit()))
    win._engine_worker.failed.connect(lambda e: (done_engine.update({"ok": False, "err": e}), loop_eng.quit()))
    QTimer.singleShot(120_000, loop_eng.quit)
    loop_eng.exec()
    _process_events(350)
    assert done_engine["ok"], f"GUI EngineRunWorker failed: {done_engine['err']}"

    # Capture 01: Full MainWindow with Non-Destructive 3D Viewport & Functional Audit
    win.left_tabs.setCurrentIndex(2)  # Show Functional Check & Quality tab
    win.right_tabs.setCurrentIndex(0)  # Show 3D Non-Destructive Viewport
    _process_events(250)
    p1 = out_dir / "01_studio_v02_main_3d_viewport.png"
    win.grab().save(str(p1))

    # Capture 02: Z Cross-Section Clipping (65%) + Isolated StructuralCore Layer
    win.viewport3d.sl_clip.setValue(65)
    core_idx = win.viewport3d.cb_layer.findText("StructuralCore_F0")
    if core_idx < 0:
        for i in range(win.viewport3d.cb_layer.count()):
            if "Core" in win.viewport3d.cb_layer.itemText(i):
                core_idx = i
                break
    if core_idx >= 0:
        win.viewport3d.cb_layer.setCurrentIndex(core_idx)
    _process_events(250)
    p2 = out_dir / "02_studio_v02_clipping_and_materials.png"
    win.grab().save(str(p2))

    # Reset layer & clipping back for remaining UI views
    win.viewport3d.cb_layer.setCurrentIndex(0)
    win.viewport3d.sl_clip.setValue(100)

    # Capture 03: Calibration Tab (Database + Photo Extractor UI)
    win.right_tabs.setCurrentIndex(2)
    win.left_tabs.setCurrentIndex(1)  # Show 1-8 Filament table on left
    _process_events(250)
    p3 = out_dir / "03_studio_v02_calibration_tab.png"
    win.grab().save(str(p3))

    # 2. Run Offline Slicer via GUI OfflineSlicerWorker -> AnycubicSlicerNext
    win.right_tabs.setCurrentIndex(1)  # Original / Result comparison
    win.left_tabs.setCurrentIndex(2)   # Slicer report
    done_slice = {"ok": False, "err": None, "res": None}
    loop_sl = QEventLoop()
    win._on_slice_offline()
    assert win._slicer_worker is not None
    win._slicer_worker.finished_ok.connect(lambda r: (done_slice.update({"ok": True, "res": r}), loop_sl.quit()))
    win._slicer_worker.failed.connect(lambda e: (done_slice.update({"ok": False, "err": e}), loop_sl.quit()))
    QTimer.singleShot(120_000, loop_sl.quit)
    loop_sl.exec()
    _process_events(350)
    assert done_slice["ok"], f"GUI OfflineSlicerWorker failed: {done_slice['err']}"

    p4 = out_dir / "04_studio_v02_slicer_e2e_report.png"
    win.grab().save(str(p4))

    def _rel(p_str: str) -> str:
        try:
            return Path(p_str).resolve().relative_to(ROOT.resolve()).as_posix()
        except Exception:
            return Path(p_str).name

    slicer_clean = dict(done_slice["res"])
    if "threemf" in slicer_clean:
        slicer_clean["threemf"] = _rel(str(slicer_clean["threemf"]))

    e2e = {
        "gui_version": win.windowTitle(),
        "screenshots": [_rel(str(p)) for p in (p1, p2, p3, p4)],
        "engine_e2e": {
            "engine_used": done_engine["res"]["engine_used"],
            "elapsed_s": done_engine["res"]["elapsed_s"],
            "metrics": done_engine["res"]["metrics"],
            "collision_audit": done_engine["res"]["collision_audit"],
            "exported_3mf": [_rel(x) for x in done_engine["res"]["exported_3mf"]],
        },
        "slicer_e2e": slicer_clean,
    }
    (out_dir / "gui_e2e_report.json").write_text(json.dumps(e2e, indent=2), encoding="utf-8")
    win.close()
    print("GUI E2E & SCREENSHOTS CAPTURED OK")


if __name__ == "__main__":
    main()
