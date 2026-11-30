"""Entry point for SurfaceForge Studio."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time

from desktop.runtime_paths import (
    discover_anycubic_slicer_exe,
    get_bundle_root,
    is_frozen,
    resolve_resource_path,
)

ROOT = get_bundle_root()
if not is_frozen() and str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PySide6.QtCore import QEventLoop, QTimer
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication
from desktop import STUDIO_VERSION, __version__
from desktop.logging_utils import setup_studio_logging
from desktop.main_window import MainWindow
from desktop.project_io import StudioProject


def _pump_qt(app: QApplication, ticks: int = 8) -> None:
    for _ in range(ticks):
        app.processEvents()
        time.sleep(0.02)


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


def main(argv: list[str] | None = None) -> int:
    logger = setup_studio_logging()
    args = list(argv) if argv is not None else list(sys.argv[1:])

    smoke_dir_str = os.environ.get("SURFACEFORGE_BETA_SMOKE_DIR", "").strip()
    proj_arg: str | None = None
    i = 0
    while i < len(args):
        if args[i] == "--beta-smoke-dir" and i + 1 < len(args):
            smoke_dir_str = args[i + 1]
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

    logger.info("Avvio SurfaceForge Studio v%s (project=%s, frozen=%s)", STUDIO_VERSION, proj.name if proj else "default", is_frozen())
    win = MainWindow(initial_project=proj)
    win.show()

    if smoke_dir_str:
        return _run_beta_smoke(app, win, Path(smoke_dir_str), logger)
    if os.environ.get("SURFACEFORGE_NO_EXEC") == "1":
        return 0
    return int(app.exec())


if __name__ == "__main__":
    raise SystemExit(main())
