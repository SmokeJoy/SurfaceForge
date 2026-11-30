"""Phase 7 Windows Beta Candidate packaging, runtime paths & GUI selector tests."""

from __future__ import annotations

import os
from pathlib import Path
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from desktop import STUDIO_VERSION, __version__
from desktop.app import main as studio_main
from desktop.main_window import MainWindow
from desktop.project_io import StudioProject
from desktop.runtime_paths import (
    discover_anycubic_slicer_exe,
    get_autosave_path,
    get_bundle_root,
    get_default_exports_dir,
    get_logs_dir,
    get_user_data_dir,
    is_frozen,
    resolve_output_dir,
    resolve_resource_path,
)

ROOT = Path(__file__).resolve().parent.parent


def test_beta_runtime_paths_user_data_override_and_frozen_redirect(monkeypatch, tmp_path: Path) -> None:
    user_dir = tmp_path / "sf_user"
    bundle_dir = tmp_path / "sf_bundle"
    (bundle_dir / "examples").mkdir(parents=True)
    demo_file = bundle_dir / "examples" / "demo_curved_shell_8slot.sfproj.json"
    demo_file.write_text("{}", encoding="utf-8")

    monkeypatch.setenv("SURFACEFORGE_USER_DATA_DIR", str(user_dir))
    assert get_user_data_dir() == user_dir
    assert get_logs_dir() == user_dir / "logs"
    assert get_autosave_path() == user_dir / "autosave.sfproj.json"
    assert resolve_output_dir("evidence/studio_exports") == user_dir / "exports"

    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(bundle_dir), raising=False)
    assert is_frozen() is True
    assert get_bundle_root() == bundle_dir.resolve()
    assert resolve_resource_path("examples/demo_curved_shell_8slot.sfproj.json") == demo_file
    assert resolve_output_dir("") == get_default_exports_dir()
    assert get_default_exports_dir() == user_dir / "exports"

    fake_slicer = tmp_path / "AnycubicSlicerNext.exe"
    fake_slicer.write_bytes(b"stub")
    monkeypatch.setenv("ANYCUBIC_SLICER_EXE", str(fake_slicer))
    assert discover_anycubic_slicer_exe() == fake_slicer


def test_beta_studio_startup_and_smart_hybrid_profile_selector(monkeypatch, tmp_path: Path) -> None:
    user_dir = tmp_path / "studio_isolated_user"
    monkeypatch.setenv("SURFACEFORGE_USER_DATA_DIR", str(user_dir))
    monkeypatch.setenv("SURFACEFORGE_NO_EXEC", "1")

    rc = studio_main([])
    assert rc == 0
    assert (user_dir / "logs" / "surfaceforge_studio.log").is_file()

    QApplication.instance() or QApplication([])
    demo = StudioProject.load(ROOT / "examples" / "demo_curved_shell_8slot.sfproj.json")
    assert demo.optical_mode == "smart_hybrid"
    assert demo.smart_hybrid_profile == "SMART_QUALITY"
    assert len(demo.roi_regions) == 1

    win = MainWindow(initial_project=demo)
    assert "0.2 Beta Candidate" in win.windowTitle()
    assert STUDIO_VERSION == "0.2 Beta Candidate"
    assert __version__ == "0.7.1b1"
    assert win.cb_smart_profile.currentData() == "SMART_QUALITY"
    assert "Consigliato" in win.lbl_smart_profile_hint.text()

    idx_bal = win.cb_smart_profile.findData("SMART_BALANCED")
    assert idx_bal >= 0
    win.cb_smart_profile.setCurrentIndex(idx_bal)
    assert win.project.smart_hybrid_profile == "SMART_BALANCED"
    assert abs(win.sp_swap_weight.value() - 2.2) < 1e-6
    assert "AVVISO SFONDO" in win.lbl_smart_profile_hint.text()

    idx_fast = win.cb_smart_profile.findData("SMART_FAST")
    assert idx_fast >= 0
    win.cb_smart_profile.setCurrentIndex(idx_fast)
    assert win.project.smart_hybrid_profile == "SMART_FAST"
    assert win.project.smart_hybrid_bg_max_top_layers == 0
    assert abs(win.sp_swap_weight.value() - 3.5) < 1e-6
    assert "AVVISO SFONDO" in win.lbl_smart_profile_hint.text()
    win.close()


def test_beta_packaging_files_and_spec_integrity() -> None:
    spec_text = (ROOT / "packaging" / "surfaceforge_studio.spec").read_text(encoding="utf-8")
    iss_text = (ROOT / "packaging" / "surfaceforge_beta.iss").read_text(encoding="utf-8")
    build_ps1 = (ROOT / "scripts" / "build_windows_beta.ps1").read_text(encoding="utf-8")
    install_ps1 = (ROOT / "scripts" / "install_windows_beta_local.ps1").read_text(encoding="utf-8")

    assert "console=False" in spec_text
    assert 'name="SurfaceForgeStudio"' in spec_text
    assert 'collect_all' in spec_text and '"manifold3d"' in spec_text
    assert "PrivilegesRequired=lowest" in iss_text
    assert "SurfaceForgeStudio.exe" in iss_text
    assert "pyinstaller" in build_ps1.lower()
    assert "SurfaceForgeStudio.exe" in install_ps1
