"""Frozen-safe runtime path resolution for SurfaceForge Studio (Windows / source)."""

from __future__ import annotations

import os
from pathlib import Path
import sys


def is_frozen() -> bool:
    """Return True when running from a frozen bundle (e.g., PyInstaller)."""
    return bool(getattr(sys, "frozen", False))


def get_executable_dir() -> Path:
    """Return directory containing the running executable (or repo root in source mode)."""
    if is_frozen():
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def get_bundle_root() -> Path:
    """Return read-only resource root containing examples/, profiles/, desktop/assets/, calibration/."""
    if is_frozen():
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            return Path(meipass).resolve()
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def get_host_default_user_data_dir() -> Path:
    """Return host OS default per-user SurfaceForge data directory (ignoring overrides)."""
    if os.name == "nt":
        local_app_data = os.environ.get("LOCALAPPDATA", "").strip()
        if local_app_data:
            return Path(local_app_data) / "SurfaceForge"
        return Path.home() / "AppData" / "Local" / "SurfaceForge"
    xdg_data = os.environ.get("XDG_DATA_HOME", "").strip()
    base = Path(xdg_data).expanduser() if xdg_data else (Path.home() / ".local" / "share")
    return base / "surfaceforge"


def get_user_data_dir() -> Path:
    """Return per-user writable data directory (respects SURFACEFORGE_USER_DATA_DIR override)."""
    override = os.environ.get("SURFACEFORGE_USER_DATA_DIR", "").strip()
    if override:
        return Path(override).expanduser()
    if os.environ.get("PYTEST_CURRENT_TEST") and os.environ.get("SURFACEFORGE_ALLOW_REAL_APPDATA_IN_TESTS") != "1":
        raise RuntimeError(
            "Refusing to access real user SurfaceForge data dir under pytest without SURFACEFORGE_USER_DATA_DIR."
        )
    return get_host_default_user_data_dir()


def get_logs_dir() -> Path:
    """Return per-user directory for rotating Studio logs."""
    return get_user_data_dir() / "logs"


def get_autosave_path() -> Path:
    """Return per-user autosave project path."""
    return get_user_data_dir() / "autosave.sfproj.json"


def get_default_exports_dir() -> Path:
    """Return writable default 3MF export directory for the current runtime mode."""
    if is_frozen() or os.environ.get("SURFACEFORGE_USER_DATA_DIR", "").strip():
        return get_user_data_dir() / "exports"
    return get_bundle_root() / "evidence" / "studio_exports"


def resolve_resource_path(path_str: str | Path) -> Path:
    """Resolve a bundled or user-provided resource path cleanly across source & frozen builds."""
    raw = str(path_str or "").strip()
    if not raw:
        return get_bundle_root()
    p = Path(raw).expanduser()
    if p.is_absolute():
        return p
    for root in (get_bundle_root(), get_executable_dir(), Path.cwd()):
        cand = root / p
        if cand.exists():
            return cand
    return get_bundle_root() / p


def resolve_output_dir(path_str: str | Path) -> Path:
    """Resolve a writable output directory, redirecting relative defaults away from frozen bundles."""
    raw = str(path_str or "").strip().replace("\\", "/")
    if not raw or (raw == "evidence/studio_exports" and (is_frozen() or os.environ.get("SURFACEFORGE_USER_DATA_DIR", "").strip())):
        return get_default_exports_dir()
    p = Path(raw).expanduser()
    if p.is_absolute():
        return p
    if is_frozen() or os.environ.get("SURFACEFORGE_USER_DATA_DIR", "").strip():
        return get_user_data_dir() / p
    return get_bundle_root() / p


def discover_anycubic_slicer_exe() -> Path | None:
    """Discover AnycubicSlicerNext.exe without assuming private workstation paths."""
    env_exe = os.environ.get("ANYCUBIC_SLICER_EXE", "").strip()
    if env_exe:
        p = Path(env_exe).expanduser()
        if p.is_file():
            return p
    if os.name == "nt":
        pf = os.environ.get("ProgramFiles", r"C:\Program Files")
        pf86 = os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")
        for base in (pf, pf86):
            cand = Path(base) / "AnycubicSlicerNext" / "AnycubicSlicerNext.exe"
            if cand.is_file():
                return cand
    return None
