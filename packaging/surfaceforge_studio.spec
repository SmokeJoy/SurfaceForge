# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for SurfaceForge Studio Windows Beta Candidate (--onedir --windowed)."""

from __future__ import annotations

from pathlib import Path
from PyInstaller.utils.hooks import collect_all, collect_submodules

ROOT = Path(SPECPATH).resolve().parent

datas = [
    (str(ROOT / "examples"), "examples"),
    (str(ROOT / "profiles" / "anycubic_kobra3_dual_ace_v1"), "profiles/anycubic_kobra3_dual_ace_v1"),
    (str(ROOT / "desktop" / "assets"), "desktop/assets"),
    (str(ROOT / "calibration" / "coupon_v2"), "calibration/coupon_v2"),
]
build_meta_file = ROOT / "desktop" / "_build_meta.json"
if build_meta_file.is_file():
    datas.append((str(build_meta_file), "desktop"))
binaries = []
hiddenimports = []

for pkg in ("manifold3d", "trimesh", "rtree"):
    d, b, h = collect_all(pkg)
    datas += d
    binaries += b
    hiddenimports += h

for subpkg in ("engine", "desktop", "calibration"):
    hiddenimports += collect_submodules(subpkg)

hiddenimports += [
    "scipy.ndimage",
    "scipy.interpolate",
    "scipy.spatial",
    "PIL.ImageQt",
    "lxml.etree",
    "networkx",
]

excludes = [
    "pytest",
    "anycubic_mcp",
    "research",
    "tkinter",
]

a = Analysis(
    [str(ROOT / "desktop" / "app.py")],
    pathex=[str(ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=sorted(set(hiddenimports)),
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="SurfaceForgeStudio",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    icon=str(ROOT / "desktop" / "assets" / "surfaceforge_icon.ico"),
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="SurfaceForgeStudio",
)
