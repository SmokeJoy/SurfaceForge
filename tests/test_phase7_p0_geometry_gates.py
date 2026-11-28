"""Phase 7 P0 RED-to-GREEN Adversarial & Regression Tests (Gate P7-R1).

Covers all 4 P0 blocks mandated in Issue #1:
- P0.1: Fail-closed EngineRunWorker (no silent fallback to heightfield or synthetic demo)
- P0.2: Minimum structural wall (planar + sloped 45 deg), no invented 3mm thickness,
        3D boolean subtraction of internal protected_boxes, protect_multi_hit_rear
- P0.3: Strict deterministic partition, symmetric difference audit, unrounded thresholds,
        equal gap+overlap adversarial check, 0-paintable case, 3MF roundtrip verification
- P0.4: Real GUI auto-splitter, oversize fail-closed when split=False, explicit ACE physical
        slot mapping [1, 4, 7], gate-blocked export & clearing stale _last_exported_3mfs
"""
from __future__ import annotations

import os
from pathlib import Path
import xml.etree.ElementTree as ET
import zipfile

import manifold3d as m3d
import numpy as np
from PIL import Image
import pytest
import trimesh

from desktop.project_io import FilamentSlotConfig, StudioProject
from desktop.workers import EngineRunWorker
from engine.export.threemf import MaterialSpec, export_multimaterial_3mf
from engine.geometry.nondestructive_engine import (
    PaintableSurfaceMask,
    ProtectedGeometryMask,
    apply_nondestructive_surface_painting,
    manifold_to_trimesh,
    trimesh_to_manifold,
    verify_nondestructive_complementary,
)
from engine.optics.multifilament import default_vice_city_8_palette


def _rgb_image(w: int = 48, h: int = 48) -> Image.Image:
    yy, xx = np.mgrid[0:h, 0:w]
    arr = np.stack([
        np.clip(220 - 2 * xx, 20, 240),
        np.clip(60 + 3 * yy, 20, 240),
        np.clip(180 - xx + yy, 20, 240),
    ], axis=-1).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def _run_worker_sync(proj: StudioProject) -> tuple[list[dict], list[str]]:
    res_list: list[dict] = []
    err_list: list[str] = []
    w = EngineRunWorker(proj)
    w.finished_ok.connect(res_list.append)
    w.failed.connect(err_list.append)
    w.run()
    return res_list, err_list


# ---------------------------------------------------------------------------
# P0.1: Fail-Closed GUI Worker (No silent fallback to destructive heightfield)
# ---------------------------------------------------------------------------

def test_p0_1_missing_model_fails_closed_without_synthetic_fallback(tmp_path: Path) -> None:
    img_p = tmp_path / "art.png"
    _rgb_image().save(img_p)
    proj = StudioProject.default_vice_city_8slot()
    proj.model_path = str(tmp_path / "does_not_exist.stl")
    proj.image_path = str(img_p)
    proj.output_dir = str(tmp_path / "out")

    res, errs = _run_worker_sync(proj)
    assert len(res) == 0, "Missing model MUST NOT fall back to synthetic fixture!"
    assert len(errs) == 1
    assert list((tmp_path / "out").glob("*.3mf")) == []


def test_p0_1_malformed_mesh_fails_closed(tmp_path: Path) -> None:
    bad_stl = tmp_path / "corrupt.stl"
    bad_stl.write_text("not a valid binary or ascii stl at all", encoding="utf-8")
    img_p = tmp_path / "art.png"
    _rgb_image().save(img_p)
    proj = StudioProject.default_vice_city_8slot()
    proj.model_path = str(bad_stl)
    proj.image_path = str(img_p)
    proj.output_dir = str(tmp_path / "out")

    res, errs = _run_worker_sync(proj)
    assert len(res) == 0, "Corrupt mesh MUST fail closed and never emit legacy heightfield!"
    assert len(errs) == 1
    assert list((tmp_path / "out").glob("*.3mf")) == []


def test_p0_1_non_manifold_or_kernel_error_fails_closed(tmp_path: Path, monkeypatch) -> None:
    box_stl = tmp_path / "box.stl"
    trimesh.creation.box((60.0, 50.0, 4.0)).export(box_stl)
    img_p = tmp_path / "art.png"
    _rgb_image().save(img_p)

    import desktop.workers as dw
    monkeypatch.setattr(dw, "trimesh_to_manifold", lambda *a, **kw: (_ for _ in ()).throw(ValueError("simulated manifold error")))

    proj = StudioProject.default_vice_city_8slot()
    proj.model_path = str(box_stl)
    proj.image_path = str(img_p)
    proj.output_dir = str(tmp_path / "out")

    res, errs = _run_worker_sync(proj)
    assert len(res) == 0, "Kernel error MUST fail closed instead of dropping rear geometry via heightfield!"
    assert len(errs) == 1
    assert "simulated manifold error" in errs[0]


def test_p0_1_explicit_destructive_preview_mode_flags_non_functional(tmp_path: Path) -> None:
    box_stl = tmp_path / "box.stl"
    trimesh.creation.box((60.0, 50.0, 4.0)).export(box_stl)
    img_p = tmp_path / "art.png"
    _rgb_image().save(img_p)

    proj = StudioProject.default_vice_city_8slot()
    proj.use_nondestructive_engine = False
    proj.allow_destructive_preview_fallback = True  # explicit opt-in preview only
    proj.model_path = str(box_stl)
    proj.image_path = str(img_p)
    proj.output_dir = str(tmp_path / "out")

    res, errs = _run_worker_sync(proj)
    assert not errs
    assert len(res) == 1
    assert res[0]["is_functional_printable"] is False


# ---------------------------------------------------------------------------
# P0.2: Structural Wall Guarantee, Slope Wall, 3D Protected Volumes, Multi-Hit
# ---------------------------------------------------------------------------

def test_p0_2_thin_wall_below_minimum_carves_zero_structural_material() -> None:
    # 1.20 mm thin plate < min_structural_wall_mm=1.60 -> ZERO pocket carving allowed!
    mf_orig = m3d.Manifold.cube([60.0, 50.0, 1.20], center=True).translate([0.0, 0.0, 0.60])
    mesh = manifold_to_trimesh(mf_orig)
    filaments = default_vice_city_8_palette()

    res = apply_nondestructive_surface_painting(
        mesh,
        _rgb_image(),
        filaments,
        paint_mask=PaintableSurfaceMask(mode="+Z", min_normal_cos=0.25),
        protected_mask=ProtectedGeometryMask(min_structural_wall_mm=1.60, protect_low_thickness_fallback="direct_color"),
        nx=36,
        ny=32,
        orig_manifold=mf_orig,
    )
    orig_v = float(mf_orig.volume())
    core_v = float(res.core_manifold.volume())
    assert abs(core_v - orig_v) <= 1e-3, f"Thin wall (1.2mm < 1.6mm) was carved! core={core_v:.3f} vs orig={orig_v:.3f}"
    assert len(res.material_manifolds) == 0


def test_p0_2_sloped_45deg_wall_checks_perpendicular_thickness() -> None:
    # A 45-degree sloped slab with vertical Z thickness = 2.0 mm has true perpendicular thickness = 2.0 / sqrt(2) = 1.414 mm < 1.60 mm!
    # Vertical ray along Z sees 2.0 mm > 1.60 mm, so ONLY perpendicular wall check stops carving!
    slab = m3d.Manifold.cube([60.0, 50.0, 2.0 * np.cos(np.radians(45.0))], center=True)
    # Build vertical Z=2.0 prism sheared by 45 deg along X->Z, equivalent to rotating thick plate 45 deg and ensuring vertical span = 2.0
    xs = np.linspace(-25.0, 25.0, 20)
    ys = np.linspace(-20.0, 20.0, 16)
    xx, yy = np.meshgrid(xs, ys)
    z_top = 30.0 + xx  # 45 deg slope -> normal=( -1/sqrt(2), 0, 1/sqrt(2) ), ncos_z = 0.7071
    z_bot = z_top - 2.0  # Vertical thickness is exactly 2.0 mm, so perpendicular thickness = 2.0 * 0.7071 = 1.414 mm < 1.60 mm!
    from engine.geometry.general_fixtures import _build_grid_shell
    mf_orig = _build_grid_shell(xs, ys, z_top, z_bot)
    mesh = manifold_to_trimesh(mf_orig)
    filaments = default_vice_city_8_palette()

    res = apply_nondestructive_surface_painting(
        mesh,
        _rgb_image(),
        filaments,
        paint_mask=PaintableSurfaceMask(mode="+Z", min_normal_cos=0.25),
        protected_mask=ProtectedGeometryMask(min_structural_wall_mm=1.60),
        nx=32,
        ny=24,
        orig_manifold=mf_orig,
    )
    orig_v = float(mf_orig.volume())
    core_v = float(res.core_manifold.volume())
    assert abs(core_v - orig_v) <= 1e-2, f"Sloped 1.414mm perpendicular wall was carved below 1.60mm! core={core_v:.3f} vs orig={orig_v:.3f}"


def test_p0_2_internal_buried_protected_box_subtracts_3d_volume() -> None:
    # Thick plate [0..4.0 mm] in Z; protected box buried INSIDE [1.6..3.7 mm] just beneath outer Z=4.0 surface!
    # Outer surface points have Z=4.0 so outer-point-only check misses the box [1.6..3.7],
    # while a 0.8 mm optical pocket reaching Z=3.2 would cut right through it unless subtracted in 3D!
    mf_orig = m3d.Manifold.cube([80.0, 60.0, 4.0], center=True).translate([0.0, 0.0, 2.0])
    mesh = manifold_to_trimesh(mf_orig)
    prot_box = ((-15.0, -15.0, 1.6), (15.0, 15.0, 3.7))
    box_mf = m3d.Manifold.cube([30.0, 30.0, 2.1], center=True).translate([0.0, 0.0, 2.65])

    res = apply_nondestructive_surface_painting(
        mesh,
        _rgb_image(),
        default_vice_city_8_palette(),
        paint_mask=PaintableSurfaceMask(mode="+Z", min_normal_cos=0.25),
        protected_mask=ProtectedGeometryMask(protected_boxes_min_max=[prot_box], min_structural_wall_mm=1.60),
        layer_height_mm=0.12,
        max_top_layers=6,
        nx=40,
        ny=32,
        orig_manifold=mf_orig,
    )
    core_in_box = float((res.core_manifold ^ box_mf).volume())
    orig_in_box = float((mf_orig ^ box_mf).volume())
    assert (100.0 * core_in_box / orig_in_box) >= 99.9, f"Internal protected box eroded in Core: {core_in_box:.2f}/{orig_in_box:.2f}"


def test_p0_2_single_hit_ambiguous_ray_does_not_invent_thickness() -> None:
    from engine.geometry.nondestructive_engine import _classify_ray_column
    # Single hit must NEVER assume 3.0 mm wall -> must return valid=False
    is_valid, d_out, d_in, multi = _classify_ray_column([(10.0, 10.0, 0.95, np.array([0.0, 0.0, 10.0]))])
    assert is_valid is False


# ---------------------------------------------------------------------------
# P0.3: Symmetric Difference Audit, Unrounded Thresholds, 0-Paint Case, 3MF Roundtrip
# ---------------------------------------------------------------------------

def test_p0_3_adversarial_equal_gap_plus_overlap_fails_audit() -> None:
    # Construct orig = cube(20x20x10) shifted [0..20, 0..20, 0..10]
    orig = m3d.Manifold.cube([20.0, 20.0, 10.0], center=False)
    # Remove 5x5x10 corner (gap = 250 mm3) AND overlap 5x5x10 in adjacent cell between core and mat
    gap_cut = m3d.Manifold.cube([5.0, 5.0, 10.0], center=False)
    core = orig - gap_cut
    # Place mat strictly inside orig overlapping core by same 250 mm3 elsewhere -> naive sum(core+mat) == orig,
    # OR missing 250 mm3 on left while adding 250 mm3 outside orig on right!
    mat_outside = m3d.Manifold.cube([5.0, 5.0, 10.0], center=False).translate([20.0, 0.0, 0.0])

    audit = verify_nondestructive_complementary(orig, core, {1: mat_outside})
    # Naive volume_conservation_error_pct == 0.0%, yet 250 mm3 is missing & 250 mm3 is outside CAD!
    assert audit["volume_conservation_error_pct"] == 0.0
    assert audit["symmetric_diff_mm3"] >= 499.0
    assert audit["gate_passed"] is False


def test_p0_3_unrounded_overlap_and_low_retention_fail_gate() -> None:
    orig = m3d.Manifold.cube([20.0, 20.0, 10.0], center=False)
    core = orig
    # Tiny overlap = 0.002 mm3 (> 0.001 mm3 threshold) would round nicely if rounded poorly
    tiny_overlap = m3d.Manifold.cube([0.2, 0.1, 0.1], center=False)  # vol = 0.002 mm3
    audit = verify_nondestructive_complementary(orig, core, {1: tiny_overlap})
    assert audit["gate_passed"] is False


def test_p0_3_zero_paintable_cells_passes_without_error() -> None:
    mf_orig = m3d.Manifold.cube([40.0, 40.0, 4.0], center=True).translate([0.0, 0.0, 2.0])
    mesh = manifold_to_trimesh(mf_orig)
    prot_all = ((-30.0, -30.0, -5.0), (30.0, 30.0, 10.0))
    res = apply_nondestructive_surface_painting(
        mesh,
        _rgb_image(),
        default_vice_city_8_palette(),
        protected_mask=ProtectedGeometryMask(protected_boxes_min_max=[prot_all], min_structural_wall_mm=1.60),
        nx=24,
        ny=24,
        orig_manifold=mf_orig,
    )
    assert res.gate_passed is True
    assert len(res.material_manifolds) == 0
    assert abs(float(res.core_manifold.volume()) - float(mf_orig.volume())) <= 1e-4


def test_p0_3_post_3mf_roundtrip_verification(tmp_path: Path) -> None:
    from engine.geometry.nondestructive_engine import verify_3mf_roundtrip_against_cad
    mf_orig = m3d.Manifold.cube([40.0, 40.0, 4.0], center=True).translate([0.0, 0.0, 2.0])
    mesh = manifold_to_trimesh(mf_orig)
    res = apply_nondestructive_surface_painting(
        mesh, _rgb_image(), default_vice_city_8_palette(),
        protected_mask=ProtectedGeometryMask(min_structural_wall_mm=1.60),
        nx=30, ny=30, orig_manifold=mf_orig,
    )
    parts = [(k, m, MaterialSpec(f"M{i}", (200, 100, 100), i + 1)) for k, (m, i) in res.meshes.items()]
    p3mf = tmp_path / "rt.3mf"
    export_multimaterial_3mf(parts, p3mf, bed_center_xy=(125.0, 125.0))
    rt = verify_3mf_roundtrip_against_cad(p3mf, mf_orig)
    assert rt["roundtrip_passed"] is True

    # Corrupted 3MF with missing core must FAIL roundtrip against CAD
    bad_3mf = tmp_path / "bad_rt.3mf"
    export_multimaterial_3mf(parts[1:], bad_3mf, bed_center_xy=(125.0, 125.0))
    rt_bad = verify_3mf_roundtrip_against_cad(bad_3mf, mf_orig)
    assert rt_bad["roundtrip_passed"] is False


# ---------------------------------------------------------------------------
# P0.4: Real GUI Auto-Splitter, Oversize Fail-Closed, Non-Contiguous ACE Slots & Stale Clear
# ---------------------------------------------------------------------------

def test_p0_4_oversize_shell_splits_when_enabled_and_fails_when_disabled(tmp_path: Path) -> None:
    # 290 x 270 x 4.0 mm shell exceeds Kobra 3 usable 250x250 bed
    big_stl = tmp_path / "oversize.stl"
    mf_big = m3d.Manifold.cube([290.0, 270.0, 4.0], center=True).translate([0.0, 0.0, 2.0])
    manifold_to_trimesh(mf_big).export(big_stl)
    img_p = tmp_path / "art.png"
    _rgb_image().save(img_p)

    # auto_split_kobra3=False -> MUST fail closed & emit 0 files
    proj_no_split = StudioProject.default_vice_city_8slot()
    proj_no_split.model_path = str(big_stl)
    proj_no_split.image_path = str(img_p)
    proj_no_split.auto_split_kobra3 = False
    proj_no_split.output_dir = str(tmp_path / "out_no_split")
    res_ns, errs_ns = _run_worker_sync(proj_no_split)
    assert len(res_ns) == 0
    assert len(errs_ns) == 1
    assert list((tmp_path / "out_no_split").glob("*.3mf")) == []

    # auto_split_kobra3=True -> MUST split into >=2 Kobra 3 printable modules
    proj_split = StudioProject.default_vice_city_8slot()
    proj_split.model_path = str(big_stl)
    proj_split.image_path = str(img_p)
    proj_split.auto_split_kobra3 = True
    proj_split.quality_preset = "FAST"
    proj_split.layer_height_mm = 0.16
    proj_split.output_dir = str(tmp_path / "out_split")
    res_s, errs_s = _run_worker_sync(proj_split)
    assert not errs_s
    assert len(res_s) == 1
    assert len(res_s[0]["exported_3mf"]) >= 2
    assert res_s[0]["split_summary"]["all_modules_fit_kobra3"] is True


def test_p0_4_non_contiguous_ace_physical_slots_preserved(tmp_path: Path) -> None:
    box_stl = tmp_path / "plate.stl"
    m3d.Manifold.cube([80.0, 60.0, 4.0], center=True).translate([0.0, 0.0, 2.0]).to_mesh()
    manifold_to_trimesh(m3d.Manifold.cube([80.0, 60.0, 4.0], center=True).translate([0.0, 0.0, 2.0])).export(box_stl)
    img_p = tmp_path / "art.png"
    _rgb_image().save(img_p)

    proj = StudioProject.default_vice_city_8slot()
    proj.model_path = str(box_stl)
    proj.image_path = str(img_p)
    proj.output_dir = str(tmp_path / "out_slots")
    # Select sparse physical ACE Pro bays [1, 4, 7]
    proj.filaments = [
        FilamentSlotConfig(slot=1, name="Slot1_Black", rgb=[20, 20, 24], td_mm=0.5),
        FilamentSlotConfig(slot=4, name="Slot4_Cyan", rgb=[38, 198, 226], td_mm=2.4),
        FilamentSlotConfig(slot=7, name="Slot7_Yellow", rgb=[245, 214, 56], td_mm=3.1),
    ]
    res, errs = _run_worker_sync(proj)
    assert not errs
    p3mf = Path(res[0]["exported_3mf"][0])
    with zipfile.ZipFile(p3mf, "r") as zf:
        cfg = ET.fromstring(zf.read("Metadata/model_settings.config"))
    extruders = {
        int(m.attrib["value"])
        for m in cfg.findall(".//metadata[@key='extruder']")
    }
    # Physical slots must stay subset of {1, 4, 7} (never silently renumbered to {1, 2, 3}!)
    assert extruders.issubset({1, 4, 7})
    assert (4 in extruders) or (7 in extruders)


def test_p0_4_failed_run_clears_stale_exports_and_blocks_gate_failure(tmp_path: Path, monkeypatch) -> None:
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    os.environ["SURFACEFORGE_NO_DIALOGS"] = "1"
    from PySide6.QtWidgets import QApplication
    from desktop.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    proj = StudioProject.default_vice_city_8slot()
    proj.model_path = str(tmp_path / "missing.stl")
    proj.image_path = str(Path("examples/demo_sunset_geometric_artwork.png").resolve())
    win = MainWindow(initial_project=proj)
    win._last_exported_3mfs = [str(tmp_path / "stale_old.3mf")]
    # Triggering _on_run_engine must immediately clear stale export references!
    win._on_run_engine()
    assert win._last_exported_3mfs == []
    if win._engine_worker is not None:
        win._engine_worker.wait(5000)
    win.close()
