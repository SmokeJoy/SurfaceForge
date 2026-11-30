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


# ---------------------------------------------------------------------------
# P7-R2 Blockers 1..5: End-to-End ACE Slots, Bed/Tower Layout, Functional Split,
# Atomic Staging/Preview/Lifecycle, Strict 3MF Graph & Per-Slot Roundtrip
# ---------------------------------------------------------------------------

def test_p7_r2_1_ace_slot_validation_rejects_invalid_and_duplicates() -> None:
    from engine.geometry.nondestructive_engine import validate_ace_physical_slots

    assert validate_ace_physical_slots([1, 4, 7]) == [1, 4, 7]
    for bad in ([], [0, 2], [1, 9], [1, 4, 4], [True, 2], ["4", 2], [1.5, 2]):
        with pytest.raises((ValueError, TypeError)):
            validate_ace_physical_slots(bad)  # type: ignore[arg-type]


def test_p7_r2_1_slicer_worker_non_contiguous_ace_slots_and_module_tower(tmp_path: Path, monkeypatch) -> None:
    from desktop.workers import OfflineSlicerWorker
    from engine.slicer import anycubic_profiles as ap
    from prototypes import phase2_color_benchmark as p2

    box_stl = tmp_path / "plate.stl"
    manifold_to_trimesh(m3d.Manifold.cube([80.0, 60.0, 4.0], center=True).translate([0.0, 0.0, 2.0])).export(box_stl)
    img_p = tmp_path / "art.png"
    _rgb_image().save(img_p)

    proj = StudioProject.default_vice_city_8slot()
    proj.model_path = str(box_stl)
    proj.image_path = str(img_p)
    proj.output_dir = str(tmp_path / "out_ace_slicer")
    proj.filaments = [
        FilamentSlotConfig(slot=1, name="Slot1_Black", rgb=[20, 20, 24], td_mm=0.5),
        FilamentSlotConfig(slot=4, name="Slot4_Cyan", rgb=[38, 198, 226], td_mm=2.4),
        FilamentSlotConfig(slot=7, name="Slot7_Yellow", rgb=[245, 214, 56], td_mm=3.1),
    ]
    res, errs = _run_worker_sync(proj)
    assert not errs
    mod_meta = res[0]["split_summary"]["modules"][0]
    p3mf = Path(res[0]["exported_3mf"][0])
    expected_wt = tuple(float(v) for v in mod_meta["wipe_tower_xy"])

    captured: list[dict] = []

    class _FakeSlicer:
        @staticmethod
        def run_cli(args, cwd=None, timeout=300):
            wd = Path(cwd)
            proc_cfg = (wd / "process.json").read_text(encoding="utf-8")
            import json
            p_json = json.loads(proc_cfg)
            fil_arg = args[args.index("--load-filaments") + 1].split(";")
            captured.append({
                "filaments_loaded": fil_arg,
                "wipe_tower_x": float(p_json["wipe_tower_x"][0]),
                "wipe_tower_y": float(p_json["wipe_tower_y"][0]),
            })
            actual_slots = ap.inspect_3mf_extruder_slots(wd / args[-1])
            moves = "\n".join(f"T{s - 1}\n;TYPE:Outer wall\nG1 X10 Y10 E0.5" for s in actual_slots)
            out_dir = wd / "out"
            out_dir.mkdir(exist_ok=True)
            (out_dir / "plate_1.gcode").write_text(
                f"; generated by test mock\n; estimated printing time (normal mode) = 32m 10s\n; total filament used [g] = 1.25\n{moves}\n",
                encoding="utf-8",
            )
            return 0, "ok"

    fake_exe = tmp_path / "AnycubicSlicerNext.exe"
    fake_exe.write_text("stub", encoding="utf-8")
    monkeypatch.setattr(ap, "ac_slicer", _FakeSlicer)
    monkeypatch.setattr(ap, "ANYCUBIC_EXE", fake_exe)
    monkeypatch.setattr(p2, "ac_slicer", None)

    sw = OfflineSlicerWorker([(p3mf, mod_meta)], proj)
    s_res: list[dict] = []
    s_errs: list[str] = []
    sw.finished_ok.connect(s_res.append)
    sw.failed.connect(s_errs.append)
    sw.run()
    assert not s_errs
    assert len(captured) == 1
    # Must load bays up through slot 7+ (8 slots), NEVER truncated to 3 filaments!
    assert len(captured[0]["filaments_loaded"]) >= 7
    assert len(captured[0]["filaments_loaded"]) == 8
    assert captured[0]["wipe_tower_x"] == pytest.approx(expected_wt[0], abs=1e-4)
    assert captured[0]["wipe_tower_y"] == pytest.approx(expected_wt[1], abs=1e-4)
    assert s_res[0]["modules"][0]["loaded_bay_count"] == 8
    assert s_res[0]["modules"][0]["active_color_count"] <= 3
    assert s_res[0]["modules"][0]["total_slicer_filament_g"] == pytest.approx(1.25)


def test_p7_r2_2_conservative_polygon_offset_rejects_slender_collision() -> None:
    from engine.printability.plate_splitter import _find_prime_tower_slot, _min_distance_poly_to_rect

    # Very slender elongated polygon rotated close to top-right candidate (umin..umax):
    # centroid radial inflation under-offsets thin perpendicular long faces!
    poly = np.array([
        [135.0, 212.0],
        [242.0, 212.0],
        [242.0, 214.0],
        [135.0, 214.0],
    ], dtype=np.float64)
    # Top-right tower is at (215, 215, 250, 250) -> distance is ONLY 1.0 mm (< brim 5 + clearance 4 = 9.0 mm)!
    slot = _find_prime_tower_slot(poly, brim_mm=5.0, prime_tower_mm=(35.0, 35.0), clearance_mm=4.0)
    assert slot is not None
    # Must NOT pick top-right overlapping slot; chosen alternate corner must obey true Euclidean clearance >= 9.0 mm
    assert slot != (215.0, 215.0, 250.0, 250.0)
    assert _min_distance_poly_to_rect(poly, slot) >= 9.0 - 1e-4


def test_p7_r2_2_near_boundary_export_matches_verified_layout_and_alternate_tower(tmp_path: Path) -> None:
    from engine.geometry.nondestructive_engine import _export_and_verify_tile
    from engine.printability.plate_splitter import (
        KOBRA3_MAX_Z_MM,
        KOBRA3_USABLE_MAX_MM,
        KOBRA3_USABLE_MIN_MM,
        _min_distance_poly_to_rect,
        evaluate_plate_fit,
    )
    from scipy.spatial import ConvexHull

    # L-shaped near-boundary plate (228 x 180 mm) positioned so top-right arm blocks top-right tower -> alternate corner!
    arm_h = m3d.Manifold.cube([228.0, 36.0, 4.0], center=True).translate([114.0, 162.0, 2.0])
    arm_v = m3d.Manifold.cube([40.0, 180.0, 4.0], center=True).translate([208.0, 90.0, 2.0])
    l_mf = arm_h + arm_v
    pts = manifold_to_trimesh(l_mf).vertices[:, :2]
    fit = evaluate_plate_fit(pts, z_height_mm=4.0, brim_mm=5.0, prime_tower_mm=(35.0, 35.0))
    assert fit.fits is True
    assert hasattr(fit, "placement_translation_xy_mm")
    assert fit.prime_tower_slot_mm is not None

    out_3mf = tmp_path / "l_shape_near_bound.3mf"
    rep = _export_and_verify_tile(
        [("StructuralCore_F0", l_mf, MaterialSpec("Core", (240, 240, 240), 1))],
        out_3mf,
        np.eye(4, dtype=np.float64),
        brim_mm=5.0,
        prime_tower_mm=(35.0, 35.0),
    )
    # Reload actual 3MF coordinates with XML transform applied
    with zipfile.ZipFile(out_3mf, "r") as zf:
        root = ET.fromstring(zf.read("3D/3dmodel.model"))
        ns = {"m": "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"}
        item = root.find(".//m:build/m:item", ns)
        assert item is not None
        vals = [float(x) for x in item.attrib["transform"].split()]
        tx, ty, tz = vals[9], vals[10], vals[11]
        verts = np.array(
            [[float(v.attrib["x"]) + tx, float(v.attrib["y"]) + ty, float(v.attrib["z"]) + tz]
             for v in root.findall(".//m:vertex", ns)],
            dtype=np.float64,
        )
    vmin = verts.min(axis=0)
    vmax = verts.max(axis=0)
    # Exact match to verified placed_bounds_xy_mm (zero hardcoded +4 mm discrepancy!)
    px0, py0, px1, py1 = rep["placed_bounds_xy_mm"]
    assert abs(vmin[0] - px0) < 1e-3 and abs(vmin[1] - py0) < 1e-3
    assert abs(vmax[0] - px1) < 1e-3 and abs(vmax[1] - py1) < 1e-3
    assert vmin[0] >= KOBRA3_USABLE_MIN_MM + 5.0 - 1e-3
    assert vmin[1] >= KOBRA3_USABLE_MIN_MM + 5.0 - 1e-3
    assert vmax[0] <= KOBRA3_USABLE_MAX_MM - 5.0 + 1e-3
    assert vmax[1] <= KOBRA3_USABLE_MAX_MM - 5.0 + 1e-3
    assert vmax[2] <= KOBRA3_MAX_Z_MM
    hull = ConvexHull(verts[:, :2])
    assert _min_distance_poly_to_rect(verts[hull.vertices, :2], tuple(rep["prime_tower_slot_mm"])) >= 9.0 - 1e-3


def test_p7_r2_3_split_overlapping_protected_boxes_and_impossible_cut_fails_closed(tmp_path: Path) -> None:
    from engine.geometry.nondestructive_engine import GeometryGateError, split_nondestructive_assembly_to_bed

    fils = default_vice_city_8_palette()
    # Case A: Oversize plate (300 x 120 x 4 mm) with 2 overlapping protected boxes around X midpoint
    box = m3d.Manifold.cube([300.0, 120.0, 4.0], center=True).translate([0.0, 0.0, 2.0])
    pboxes_overlap = [((-18.0, -55.0, -0.5), (12.0, 55.0, 4.5)), ((5.0, -55.0, -0.5), (38.0, 55.0, 4.5))]
    res_ok = apply_nondestructive_surface_painting(
        manifold_to_trimesh(box),
        _rgb_image(),
        fils,
        protected_mask=ProtectedGeometryMask(protected_boxes_min_max=pboxes_overlap, min_structural_wall_mm=1.60),
        nx=48,
        ny=24,
        orig_manifold=box,
    )
    assert res_ok.gate_passed is True
    split_ok = split_nondestructive_assembly_to_bed(
        res_ok, fils, tmp_path / "split_overlap_pbox", protected_boxes=pboxes_overlap, auto_split=True
    )
    assert split_ok["module_count"] >= 2
    assert split_ok["reassembly_audit"]["reassembly_passed"] is True
    assert split_ok["reassembly_audit"]["min_protected_box_single_module_retention_pct"] >= 99.9

    # Case B: Single huge protected box spanning X=[-140, +140] (280 mm > max_tile_xy): IMPOSSIBLE safe cut!
    impossible_box = [((-140.0, -55.0, -0.5), (140.0, 55.0, 4.5))]
    res_imp = apply_nondestructive_surface_painting(
        manifold_to_trimesh(box),
        _rgb_image(),
        fils,
        protected_mask=ProtectedGeometryMask(protected_boxes_min_max=impossible_box, min_structural_wall_mm=1.60),
        nx=48,
        ny=24,
        orig_manifold=box,
    )
    out_imp = tmp_path / "split_impossible"
    with pytest.raises(GeometryGateError):
        split_nondestructive_assembly_to_bed(
            res_imp, fils, out_imp, protected_boxes=impossible_box, auto_split=True
        )
    assert not list(out_imp.rglob("*.3mf"))


def test_p7_r2_3_split_uses_full_union_bounds_and_reassembles_in_cad_frame(tmp_path: Path) -> None:
    from engine.geometry.nondestructive_engine import NonDestructiveResult, split_nondestructive_assembly_to_bed

    fils = default_vice_city_8_palette()[:2]
    # Core spans X in [-80, 80] (160 mm - would look like 1-plate fit if checking only core!),
    # while Decor_F1 extends X in [-140, 140] (280 mm - MUST trigger split using full union bounds!)
    core_mf = m3d.Manifold.cube([160.0, 90.0, 4.0], center=True).translate([0.0, 0.0, 2.0])
    wing_l = m3d.Manifold.cube([60.0, 90.0, 4.0], center=True).translate([-110.0, 0.0, 2.0])
    wing_r = m3d.Manifold.cube([60.0, 90.0, 4.0], center=True).translate([110.0, 0.0, 2.0])
    decor_mf = wing_l + wing_r
    orig_mf = core_mf + decor_mf

    syn_res = NonDestructiveResult(
        original_manifold=orig_mf,
        core_manifold=core_mf,
        material_manifolds={1: decor_mf},
        meshes={
            "StructuralCore_F0": (manifold_to_trimesh(core_mf), 0),
            "Decor_F1": (manifold_to_trimesh(decor_mf), 1),
        },
        simulated_srgb=np.zeros((2, 2, 3)),
        target_srgb=np.zeros((2, 2, 3)),
        metrics={"mean_delta_e_2000": 0.0, "ssim": 1.0},
        collision_audit={"gate_passed": True},
        thickness_audit={},
        used_filament_indices=[0, 1],
        solve_time_s=0.0,
        gate_passed=True,
        gate_failures=[],
    )
    rep = split_nondestructive_assembly_to_bed(syn_res, fils, tmp_path / "union_bounds", auto_split=True)
    assert rep["module_count"] >= 2
    assert rep["mechanical_joints_modeled"] is False
    assert Path(rep["manifest_path"]).is_file()
    assert rep["reassembly_audit"]["reassembly_passed"] is True
    assert rep["reassembly_audit"]["symmetric_diff_mm3"] <= 0.01
    assert rep["reassembly_audit"]["max_pairwise_overlap_mm3"] <= 0.001
    for m in rep["modules"]:
        assert "cad_to_bed_4x4" in m and "bed_to_cad_4x4" in m


def test_p7_r2_3_second_module_failure_leaves_zero_partial_files(tmp_path: Path, monkeypatch) -> None:
    from engine.geometry import nondestructive_engine as nde

    fils = default_vice_city_8_palette()
    big = m3d.Manifold.cube([300.0, 120.0, 4.0], center=True).translate([0.0, 0.0, 2.0])
    res = apply_nondestructive_surface_painting(manifold_to_trimesh(big), _rgb_image(), fils, nx=36, ny=24, orig_manifold=big)

    out_dir = tmp_path / "atomic_split_out"
    out_dir.mkdir(parents=True)
    prior_file = out_dir / "previous_valid.3mf"
    prior_file.write_bytes(b"VALID_PRIOR")

    orig_fn = nde._export_and_verify_tile
    calls = {"n": 0}

    def _fail_second(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] >= 2:
            raise nde.GeometryGateError("Simulated second module export failure")
        return orig_fn(*args, **kwargs)

    monkeypatch.setattr(nde, "_export_and_verify_tile", _fail_second)
    with pytest.raises(nde.GeometryGateError, match="second module"):
        nde.split_nondestructive_assembly_to_bed(res, fils, out_dir, auto_split=True)

    # Prior file MUST remain untouched; ZERO partial module files or staging leftovers in out_dir!
    assert prior_file.read_bytes() == b"VALID_PRIOR"
    assert list(out_dir.rglob("*studio_nondestructive*.3mf")) == []
    assert not [p for p in out_dir.iterdir() if p.name.startswith(".staging_")]


def test_p7_r2_4_non_functional_preview_not_stored_as_printable_export(tmp_path: Path) -> None:
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    os.environ["SURFACEFORGE_NO_DIALOGS"] = "1"
    from PySide6.QtWidgets import QApplication
    from desktop.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    proj = StudioProject.default_vice_city_8slot()
    win = MainWindow(initial_project=proj)
    prev_3mf = str(tmp_path / "preview_only.3mf")
    win._on_engine_finished({
        "elapsed_s": 0.5,
        "engine_used": "conformal_grid_non_functional_preview",
        "is_functional_printable": False,
        "metrics": {"mean_delta_e_2000": 9.0, "ssim": 0.85},
        "collision_audit": {"note": "Non-functional heightfield preview only"},
        "thickness_audit": {},
        "exported_3mf": [prev_3mf],
        "target_srgb": np.zeros((4, 4, 3)),
        "simulated_srgb": np.zeros((4, 4, 3)),
        "pts_3d": np.zeros((4, 3)),
        "cols_3d": np.zeros((4, 3)),
        "nrms_3d": np.tile([0.0, 0.0, 1.0], (4, 1)),
        "material_layers": {},
        "protected_pts": None,
    })
    assert win._last_exported_3mfs == []
    assert getattr(win, "_last_preview_3mfs", None) == [prev_3mf]
    rep = win.txt_report.toPlainText()
    assert "NON-FUNZIONALE" in rep or "NON VALIDATA" in rep
    assert "REPORT VERIFICA FUNZIONALE" not in rep
    assert "Esportazione non-distruttiva completata" not in win.statusBar().currentMessage()
    win.close()


def test_p7_r2_4_failed_and_cancelled_run_preserve_prior_files_and_reset_ui(tmp_path: Path) -> None:
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    os.environ["SURFACEFORGE_NO_DIALOGS"] = "1"
    from PySide6.QtWidgets import QApplication
    from desktop.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    out_dir = tmp_path / "gui_out"
    out_dir.mkdir(parents=True)
    prior = out_dir / "studio_nondestructive_export.3mf"
    prior.write_bytes(b"KEEP_ME")

    # Failing run preserves prior file on disk and resets UI
    proj_fail = StudioProject.default_vice_city_8slot()
    proj_fail.model_path = str(tmp_path / "does_not_exist.stl")
    proj_fail.image_path = str(Path("examples/demo_sunset_geometric_artwork.png").resolve())
    proj_fail.output_dir = str(out_dir)
    res_f, errs_f = _run_worker_sync(proj_fail)
    assert len(res_f) == 0 and len(errs_f) == 1
    assert prior.read_bytes() == b"KEEP_ME"

    # Cancelled worker signal unlocks MainWindow buttons and keeps _last_exported_3mfs empty
    proj_can = StudioProject.default_vice_city_8slot()
    proj_can.model_path = str(Path("examples/shell_with_clips_fixture.stl").resolve())
    proj_can.image_path = str(Path("examples/demo_sunset_geometric_artwork.png").resolve())
    proj_can.output_dir = str(out_dir)
    win = MainWindow(initial_project=proj_can)
    win._set_busy(True)
    w = EngineRunWorker(proj_can)
    w.cancelled.connect(win._on_worker_cancelled)
    w.finished_ok.connect(win._on_engine_finished)
    w.failed.connect(win._on_worker_error)
    w.cancel()
    w.run()
    app.processEvents()
    assert win._last_exported_3mfs == []
    assert win.btn_run_engine.isEnabled() is True
    assert win.btn_cancel.isEnabled() is False
    assert prior.read_bytes() == b"KEEP_ME"
    win.close()


def test_p7_r2_4_offline_slicer_batches_all_modules_with_distinct_reports(tmp_path: Path, monkeypatch) -> None:
    from desktop.workers import OfflineSlicerWorker
    from engine.slicer import anycubic_profiles as ap
    from prototypes import phase2_color_benchmark as p2

    mod1 = tmp_path / "mod_1.3mf"
    mod2 = tmp_path / "mod_2.3mf"
    b = trimesh.creation.box([20, 20, 2]).apply_translation([0, 0, 1])
    export_multimaterial_3mf([("Core", b, MaterialSpec("Core", (20, 20, 24), 1))], mod1, bed_center_xy=(80.0, 80.0))
    export_multimaterial_3mf([("Core", b, MaterialSpec("Core", (38, 198, 226), 4))], mod2, bed_center_xy=(120.0, 120.0))

    calls: list[dict] = []

    class _FakeSlicer:
        @staticmethod
        def run_cli(args, cwd=None, timeout=300):
            import json
            wd = Path(cwd)
            p_json = json.loads((wd / "process.json").read_text(encoding="utf-8"))
            calls.append({
                "file": args[-1],
                "wt": (float(p_json["wipe_tower_x"][0]), float(p_json["wipe_tower_y"][0])),
            })
            actual_slots = ap.inspect_3mf_extruder_slots(wd / args[-1])
            moves = "\n".join(f"T{s - 1}\n;TYPE:Outer wall\nG1 X10 Y10 E0.5" for s in actual_slots)
            (wd / "out").mkdir(exist_ok=True)
            (wd / "out" / "plate_1.gcode").write_text(
                f"; estimated printing time (normal mode) = 15m 00s\n; total filament used [g] = {len(calls)}.00\n{moves}\n",
                encoding="utf-8",
            )
            return 0, "ok"

    fake_exe = tmp_path / "AnycubicSlicerNext.exe"
    fake_exe.write_text("stub", encoding="utf-8")
    monkeypatch.setattr(ap, "ac_slicer", _FakeSlicer)
    monkeypatch.setattr(ap, "ANYCUBIC_EXE", fake_exe)
    monkeypatch.setattr(p2, "ac_slicer", None)

    proj = StudioProject.default_vice_city_8slot()
    proj.filaments = [
        FilamentSlotConfig(slot=1, name="Slot1_Black", rgb=[20, 20, 24], td_mm=0.5),
        FilamentSlotConfig(slot=4, name="Slot4_Cyan", rgb=[38, 198, 226], td_mm=2.4),
    ]
    sw = OfflineSlicerWorker(
        [(mod1, {"wipe_tower_xy": [215.0, 215.0]}), (mod2, {"wipe_tower_xy": [5.0, 215.0]})],
        proj,
    )
    out: list[dict] = []
    errs: list[str] = []
    sw.finished_ok.connect(out.append)
    sw.failed.connect(errs.append)
    sw.run()
    assert not errs
    assert len(calls) == 2
    assert calls[0]["wt"] == pytest.approx((215.0, 215.0))
    assert calls[1]["wt"] == pytest.approx((5.0, 215.0))
    assert len(out[0]["modules"]) == 2
    assert out[0]["modules"][0]["threemf"] != out[0]["modules"][1]["threemf"]
    assert out[0]["modules"][0]["total_slicer_filament_g"] == pytest.approx(1.0)
    assert out[0]["modules"][1]["total_slicer_filament_g"] == pytest.approx(2.0)


def test_p7_r2_5_roundtrip_rejects_tampered_3mf_files(tmp_path: Path) -> None:
    from engine.geometry.nondestructive_engine import verify_3mf_roundtrip_against_cad

    m1 = m3d.Manifold.cube([30.0, 30.0, 2.0], center=True).translate([60.0, 60.0, 1.0])
    m4 = m3d.Manifold.cube([10.0, 10.0, 0.48], center=True).translate([52.0, 60.0, 2.24])
    m7 = m3d.Manifold.cube([10.0, 10.0, 0.48], center=True).translate([68.0, 60.0, 2.24])
    expected_union = m1 + m4 + m7
    expected_slots = {1: m1, 4: m4, 7: m7}

    base_3mf = tmp_path / "valid.3mf"
    export_multimaterial_3mf(
        [
            ("StructuralCore_S1", manifold_to_trimesh(m1), MaterialSpec("S1", (20, 20, 24), 1)),
            ("Decor_S4", manifold_to_trimesh(m4), MaterialSpec("S4", (38, 198, 226), 4)),
            ("Decor_S7", manifold_to_trimesh(m7), MaterialSpec("S7", (245, 214, 56), 7)),
        ],
        base_3mf,
        bed_center_xy=(60.0, 60.0),
    )
    ok_rt = verify_3mf_roundtrip_against_cad(
        base_3mf, expected_union, expected_slot_manifolds=expected_slots, compare_in_bed_frame=True
    )
    assert ok_rt["roundtrip_passed"] is True

    def _clone_with_xml_edit(dest: Path, model_fn=None, cfg_fn=None) -> None:
        with zipfile.ZipFile(base_3mf, "r") as zin, zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED) as zout:
            for item in zin.infolist():
                data = zin.read(item.filename)
                if item.filename == "3D/3dmodel.model" and model_fn is not None:
                    data = model_fn(data.decode("utf-8")).encode("utf-8")
                elif item.filename == "Metadata/model_settings.config" and cfg_fn is not None:
                    data = cfg_fn(data.decode("utf-8")).encode("utf-8")
                zout.writestr(item, data)

    # 1. Remove one <component> from assembly while leaving <object> orphaned in <resources>
    t1 = tmp_path / "tamper_removed_component.3mf"
    _clone_with_xml_edit(t1, model_fn=lambda s: s.replace('<component objectid="4"/>', ""))
    assert verify_3mf_roundtrip_against_cad(t1, expected_union, expected_slot_manifolds=expected_slots, compare_in_bed_frame=True)["roundtrip_passed"] is False

    # 2. Translate <item transform=...> by +2.0 mm in X (even with compare_in_bed_frame=True)
    import re
    t2 = tmp_path / "tamper_translated_item.3mf"
    _clone_with_xml_edit(
        t2,
        model_fn=lambda s: re.sub(
            r'transform="1 0 0 0 1 0 0 0 1 [^"]*"',
            'transform="1 0 0 0 1 0 0 0 1 2.00000000 0.00000000 0"',
            s,
            count=1,
        ),
    )
    assert verify_3mf_roundtrip_against_cad(t2, expected_union, expected_slot_manifolds=expected_slots, compare_in_bed_frame=True)["roundtrip_passed"] is False

    # 3. Swap extruder slots (4 <-> 7) in Metadata/model_settings.config
    t3 = tmp_path / "tamper_swapped_slots.3mf"
    _clone_with_xml_edit(
        t3,
        cfg_fn=lambda s: s.replace('value="4"', 'value="99"').replace('value="7"', 'value="4"').replace('value="99"', 'value="7"'),
    )
    assert verify_3mf_roundtrip_against_cad(t3, expected_union, expected_slot_manifolds=expected_slots, compare_in_bed_frame=True)["roundtrip_passed"] is False

    # 4. Duplicate <item> in <build>
    t4 = tmp_path / "tamper_dup_build.3mf"
    _clone_with_xml_edit(
        t4,
        model_fn=lambda s: s.replace("</build>", '    <item objectid="5" transform="1 0 0 0 1 0 0 0 1 0 0 0"/>\n  </build>'),
    )
    assert verify_3mf_roundtrip_against_cad(t4, expected_union, expected_slot_manifolds=expected_slots, compare_in_bed_frame=True)["roundtrip_passed"] is False


# ---------------------------------------------------------------------------
# P7-R3 Final P0 Closure: Batch Time Totals, Lossy Slot Coercion & G-code
# Extrusion Slot Verification, Cooperative Cancel, Verified vs External Tagging
# ---------------------------------------------------------------------------

def test_p7_r3_1_batch_slicer_sums_module_times_and_handles_unknown_time(tmp_path: Path, monkeypatch) -> None:
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    os.environ["SURFACEFORGE_NO_DIALOGS"] = "1"
    from PySide6.QtWidgets import QApplication
    from desktop.main_window import MainWindow
    from desktop.workers import OfflineSlicerWorker
    from engine.slicer import anycubic_profiles as ap
    from prototypes import phase2_color_benchmark as p2

    mod1 = tmp_path / "m1.3mf"
    mod2 = tmp_path / "m2.3mf"
    b = trimesh.creation.box([20, 20, 2]).apply_translation([0, 0, 1])
    export_multimaterial_3mf([("Core", b, MaterialSpec("Core", (20, 20, 24), 1))], mod1, bed_center_xy=(80.0, 80.0))
    export_multimaterial_3mf([("Core", b, MaterialSpec("Core", (38, 198, 226), 4))], mod2, bed_center_xy=(120.0, 120.0))

    mode = {"idx": 0, "times": ["1h 10m 20s", "55m 50s"]}

    class _FakeSlicer:
        @staticmethod
        def run_cli(args, cwd=None, timeout=300):
            wd = Path(cwd)
            i = mode["idx"]
            mode["idx"] += 1
            t_str = mode["times"][i]
            t_hdr = f"; estimated printing time (normal mode) = {t_str}\n" if t_str is not None else ""
            tool = "T0" if i == 0 else "T3"
            (wd / "out").mkdir(exist_ok=True)
            (wd / "out" / "plate_1.gcode").write_text(
                f"{t_hdr}; total filament used [g] = 10.00\n{tool}\n;TYPE:Outer wall\nG1 X10 Y10 E0.5\n",
                encoding="utf-8",
            )
            return 0, "ok"

    fake_exe = tmp_path / "AnycubicSlicerNext.exe"
    fake_exe.write_text("stub", encoding="utf-8")
    monkeypatch.setattr(ap, "ac_slicer", _FakeSlicer)
    monkeypatch.setattr(ap, "ANYCUBIC_EXE", fake_exe)
    monkeypatch.setattr(p2, "ac_slicer", None)

    proj = StudioProject.default_vice_city_8slot()
    proj.filaments = [
        FilamentSlotConfig(slot=1, name="S1", rgb=[20, 20, 24], td_mm=0.5),
        FilamentSlotConfig(slot=4, name="S4", rgb=[38, 198, 226], td_mm=2.4),
    ]

    # Case A: distinct valid estimated times -> sum = 4220 + 3350 = 7570 s = "2h 06m 10s"
    sw = OfflineSlicerWorker(
        [(mod1, {"wipe_tower_xy": [207.5, 207.5]}), (mod2, {"wipe_tower_xy": [207.5, 207.5]})],
        proj,
        source_kind="verified_session_export",
    )
    out: list[dict] = []
    errs: list[str] = []
    sw.finished_ok.connect(out.append)
    sw.failed.connect(errs.append)
    sw.run()
    assert not errs
    assert out[0]["total_time_seconds"] == 7570
    assert out[0]["time_normal"] == "2h 06m 10s"
    assert out[0]["time_estimate_status"] == "ESTIMATED_SLICER_OFFLINE"
    assert len(out[0]["per_module_times"]) == 2
    assert out[0]["source_kind"] == "verified_session_export"

    app = QApplication.instance() or QApplication([])
    win = MainWindow(initial_project=proj)
    win._on_slicer_finished(out[0])
    rep = win.txt_report.toPlainText()
    assert "2h 06m 10s" in rep
    assert "stimato" in rep.lower() and "non misurato" in rep.lower()
    assert "2h 06m 10s" in win.statusBar().currentMessage()
    win.close()

    # Case B: missing time in module 2 -> MUST report UNKNOWN instead of copying module 1's time!
    mode["idx"] = 0
    mode["times"] = ["1h 10m 20s", None]
    sw2 = OfflineSlicerWorker(
        [(mod1, {"wipe_tower_xy": [207.5, 207.5]}), (mod2, {"wipe_tower_xy": [207.5, 207.5]})],
        proj,
        source_kind="external_diagnostic_3mf",
    )
    out2: list[dict] = []
    errs2: list[str] = []
    sw2.finished_ok.connect(out2.append)
    sw2.failed.connect(errs2.append)
    sw2.run()
    assert not errs2
    assert out2[0]["total_time_seconds"] is None
    assert out2[0]["time_normal"] == "UNKNOWN"
    assert out2[0]["time_estimate_status"] == "UNKNOWN"
    assert out2[0]["source_kind"] == "external_diagnostic_3mf"


def test_p7_r3_2_slot_validation_rejects_lossy_coercion_and_post_export_config_mismatch(tmp_path: Path, monkeypatch) -> None:
    from desktop.workers import OfflineSlicerWorker
    from engine.slicer import anycubic_profiles as ap

    box_stl = tmp_path / "plate.stl"
    manifold_to_trimesh(m3d.Manifold.cube([30.0, 30.0, 2.0], center=True).translate([0.0, 0.0, 1.0])).export(box_stl)
    img_p = tmp_path / "art.png"
    _rgb_image().save(img_p)

    # 1. Lossy non-int slots (True, 1.7, "4") MUST fail closed in both EngineRunWorker and OfflineSlicerWorker
    m_path = tmp_path / "dummy.3mf"
    b = trimesh.creation.box([20, 20, 2]).apply_translation([0, 0, 1])
    export_multimaterial_3mf([("Core", b, MaterialSpec("Core", (20, 20, 24), 1))], m_path, bed_center_xy=(80.0, 80.0))

    for bad_slot in (True, 1.7, "4"):
        proj_bad = StudioProject.default_vice_city_8slot()
        proj_bad.model_path = str(box_stl)
        proj_bad.image_path = str(img_p)
        proj_bad.output_dir = str(tmp_path / "out_bad")
        proj_bad.filaments = [FilamentSlotConfig(slot=bad_slot, name="Bad", rgb=[20, 20, 24], td_mm=0.5)]  # type: ignore[arg-type]
        res_e, err_e = _run_worker_sync(proj_bad)
        assert not res_e and len(err_e) == 1

        sw_bad = OfflineSlicerWorker([(m_path, {"wipe_tower_xy": [207.5, 207.5]})], proj_bad)
        res_s: list[dict] = []
        err_s: list[str] = []
        sw_bad.finished_ok.connect(res_s.append)
        sw_bad.failed.connect(err_s.append)
        sw_bad.run()
        assert not res_s and len(err_s) == 1

    # 2. Config changed AFTER export: 3MF uses [1, 4, 7], user later changes project slots to [1, 2, 3] -> MUST fail closed
    m147 = tmp_path / "slots_147.3mf"
    export_multimaterial_3mf(
        [
            ("Core_S1", b, MaterialSpec("S1", (20, 20, 24), 1)),
            ("Decor_S4", b.copy().apply_translation([0, 0, 2]), MaterialSpec("S4", (38, 198, 226), 4)),
            ("Decor_S7", b.copy().apply_translation([0, 0, 4]), MaterialSpec("S7", (245, 214, 56), 7)),
        ],
        m147,
        bed_center_xy=(80.0, 80.0),
    )
    fake_exe = tmp_path / "AnycubicSlicerNext.exe"
    fake_exe.write_text("stub", encoding="utf-8")
    monkeypatch.setattr(ap, "ANYCUBIC_EXE", fake_exe)
    monkeypatch.setattr(ap, "ac_slicer", object())

    with pytest.raises(ValueError, match="outside configured physical_slots"):
        ap.slice_with_versioned_profile(m147, physical_slots=[1, 2, 3], work_dir=tmp_path / "work_mismatch")

    proj_changed = StudioProject.default_vice_city_8slot()
    proj_changed.filaments = [
        FilamentSlotConfig(slot=1, name="S1", rgb=[20, 20, 24], td_mm=0.5),
        FilamentSlotConfig(slot=2, name="S2", rgb=[240, 240, 240], td_mm=2.2),
        FilamentSlotConfig(slot=3, name="S3", rgb=[200, 30, 80], td_mm=1.8),
    ]
    sw_chg = OfflineSlicerWorker([(m147, {"wipe_tower_xy": [207.5, 207.5]})], proj_changed)
    res_c: list[dict] = []
    err_c: list[str] = []
    sw_chg.finished_ok.connect(res_c.append)
    sw_chg.failed.connect(err_c.append)
    sw_chg.run()
    assert not res_c and len(err_c) == 1
    assert "outside configured physical_slots" in err_c[0]


def test_p7_r3_2_gcode_model_extrusion_slot_verification_catches_mismatch_and_ignores_purge_support(tmp_path: Path, monkeypatch) -> None:
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    os.environ["SURFACEFORGE_NO_DIALOGS"] = "1"
    from PySide6.QtWidgets import QApplication
    from desktop.main_window import MainWindow
    from desktop.workers import OfflineSlicerWorker
    from engine.slicer import anycubic_profiles as ap
    from prototypes import phase2_color_benchmark as p2

    b = trimesh.creation.box([20, 20, 2]).apply_translation([0, 0, 1])
    m14 = tmp_path / "slots_14.3mf"
    export_multimaterial_3mf(
        [
            ("Core_S1", b, MaterialSpec("S1", (20, 20, 24), 1)),
            ("Decor_S4", b.copy().apply_translation([0, 0, 2]), MaterialSpec("S4", (38, 198, 226), 4)),
        ],
        m14,
        bed_center_xy=(80.0, 80.0),
    )

    scenario = {"gcode": ""}

    class _FakeSlicer:
        @staticmethod
        def run_cli(args, cwd=None, timeout=300):
            wd = Path(cwd)
            (wd / "out").mkdir(exist_ok=True)
            (wd / "out" / "plate_1.gcode").write_text(scenario["gcode"], encoding="utf-8")
            return 0, "ok"

    fake_exe = tmp_path / "AnycubicSlicerNext.exe"
    fake_exe.write_text("stub", encoding="utf-8")
    monkeypatch.setattr(ap, "ac_slicer", _FakeSlicer)
    monkeypatch.setattr(ap, "ANYCUBIC_EXE", fake_exe)
    monkeypatch.setattr(p2, "ac_slicer", None)

    proj = StudioProject.default_vice_city_8slot()
    proj.filaments = [
        FilamentSlotConfig(slot=1, name="S1", rgb=[20, 20, 24], td_mm=0.5),
        FilamentSlotConfig(slot=4, name="S4", rgb=[38, 198, 226], td_mm=2.4),
    ]

    # Case 1 PASS: Model moves on T0 & T3 (slots [1, 4]), plus unconfigured T6 ONLY in Support/Prime tower/Flush (ignored!)
    scenario["gcode"] = (
        "; estimated printing time (normal mode) = 25m 10s\n"
        "; total filament used [g] = 5.50\n"
        "T0\n;TYPE:Outer wall\nG1 X10 Y10 E0.50\n"
        "T6\n;TYPE:Support\nG1 X5 Y5 E0.20\n"
        ";TYPE:Prime tower\nG1 X207.5 Y207.5 E0.30\n"
        ";FLUSH_START\nT6\nG1 X200 Y200 E2.0\n;FLUSH_END\n"
        "T3\n;TYPE:Top surface\nG1 X12 Y12 E0.45\n"
    )
    sw_ok = OfflineSlicerWorker([(m14, {"wipe_tower_xy": [207.5, 207.5]})], proj, source_kind="external_diagnostic_3mf")
    out_ok: list[dict] = []
    err_ok: list[str] = []
    sw_ok.finished_ok.connect(out_ok.append)
    sw_ok.failed.connect(err_ok.append)
    sw_ok.run()
    assert not err_ok
    assert out_ok[0]["modules"][0]["actual_model_extruded_slots"] == [1, 4]
    assert out_ok[0]["modules"][0]["slot_verification"]["passed"] is True

    app = QApplication.instance() or QApplication([])
    win = MainWindow(initial_project=proj)
    win._on_slicer_finished(out_ok[0])
    assert "DIAGNOSTICO ESTERNO" in win.txt_report.toPlainText()
    win.close()

    # Case 2 FAIL: Unexpected slot 7 (T6) in model Outer wall
    scenario["gcode"] = (
        "; estimated printing time (normal mode) = 25m 10s\n"
        "; total filament used [g] = 5.50\n"
        "T0\n;TYPE:Outer wall\nG1 X10 Y10 E0.50\n"
        "T6\n;TYPE:Outer wall\nG1 X12 Y12 E0.50\n"
    )
    sw_unexp = OfflineSlicerWorker([(m14, {"wipe_tower_xy": [207.5, 207.5]})], proj)
    out_u: list[dict] = []
    err_u: list[str] = []
    sw_unexp.finished_ok.connect(out_u.append)
    sw_unexp.failed.connect(err_u.append)
    sw_unexp.run()
    assert not out_u and len(err_u) == 1
    assert "7" in err_u[0]

    # Case 3 FAIL: Missing expected slot 4 (T3) in model extrusions
    scenario["gcode"] = (
        "; estimated printing time (normal mode) = 25m 10s\n"
        "; total filament used [g] = 5.50\n"
        "T0\n;TYPE:Outer wall\nG1 X10 Y10 E0.50\n"
    )
    sw_miss = OfflineSlicerWorker([(m14, {"wipe_tower_xy": [207.5, 207.5]})], proj)
    out_m: list[dict] = []
    err_m: list[str] = []
    sw_miss.finished_ok.connect(out_m.append)
    sw_miss.failed.connect(err_m.append)
    sw_miss.run()
    assert not out_m and len(err_m) == 1
    assert "4" in err_m[0]


def test_p7_r3_3_cooperative_cancel_during_last_module_never_emits_success(tmp_path: Path, monkeypatch) -> None:
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    os.environ["SURFACEFORGE_NO_DIALOGS"] = "1"
    from PySide6.QtWidgets import QApplication
    from desktop.main_window import MainWindow
    from desktop.workers import OfflineSlicerWorker
    from engine.slicer import anycubic_profiles as ap
    from prototypes import phase2_color_benchmark as p2

    b = trimesh.creation.box([20, 20, 2]).apply_translation([0, 0, 1])
    mod1 = tmp_path / "m1.3mf"
    mod2 = tmp_path / "m2.3mf"
    export_multimaterial_3mf([("Core", b, MaterialSpec("Core", (20, 20, 24), 1))], mod1, bed_center_xy=(80.0, 80.0))
    export_multimaterial_3mf([("Core", b, MaterialSpec("Core", (38, 198, 226), 4))], mod2, bed_center_xy=(120.0, 120.0))

    proj = StudioProject.default_vice_city_8slot()
    proj.filaments = [
        FilamentSlotConfig(slot=1, name="S1", rgb=[20, 20, 24], td_mm=0.5),
        FilamentSlotConfig(slot=4, name="S4", rgb=[38, 198, 226], td_mm=2.4),
    ]
    sw = OfflineSlicerWorker(
        [(mod1, {"wipe_tower_xy": [207.5, 207.5]}), (mod2, {"wipe_tower_xy": [207.5, 207.5]})],
        proj,
        source_kind="verified_session_export",
    )

    state = {"n": 0}

    class _FakeSlicer:
        @staticmethod
        def run_cli(args, cwd=None, timeout=300):
            wd = Path(cwd)
            state["n"] += 1
            tool = "T0" if state["n"] == 1 else "T3"
            if state["n"] == 2:
                # Cooperative cancel requested DURING the last module's subprocess before it completes!
                sw.cancel()
            (wd / "out").mkdir(exist_ok=True)
            (wd / "out" / "plate_1.gcode").write_text(
                f"; estimated printing time (normal mode) = 20m 00s\n; total filament used [g] = 5.00\n{tool}\n;TYPE:Outer wall\nG1 X10 Y10 E0.5\n",
                encoding="utf-8",
            )
            return 0, "ok"

    fake_exe = tmp_path / "AnycubicSlicerNext.exe"
    fake_exe.write_text("stub", encoding="utf-8")
    monkeypatch.setattr(ap, "ac_slicer", _FakeSlicer)
    monkeypatch.setattr(ap, "ANYCUBIC_EXE", fake_exe)
    monkeypatch.setattr(p2, "ac_slicer", None)

    app = QApplication.instance() or QApplication([])
    win = MainWindow(initial_project=proj)
    win._set_busy(True)

    finished: list[dict] = []
    failed: list[str] = []
    cancelled: list[bool] = []
    sw.finished_ok.connect(finished.append)
    sw.failed.connect(failed.append)
    sw.cancelled.connect(lambda: cancelled.append(True))
    sw.cancelled.connect(win._on_worker_cancelled)
    sw.finished_ok.connect(win._on_slicer_finished)
    sw.failed.connect(win._on_worker_error)
    sw.run()
    app.processEvents()

    assert len(finished) == 0, "Cancelled final module MUST NEVER emit finished_ok!"
    assert len(failed) == 0
    assert len(cancelled) == 1
    assert win.btn_run_engine.isEnabled() is True
    assert win.btn_slice_offline.isEnabled() is True
    assert win.btn_cancel.isEnabled() is False
    assert "annullat" in win.statusBar().currentMessage().lower()
    win.close()

