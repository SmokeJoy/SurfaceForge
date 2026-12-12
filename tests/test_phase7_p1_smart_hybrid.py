"""Phase 7 P1 — SMART HYBRID, Explicit ROI, Post-Clamp Solid Optics, Layer Cross-Section Costs,
Explicit G-Code Dialect Parser & Studio GUI E2E Tests.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import manifold3d as m3d
import numpy as np
from PIL import Image
import pytest

from desktop.project_io import FilamentSlotConfig, StudioProject
from desktop.workers import EngineRunWorker, OfflineSlicerWorker, ParetoBenchmarkWorker
from engine.export.threemf import MaterialSpec, export_multimaterial_3mf
from engine.geometry.nondestructive_engine import (
    PaintableSurfaceMask,
    ProtectedGeometryMask,
    apply_nondestructive_surface_painting,
    manifold_to_trimesh,
)
from engine.optics.beer_lambert import Filament
from engine.optics.multifilament import default_vice_city_8_palette
from engine.optics.roi import ExplicitRoiRegion, rasterize_roi_regions, validate_roi_regions
from engine.optics.smart_hybrid import (
    SMART_HYBRID_CANDIDATES,
    analyze_layer_cross_sections,
    extract_pareto_nondominated,
    run_smart_hybrid_pareto_benchmark,
)
from engine.slicer.gcode_dialect import parse_gcode_model_extrusions


def _rgb_image(w: int = 48, h: int = 48) -> Image.Image:
    yy, xx = np.mgrid[0:h, 0:w]
    arr = np.stack([
        np.clip(220 - 3 * xx, 20, 240),
        np.clip(50 + 4 * yy, 20, 240),
        np.clip(170 - xx + 2 * yy, 20, 240),
    ], axis=-1).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def test_p1_1_explicit_roi_rect_polygon_validation_transforms_and_no_hidden_roi(tmp_path: Path) -> None:
    # 1. Empty ROI MUST return all-False mask & UNIFORM_FULL_SURFACE (ZERO hidden central ROI!)
    m_empty, meta_empty = rasterize_roi_regions([], 40, 40)
    assert not np.any(m_empty)
    assert meta_empty["roi_defined"] is False
    assert meta_empty["roi_scope"] == "UNIFORM_FULL_SURFACE"
    assert meta_empty["roi_area_fraction"] == 0.0

    # 2. Invalid ROIs MUST fail closed
    for bad in (
        [{"name": "BadShape", "shape": "circle", "points": [[0.2, 0.2], [0.5, 0.5]]}],
        [{"name": "DegenRect", "shape": "rect", "points": [[0.6, 0.2], [0.4, 0.8]]}],
        [{"name": "PolyTooSmall", "shape": "polygon", "points": [[0.1, 0.1], [0.5, 0.5]]}],
        [{"name": "OutOfRange", "shape": "rect", "points": [[-0.1, 0.2], [0.5, 0.8]]}],
        [{"name": "ZeroAreaPoly", "shape": "polygon", "points": [[0.1, 0.1], [0.5, 0.1], [0.9, 0.1]]}],
    ):
        with pytest.raises((ValueError, TypeError)):
            validate_roi_regions(bad)

    # 3. Valid rect + polygon with image transforms shift/scale/rotate coherently
    rect_reg = ExplicitRoiRegion(name="Center", shape="rect", points=[[0.3, 0.3], [0.7, 0.7]])
    tri_reg = ExplicitRoiRegion(name="Tri", shape="polygon", points=[[0.1, 0.1], [0.4, 0.1], [0.25, 0.4]])

    m_base, meta_b = rasterize_roi_regions([rect_reg], 60, 60, coord_space="image")
    assert meta_b["roi_defined"] is True
    m_shifted, _ = rasterize_roi_regions([rect_reg], 60, 60, image_offset_xy=(0.35, 0.0), coord_space="image")
    ys_b, xs_b = np.where(m_base)
    ys_s, xs_s = np.where(m_shifted)
    assert float(np.mean(xs_s)) > float(np.mean(xs_b)) + 5.0

    m_scaled, _ = rasterize_roi_regions([rect_reg], 60, 60, image_scale=0.5, coord_space="image")
    assert int(m_scaled.sum()) < int(m_base.sum())

    m_tri, _ = rasterize_roi_regions([tri_reg], 60, 60, image_rotation_deg=45.0, coord_space="image")
    assert int(m_tri.sum()) > 10

    # 4. StudioProject .sfproj.json roundtrip + EngineRunWorker wiring preserves ROI metadata
    box_stl = tmp_path / "plate.stl"
    manifold_to_trimesh(m3d.Manifold.cube([60.0, 60.0, 4.0], center=True).translate([0.0, 0.0, 2.0])).export(box_stl)
    img_p = tmp_path / "art.png"
    _rgb_image().save(img_p)

    proj = StudioProject.default_vice_city_8slot()
    proj.model_path = str(box_stl)
    proj.image_path = str(img_p)
    proj.output_dir = str(tmp_path / "out_roi")
    proj.optical_mode = "smart_hybrid"
    proj.roi_regions = [rect_reg.to_dict(), tri_reg.to_dict()]
    proj_file = tmp_path / "test_roi.sfproj.json"
    proj.save(proj_file)
    reloaded = StudioProject.load(proj_file)
    assert len(reloaded.roi_regions) == 2

    res_l: list[dict] = []
    err_l: list[str] = []
    w = EngineRunWorker(reloaded)
    w.finished_ok.connect(res_l.append)
    w.failed.connect(err_l.append)
    w.run()
    assert not err_l
    assert res_l[0]["roi_summary"]["roi_defined"] is True
    assert res_l[0]["roi_summary"]["active_region_count"] == 2


def test_p1_2_post_clamp_optics_reconstructed_from_final_solids_not_lut() -> None:
    # Stepped plate: left x<0 has thick wall (3.6mm >= 1.60+layer), right x>0 has thin wall (1.0mm < 1.60mm -> zero carve!),
    # plus a central buried protected_box where carving MUST leave StructuralCore_F0 exposed.
    thick = m3d.Manifold.cube([30.0, 40.0, 3.6], center=True).translate([-15.0, 0.0, 1.8])
    thin = m3d.Manifold.cube([30.0, 40.0, 1.0], center=True).translate([15.0, 0.0, 3.1])
    stepped = thick + thin
    # Bright cyan target image everywhere, while core filament 0 is very dark black!
    bright_cyan = Image.new("RGB", (64, 48), (38, 198, 226))
    fils = default_vice_city_8_palette()
    prot_box = [((-20.0, -10.0, 0.0), (-5.0, 10.0, 4.0))]

    res = apply_nondestructive_surface_painting(
        manifold_to_trimesh(stepped),
        bright_cyan,
        fils,
        paint_mask=PaintableSurfaceMask(mode="+Z"),
        protected_mask=ProtectedGeometryMask(protected_boxes_min_max=prot_box, min_structural_wall_mm=1.60),
        optical_model="kubelka_munk",
        matching_mode="smart_hybrid",
        layer_height_mm=0.12,
        nx=36,
        ny=28,
        roi_regions=[{"name": "ThickLeft", "shape": "rect", "points": [[0.0, 0.0], [0.45, 1.0]], "enabled": True}],
        roi_coord_space="uv_grid",
        orig_manifold=stepped,
    )
    assert res.gate_passed is True
    pc = res.post_clamp_optics
    assert pc["reconstructed_from"] == "final_cad_solids_raycast"
    assert pc["calibration_source"] == "simulated_literature_prior_not_measured"
    bd = pc["coverage_breakdown"]
    assert bd["painted_total_cells"] > 0
    assert bd["protected_core_exposed_cells"] > 0
    assert bd["unpainted_thin_or_steep_cells"] > 0
    # sum of painted + protected + unpainted must match valid_object_cells
    assert (
        bd["painted_total_cells"]
        + bd["protected_core_exposed_cells"]
        + bd["unpainted_thin_or_steep_cells"]
    ) == bd["valid_object_cells"]
    assert pc["roi_post_clamp"] is not None
    assert pc["background_post_clamp"] is not None
    # Verify final simulated_srgb on the exposed thin right side (u > 0.65) reflects DARK StructuralCore_F0, NOT bright cyan!
    right_mean_luma = float(np.mean(res.simulated_srgb[6:-6, 26:-3]))
    assert right_mean_luma < 0.25, f"Unpainted thin-wall region must reflect dark core, got luma={right_mean_luma:.3f}"


def test_p1_3_layer_cross_section_cost_uses_exact_slices_not_z_bbox() -> None:
    # Slot 0 spans Z=[0, 4]; Slot 1 has TWO DISJOINT blocks in Z: [0, 1] and [3, 4], EMPTY in Z=[1, 3]!
    # Naive min/max Z bbox would say Slot 1 is active on all layers in Z=[0, 4], whereas exact Manifold.slice
    # sees Slot 1 active ONLY in Z=[0, 1] and Z=[3, 4] (not Z=[1, 3]).
    core = m3d.Manifold.cube([20.0, 20.0, 4.0], center=False)
    s1_low = m3d.Manifold.cube([10.0, 10.0, 1.0], center=False).translate([25.0, 0.0, 0.0])
    s1_high = m3d.Manifold.cube([10.0, 10.0, 1.0], center=False).translate([25.0, 0.0, 3.0])
    est = analyze_layer_cross_sections({0: core, 1: s1_low + s1_high}, layer_height_mm=0.5)
    assert est["method"] == "exact_manifold_plane_slice"
    # 8 layers total (0.25, 0.75, 1.25, 1.75, 2.25, 2.75, 3.25, 3.75):
    # multimaterial ONLY on layers 0,1 (Z<1) and 6,7 (Z>3) -> exactly 4 multimaterial layers!
    assert est["total_layers"] == 8
    assert est["multimaterial_layers"] == 4
    assert est["per_layer_active_slot_counts"] == {"1": 4, "2": 4}
    # Verify non-dominance check handles non-monotonic/dominated candidates cleanly
    pareto = extract_pareto_nondominated([
        {"name": "A", "gate_passed": True, "roi_or_global_delta_e": 5.0, "global_delta_e": 5.0, "estimated_total_swaps": 100},
        {"name": "B_dom", "gate_passed": True, "roi_or_global_delta_e": 6.0, "global_delta_e": 6.0, "estimated_total_swaps": 110},
        {"name": "C_good", "gate_passed": True, "roi_or_global_delta_e": 5.2, "global_delta_e": 7.0, "estimated_total_swaps": 40},
        {"name": "D_fail", "gate_passed": False, "roi_or_global_delta_e": 1.0, "global_delta_e": 1.0, "estimated_total_swaps": 1},
    ])
    by_name = {r["name"]: r for r in pareto}
    assert by_name["A"]["is_pareto_nondominated"] is True
    assert by_name["C_good"]["is_pareto_nondominated"] is True
    assert by_name["B_dom"]["is_pareto_nondominated"] is False
    assert "A" in by_name["B_dom"]["dominated_by"]
    assert by_name["D_fail"]["is_pareto_nondominated"] is False


def test_p1_4_smart_hybrid_pareto_benchmark_preserves_p0_gates_and_reduces_swaps() -> None:
    import trimesh
    mesh = trimesh.load("examples/shell_with_clips_fixture.stl", force="mesh")
    img = Image.open("examples/demo_sunset_geometric_artwork.png").convert("RGB")
    fils = default_vice_city_8_palette()
    roi = [ExplicitRoiRegion(name="SubjectCenter", shape="rect", points=[[0.28, 0.28], [0.72, 0.72]])]

    report = run_smart_hybrid_pareto_benchmark(
        mesh,
        img,
        fils,
        paint_mask=PaintableSurfaceMask(mode="+Z"),
        protected_mask=ProtectedGeometryMask(min_structural_wall_mm=1.60),
        roi_regions=roi,
        roi_coord_space="image",
        layer_height_mm=0.12,
        nx=48,
        ny=40,
    )
    cands = {c["name"]: c for c in report["candidates"]}
    assert all(c["gate_passed"] is True for c in report["candidates"])
    p0 = cands["P0_BASELINE"]
    smart_nondom = [
        c for c in report["candidates"]
        if c["name"] != "P0_BASELINE" and c["is_pareto_nondominated"] and c["delta_swaps_vs_p0"] < 0
    ]
    assert len(smart_nondom) >= 1, f"Expected >=1 non-dominated SMART candidate with swap reduction, got {report}"
    # Best swap-saving SMART candidate shouldn't destroy ROI accuracy wildly
    assert any(c["delta_roi_de_vs_p0"] <= 1.5 for c in smart_nondom), f"ROI degraded unexpectedly vs P0: {p0} vs {smart_nondom}"


def test_p1_5_gcode_dialect_m82_m83_g92_and_unsupported_rejection(tmp_path: Path, monkeypatch) -> None:
    # 1. M83 relative + G92 + Support/Prime tower/Flush ignored
    g_m83 = tmp_path / "m83.gcode"
    g_m83.write_text(
        "M83\nG92 E0\nT0\n;TYPE:Outer wall\nG1 X10 Y10 E0.45\nG1 X12 Y10 E-0.8\n"
        "T6\n;TYPE:Support\nG1 X5 Y5 E1.0\nT3\n;TYPE:Top surface\nG1 X15 Y15 E0.35\n",
        encoding="utf-8",
    )
    p83 = parse_gcode_model_extrusions(g_m83)
    assert p83["dialect_supported"] is True
    assert p83["metrics_valid"] is True
    assert p83["extrusion_mode"] == "M83_RELATIVE"
    assert sorted(p83["per_extruder_model_net"].keys()) == ["T0", "T3"]

    # 2. M82 absolute + G92 E0 resets + retractions
    g_m82 = tmp_path / "m82.gcode"
    g_m82.write_text(
        "M82\nG92 E0\nT0\n;TYPE:Outer wall\nG1 X10 Y10 E1.20\nG1 X10 Y11 E1.00\n"
        "G92 E0\nT4\n;TYPE:Internal infill\nG1 X12 Y12 E0.80\n",
        encoding="utf-8",
    )
    p82 = parse_gcode_model_extrusions(g_m82)
    assert p82["dialect_supported"] is True
    assert p82["metrics_valid"] is True
    assert p82["extrusion_mode"] == "M82_ABSOLUTE"
    assert p82["per_extruder_model_net"]["T0"]["net_model_extrusion_mm"] == pytest.approx(1.20, abs=1e-2)
    assert p82["per_extruder_model_net"]["T4"]["net_model_extrusion_mm"] == pytest.approx(0.80, abs=1e-2)

    # 3. Unsupported G-code without ';TYPE:' markers -> metrics_valid=False & blocked in OfflineSlicerWorker
    g_notype = tmp_path / "no_type.gcode"
    g_notype.write_text("M83\nT0\nG1 X10 Y10 E0.5\n", encoding="utf-8")
    pnt = parse_gcode_model_extrusions(g_notype)
    assert pnt["dialect_supported"] is False
    assert pnt["metrics_valid"] is False
    assert pnt["dialect_status"] == "UNSUPPORTED_DIALECT"

    # 4. Unrecognized tool T8 -> UNSUPPORTED_TOOL & blocked in OfflineSlicerWorker
    from engine.slicer import anycubic_profiles as ap
    from prototypes import phase2_color_benchmark as p2
    b = manifold_to_trimesh(m3d.Manifold.cube([20.0, 20.0, 2.0], center=True).translate([0.0, 0.0, 1.0]))
    m1 = tmp_path / "m1.3mf"
    export_multimaterial_3mf([("Core", b, MaterialSpec("Core", (20, 20, 24), 1))], m1, bed_center_xy=(80.0, 80.0))

    class _FakeBadToolSlicer:
        @staticmethod
        def run_cli(args, cwd=None, timeout=300):
            wd = Path(cwd)
            (wd / "out").mkdir(exist_ok=True)
            (wd / "out" / "plate_1.gcode").write_text(
                "; estimated printing time (normal mode) = 12m 00s\n; total filament used [g] = 3.0\n"
                "M83\nT8\n;TYPE:Outer wall\nG1 X10 Y10 E0.5\n",
                encoding="utf-8",
            )
            return 0, "ok"

    fake_exe = tmp_path / "AnycubicSlicerNext.exe"
    fake_exe.write_text("stub", encoding="utf-8")
    monkeypatch.setattr(ap, "ac_slicer", _FakeBadToolSlicer)
    monkeypatch.setattr(ap, "ANYCUBIC_EXE", fake_exe)
    monkeypatch.setattr(p2, "ac_slicer", None)

    proj = StudioProject.default_vice_city_8slot()
    proj.filaments = [FilamentSlotConfig(slot=1, name="S1", rgb=[20, 20, 24], td_mm=0.5)]
    sw = OfflineSlicerWorker([(m1, {"wipe_tower_xy": [207.5, 207.5]})], proj)
    res_l: list[dict] = []
    err_l: list[str] = []
    sw.finished_ok.connect(res_l.append)
    sw.failed.connect(err_l.append)
    sw.run()
    assert not res_l and len(err_l) == 1
    assert "UNSUPPORTED_TOOL" in err_l[0] or "T8" in err_l[0]


def test_p1_6_studio_gui_roi_editor_and_pareto_report_e2e_headless(tmp_path: Path) -> None:
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    os.environ["SURFACEFORGE_NO_DIALOGS"] = "1"
    from PySide6.QtWidgets import QApplication
    from desktop.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    proj = StudioProject.default_vice_city_8slot()
    proj.output_dir = str(tmp_path / "gui_p1")
    win = MainWindow(initial_project=proj)

    # Add ROI via UI controls
    win.sp_roi_u0.setValue(0.25)
    win.sp_roi_v0.setValue(0.25)
    win.sp_roi_u1.setValue(0.75)
    win.sp_roi_v1.setValue(0.75)
    win._on_add_roi_rect()
    assert len(win.project.roi_regions) == 1
    assert win.roi_table.rowCount() == 1
    assert "1 ROI" in win.lbl_roi_status.text()

    # Save & reload project preserves ROI + smart_hybrid settings
    sp = tmp_path / "gui_saved.sfproj.json"
    win._sync_project_from_ui()
    win.project.save(sp)
    reloaded = StudioProject.load(sp)
    assert len(reloaded.roi_regions) == 1

    # Run EngineRunWorker synchronously through MainWindow finish handler
    idx_sh = win.cb_mode.findText("smart_hybrid")
    assert idx_sh >= 0
    win.cb_mode.setCurrentIndex(idx_sh)
    win._sync_project_from_ui()
    res_l: list[dict] = []
    err_l: list[str] = []
    ew = EngineRunWorker(win.project)
    ew.finished_ok.connect(res_l.append)
    ew.failed.connect(err_l.append)
    ew.run()
    assert not err_l
    win._on_engine_finished(res_l[0])
    rep_txt = win.txt_report.toPlainText()
    assert "Ottica Post-Clamp" in rep_txt
    assert "Costi Sezioni Layer Z" in rep_txt
    assert len(win._last_exported_3mfs) >= 1

    # Run ParetoBenchmarkWorker into _on_pareto_finished
    p_res: list[dict] = []
    p_err: list[str] = []
    pw = ParetoBenchmarkWorker(win.project, nx=36, ny=28)
    pw.finished_ok.connect(p_res.append)
    pw.failed.connect(p_err.append)
    pw.run()
    assert not p_err
    win._on_pareto_finished(p_res[0])
    assert "CONFRONTO PARETO SMART HYBRID vs BASELINE P0" in win.txt_report.toPlainText()
    assert len(win.project.last_pareto_report.get("candidates", [])) == 4
    win.close()


# ---------------------------------------------------------------------------
# P7-P1-R1 Final MVP Verification Regression Tests
# ---------------------------------------------------------------------------

def test_p1_r1_1_nonsquare_rotated_scaled_offset_roi_pixel_overlap(tmp_path: Path) -> None:
    from engine.optics.roi import transform_artwork_and_roi_to_grid

    # Non-square 160x90 dark image with a bright yellow off-center rectangle at normalized image UV:
    # u in [0.58, 0.84], v in [0.20, 0.50] (where v=0 is bottom in normalized space -> y in top-down [45, 72])
    w, h = 160, 90
    arr = np.full((h, w, 3), 24, dtype=np.uint8)
    x0, x1 = int(0.58 * w), int(0.84 * w)
    y0, y1 = int((1.0 - 0.50) * h), int((1.0 - 0.20) * h)
    arr[y0:y1, x0:x1] = [250, 230, 30]
    img_p = tmp_path / "nonsquare_marker.png"
    Image.fromarray(arr, mode="RGB").save(img_p)

    roi_reg = ExplicitRoiRegion(name="OffCenterMarker", shape="rect", points=[[0.58, 0.20], [0.84, 0.50]])
    art_nodal, roi_mask, meta = transform_artwork_and_roi_to_grid(
        img_p,
        120,
        96,
        offset_xy=(-0.18, 0.14),
        scale=0.75,
        rotation_deg=33.0,
        roi_regions=[roi_reg],
        default_coord_space="image",
    )
    assert meta["roi_defined"] is True
    # Detect actual transformed bright yellow marker pixels in art_nodal
    marker_px = (art_nodal[..., 0] > 0.70) & (art_nodal[..., 1] > 0.65) & (art_nodal[..., 2] < 0.30)
    assert int(marker_px.sum()) >= 20
    inter = int(np.sum(marker_px & roi_mask))
    union = int(np.sum(marker_px | roi_mask))
    iou = inter / max(union, 1)
    recall = inter / int(marker_px.sum())
    assert iou >= 0.82, f"Expected exact pixel overlap IoU >= 0.82 after non-square rotation/scale/offset, got {iou:.3f}"
    assert recall >= 0.90, f"Expected marker recall >= 0.90 inside ROI mask, got {recall:.3f}"


def test_p1_r1_2_partial_final_layer_and_flush_mm3_units() -> None:
    # Core height 1.00 mm, second slot block spans ONLY trailing partial layer z in [1.02, 1.15] at lh=0.50 mm
    core = m3d.Manifold.cube([20.0, 20.0, 1.00], center=False)
    top_cap = m3d.Manifold.cube([20.0, 20.0, 0.13], center=False).translate([0.0, 0.0, 1.02])
    est = analyze_layer_cross_sections(
        {0: core, 1: top_cap},
        layer_height_mm=0.50,
        flush_volume_mm3_per_swap=280.0,
        pla_density_g_per_cm3=1.24,
    )
    # Must NOT drop trailing partial layer [1.00, 1.15]! Total layers = 3 (0.25, 0.75, 1.075)
    assert est["total_layers"] == 3
    assert 1 in est["active_slots_overall"]
    assert est["estimated_inter_layer_swaps"] == 1
    assert est["flush_volume_mm3_per_swap"] == pytest.approx(280.0)
    assert est["estimated_flush_waste_mm3"] == pytest.approx(280.0)
    # 280 mm^3 * 1.24 / 1000 = 0.3472 g -> 0.35 g
    assert est["estimated_flush_waste_g"] == pytest.approx(round(280.0 * 1.24 / 1000.0, 2))
    assert est["flush_filament_length_mm_per_swap"] > 100.0


def test_p1_r1_4_post_clamp_hollow_cavity_air_gap_and_no_hit_separation() -> None:
    from engine.optics.post_clamp_optics import reconstruct_post_clamp_optics

    # Build hollow sandwich mesh along +Z:
    # Left/center x in [-20, 10]: white outer plate z in [3.0, 3.6], HOLLOW AIR GAP z in [2.0, 3.0], black core base z in [0.0, 2.0].
    # Right x in [10, 20]: empty air (no geometry at all!), while valid_nodes marks whole grid True to verify no-hit classification!
    white_plate = manifold_to_trimesh(m3d.Manifold.cube([30.0, 30.0, 0.6], center=True).translate([-5.0, 0.0, 3.3]))
    black_core = manifold_to_trimesh(m3d.Manifold.cube([30.0, 30.0, 2.0], center=True).translate([-5.0, 0.0, 1.0]))

    fils = [
        Filament("CoreBlack", (15, 15, 18), td_mm=0.35),
        Filament("WhiteSkin", (245, 245, 242), td_mm=2.40),
    ]
    nx, ny = 24, 16
    xs = np.linspace(-18.0, 18.0, nx)
    ys = np.linspace(-12.0, 12.0, ny)
    ug, vg = np.meshgrid(xs, ys)
    target = np.ones((ny, nx, 3), dtype=np.float64) * 0.92
    d_outer = np.full((ny, nx), 3.6)
    ncos = np.ones((ny, nx), dtype=np.float64)
    valid_nodes = np.ones((ny, nx), dtype=bool)
    paint_cells = np.zeros((ny - 1, nx - 1), dtype=bool)
    prot_nodes = np.zeros((ny, nx), dtype=bool)
    direct_fb = np.zeros((ny - 1, nx - 1), dtype=bool)
    unpaint = np.zeros((ny - 1, nx - 1), dtype=bool)

    sim_nodal, rep = reconstruct_post_clamp_optics(
        black_core,
        {1: white_plate},
        fils,
        target,
        ug,
        vg,
        d_outer,
        ncos,
        valid_nodes,
        paint_cells,
        prot_nodes,
        direct_fb,
        unpaint,
        "+Z",
        optical_model="kubelka_munk",
        air_gap_tol_mm=0.05,
    )
    bd = rep["coverage_breakdown"]
    assert bd["air_gap_stopped_cells"] > 0, "Air gap between outer white shell and rear black plate MUST stop optical stack!"
    assert bd["ray_no_hit_unavailable_cells"] > 0, "No-hit rays on right open region MUST be separated as unavailable!"
    # Left outer white shell must NOT be darkened by the black core separated by the 2.0 mm air cavity
    left_luma = float(np.mean(sim_nodal[3:-3, 2:10]))
    assert left_luma > 0.85, f"Hollow white skin over air cavity should remain bright white (>0.85), got {left_luma:.3f}"
