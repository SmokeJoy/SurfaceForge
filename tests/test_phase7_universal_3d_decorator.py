"""Universal 3D Decorator tests: direct surface picking, arbitrary/multi-region decoration,
machine-independent sizes (388 mm / 1000 mm), integral 3MF export & configurable printer split.
"""

from __future__ import annotations

import os
from pathlib import Path
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import manifold3d as m3d
import numpy as np
from PIL import Image, ImageDraw
import pytest
import trimesh

from engine.geometry.nondestructive_engine import (
    DecorRegionSpec,
    GeometryGateError,
    PaintableSurfaceMask,
    ProtectedGeometryMask,
    apply_nondestructive_multi_region_painting,
    apply_nondestructive_region_painting,
    export_nondestructive_integral_3mf,
    manifold_to_trimesh,
    split_nondestructive_assembly_to_bed,
)
from engine.geometry.surface_selection import (
    brush_select_faces,
    compute_mesh_identity,
    compute_region_parameterization,
    grow_contiguous_patch,
    lasso_select_faces,
    pick_visible_face,
    sample_artwork_for_uv,
    select_connected_body,
    validate_selection_for_mesh,
)
from engine.geometry.universal_fixtures import (
    make_large_shell_388mm_fixture,
    make_oblique_curved_multiface_fixture,
    make_oversize_1000mm_panel_fixture,
)
from engine.optics.multifilament import default_vice_city_8_palette
from engine.printability.printer_profile import get_printer_profile


def _make_pattern_image(color_a: tuple[int, int, int], color_b: tuple[int, int, int], *, ring: bool = False) -> Image.Image:
    img = Image.new("RGB", (96, 96), color_a)
    drw = ImageDraw.Draw(img)
    if ring:
        drw.ellipse([14, 14, 82, 82], fill=color_b)
        drw.ellipse([30, 30, 66, 66], fill=color_a)
    else:
        drw.rectangle([0, 48, 96, 96], fill=color_b)
        drw.ellipse([26, 20, 70, 64], fill=(250, 210, 40))
    return img


def test_u1_front_back_occlusion_picking_and_selection_tools() -> None:
    fx = make_oblique_curved_multiface_fixture()
    mesh: trimesh.Trimesh = fx["mesh"]  # type: ignore[assignment]
    front_dir: np.ndarray = fx["front_dir"]  # type: ignore[assignment]
    rear_dir: np.ndarray = fx["rear_dir"]  # type: ignore[assignment]

    center = 0.5 * (mesh.bounds[0] + mesh.bounds[1])
    cam_front = center + front_dir * 320.0
    fid_front, hit_pt = pick_visible_face(mesh, cam_front, -front_dir)
    assert fid_front is not None and hit_pt is not None
    assert float(np.dot(mesh.face_normals[fid_front], front_dir)) > 0.5

    # Ray from same front camera aimed toward rear clip point MUST hit front first, never rear face!
    rear_face_id = int(np.argmax(mesh.face_normals @ rear_dir))
    rear_c = mesh.triangles_center[rear_face_id]
    dir_to_rear = rear_c - cam_front
    picked_thru, _ = pick_visible_face(mesh, cam_front, dir_to_rear)
    assert picked_thru is not None
    assert picked_thru != rear_face_id
    assert float(np.dot(mesh.face_normals[picked_thru], front_dir)) > 0.2

    # Grow curved contiguous patch from front seed without wrapping onto rear faces
    patch = grow_contiguous_patch(mesh, fid_front, angle_threshold_deg=35.0, max_seed_normal_angle_deg=80.0)
    assert len(patch) >= 20
    assert rear_face_id not in patch
    assert all(float(np.dot(mesh.face_normals[f], front_dir)) > 0.1 for f in patch)

    # Whole connected body includes front and rear
    body = select_connected_body(mesh, fid_front)
    assert len(body) == len(mesh.faces)

    # Brush add / remove
    brushed = brush_select_faces(mesh, cam_front, -front_dir, radius_mm=28.0, existing_face_ids=[], mode="add")
    assert fid_front in brushed and rear_face_id not in brushed
    reduced = brush_select_faces(mesh, cam_front, -front_dir, radius_mm=15.0, existing_face_ids=brushed, mode="remove")
    assert len(reduced) < len(brushed)

    # Lasso selection with camera occlusion
    def _proj_ortho(pts: np.ndarray):
        u_ax = np.array([1.0, 0.0, 0.0])
        if abs(float(np.dot(u_ax, front_dir))) > 0.9:
            u_ax = np.array([0.0, 1.0, 0.0])
        u_ax = u_ax - np.dot(u_ax, front_dir) * front_dir
        u_ax /= np.linalg.norm(u_ax)
        v_ax = np.cross(front_dir, u_ax)
        rel = pts - center[None, :]
        xy = np.column_stack([rel @ u_ax, rel @ v_ax])
        return xy, np.ones(len(pts), dtype=bool)

    poly_2d = np.array([[-30.0, -20.0], [30.0, -20.0], [30.0, 20.0], [-30.0, 20.0]])
    lasso_ids = lasso_select_faces(mesh, poly_2d, _proj_ortho, cam_front, [], mode="add")
    assert len(lasso_ids) > 10
    assert rear_face_id not in lasso_ids

    # Mesh identity invalidates if mesh geometry changes
    ident = compute_mesh_identity(mesh)
    ok_same, _, _ = validate_selection_for_mesh(mesh, patch, expected_sha256=str(ident["mesh_sha256"]))
    assert ok_same is True
    scaled_mesh = mesh.copy()
    scaled_mesh.apply_scale(1.05)
    ok_diff, reason_diff, _ = validate_selection_for_mesh(scaled_mesh, patch, expected_sha256=str(ident["mesh_sha256"]))
    assert ok_diff is False and "modificata" in reason_diff.lower()


def test_u2_mvp_oblique_curved_selection_live_texture_and_integral_export_e2e(tmp_path: Path) -> None:
    fx = make_oblique_curved_multiface_fixture()
    mesh: trimesh.Trimesh = fx["mesh"]  # type: ignore[assignment]
    orig_mf: m3d.Manifold = fx["manifold"]  # type: ignore[assignment]
    clips: list[m3d.Manifold] = fx["clip_manifolds"]  # type: ignore[assignment]
    front_seed: int = int(fx["front_seed_face"])  # type: ignore[arg-type]

    patch = grow_contiguous_patch(mesh, front_seed, angle_threshold_deg=35.0, max_seed_normal_angle_deg=80.0)
    param = compute_region_parameterization(mesh, patch, projection_mode="auto")
    assert param.span_u_mm > 90.0 and param.span_v_mm > 60.0

    # Shared artwork sampler matches between live 3D UV preview and CAD engine
    img = _make_pattern_image((25, 190, 225), (230, 55, 145))
    uv_sample = np.array([[0.25, 0.25], [0.5, 0.5], [0.75, 0.75]], dtype=np.float64)
    prev_rgb, prev_mask = sample_artwork_for_uv(
        img, uv_sample, region_aspect=param.span_u_mm / param.span_v_mm, offset_xy=(0.05, -0.05), scale=1.1, rotation_deg=12.0
    )
    assert prev_rgb.shape == (3, 3) and bool(np.all(prev_mask))

    fils = default_vice_city_8_palette()
    nd = apply_nondestructive_region_painting(
        mesh,
        img,
        fils,
        paint_mask=PaintableSurfaceMask(
            mode="selected_faces",
            selected_face_ids=patch,
            projection_mode=param.projection_mode,
            resolution_mm_per_px=2.0,
        ),
        protected_mask=ProtectedGeometryMask(min_structural_wall_mm=1.6),
        matching_mode="smart_hybrid",
        layer_height_mm=0.12,
        image_offset_xy=(0.05, -0.05),
        image_scale=1.1,
        image_rotation_deg=12.0,
        orig_manifold=orig_mf,
    )
    assert nd.gate_passed is True
    assert nd.unselected_faces_intact is True
    assert nd.post_clamp_optics["optical_fidelity_source"] == "POST_CLAMP_SOLID_EVALUATION"
    # Rear mounting clips MUST remain 100% intact
    for cmf in clips:
        ov_orig = float((orig_mf ^ cmf).volume())
        ov_core = float((nd.core_manifold ^ cmf).volume())
        assert ov_core / ov_orig >= 0.999

    # Integral export preserves exact original oblique CAD dimensions & coordinates
    exp = export_nondestructive_integral_3mf(nd, fils, tmp_path / "integral_mvp")
    assert exp["export_kind"] == "integral_unsplit_design"
    assert exp["machine_fit_certified"] is False
    assert exp["reloaded_bbox_error_mm"] <= 1e-3
    assert Path(exp["exported_paths"][0]).is_file()


def test_u3_multi_region_two_independent_images_and_overlap_policies(tmp_path: Path) -> None:
    fx = make_oblique_curved_multiface_fixture()
    mesh: trimesh.Trimesh = fx["mesh"]  # type: ignore[assignment]
    orig_mf: m3d.Manifold = fx["manifold"]  # type: ignore[assignment]
    front_seed: int = int(fx["front_seed_face"])  # type: ignore[arg-type]
    side_seed: int = int(fx["side_seed_face"])  # type: ignore[arg-type]

    reg_front = grow_contiguous_patch(mesh, front_seed, angle_threshold_deg=35.0, max_seed_normal_angle_deg=70.0)
    reg_side_raw = grow_contiguous_patch(mesh, side_seed, angle_threshold_deg=25.0, max_seed_normal_angle_deg=55.0)
    reg_side = [f for f in reg_side_raw if f not in set(reg_front)]
    assert len(reg_front) >= 20 and len(reg_side) >= 4

    img1 = _make_pattern_image((25, 190, 225), (230, 55, 145))
    img2 = _make_pattern_image((240, 210, 45), (30, 30, 35), ring=True)
    fils = default_vice_city_8_palette()

    # Reject overlapping regions explicitly
    r1 = DecorRegionSpec(name="FrontOblique", face_ids=reg_front, image=img1, priority=2)
    r_ov = DecorRegionSpec(name="OverlapPatch", face_ids=reg_front[:8] + reg_side, image=img2, priority=1)
    with pytest.raises(GeometryGateError, match="Sovrapposizione"):
        apply_nondestructive_multi_region_painting(
            mesh, [r1, r_ov], fils, protected_mask=ProtectedGeometryMask(min_structural_wall_mm=1.6),
            resolution_mm_per_px=2.5, overlap_policy="reject", orig_manifold=orig_mf,
        )

    # Disjoint multi-region with 2 distinct artworks passes cleanly
    r2 = DecorRegionSpec(name="SideFace", face_ids=reg_side, image=img2, rotation_deg=20.0, priority=1)
    nd = apply_nondestructive_multi_region_painting(
        mesh,
        [r1, r2],
        fils,
        protected_mask=ProtectedGeometryMask(min_structural_wall_mm=1.6),
        matching_mode="smart_hybrid",
        resolution_mm_per_px=2.5,
        overlap_policy="reject",
        orig_manifold=orig_mf,
    )
    assert nd.gate_passed is True
    assert nd.unselected_faces_intact is True
    assert len(nd.region_audit) == 2
    assert {r["region_name"] for r in nd.region_audit} == {"FrontOblique", "SideFace"}

    exp = export_nondestructive_integral_3mf(nd, fils, tmp_path / "multi_reg")
    assert exp["reloaded_bbox_error_mm"] <= 1e-3


def test_u4_machine_independent_sizes_388mm_and_1000mm_tiled_integral_and_configurable_split(tmp_path: Path) -> None:
    fils = default_vice_city_8_palette()
    img = _make_pattern_image((30, 180, 220), (235, 65, 140))

    # 1. Public 388 mm curved shell + rear bosses (far outside Kobra 3 250 mm bed)
    sh = make_large_shell_388mm_fixture()
    mesh_388: trimesh.Trimesh = sh["mesh"]  # type: ignore[assignment]
    mf_388: m3d.Manifold = sh["manifold"]  # type: ignore[assignment]
    bosses: list[m3d.Manifold] = sh["boss_manifolds"]  # type: ignore[assignment]
    ext_388 = mesh_388.bounds[1] - mesh_388.bounds[0]
    assert ext_388[0] >= 387.0 and ext_388[1] >= 239.0

    seed_388 = int(np.argmax(mesh_388.face_normals @ np.array([0.0, 0.0, 1.0])))
    patch_388 = grow_contiguous_patch(mesh_388, seed_388, angle_threshold_deg=40.0, max_seed_normal_angle_deg=85.0)
    nd_388 = apply_nondestructive_region_painting(
        mesh_388,
        img,
        fils,
        paint_mask=PaintableSurfaceMask(mode="selected_faces", selected_face_ids=patch_388, resolution_mm_per_px=6.5, tile_size_cells=28),
        protected_mask=ProtectedGeometryMask(min_structural_wall_mm=1.6),
        matching_mode="smart_hybrid",
        orig_manifold=mf_388,
    )
    assert nd_388.gate_passed is True
    for bmf in bosses:
        assert float((nd_388.core_manifold ^ bmf).volume()) / float((mf_388 ^ bmf).volume()) >= 0.999

    int_388 = export_nondestructive_integral_3mf(nd_388, fils, tmp_path / "integral_388")
    assert int_388["original_extents_mm"][0] >= 387.0
    assert int_388["machine_fit_certified"] is False

    # Optional split for Large Format 400 uses fewer modules than Kobra 3, and CAD reassembly passes
    prof_large = get_printer_profile("Large Format 400")
    split_large = split_nondestructive_assembly_to_bed(
        nd_388, fils, tmp_path / "split_large400", auto_split=True, printer_profile=prof_large
    )
    assert split_large["reassembly_audit"]["reassembly_passed"] is True

    split_k3 = split_nondestructive_assembly_to_bed(
        nd_388, fils, tmp_path / "split_kobra3", auto_split=True, printer_profile="Anycubic Kobra 3"
    )
    assert split_large["module_count"] < split_k3["module_count"]
    assert split_k3["reassembly_audit"]["reassembly_passed"] is True

    # 2. 1000 mm obliquely tilted panel with tiled processing + explicit RAM/cell budget + progress callback
    pan = make_oversize_1000mm_panel_fixture()
    mesh_1000: trimesh.Trimesh = pan["mesh"]  # type: ignore[assignment]
    mf_1000: m3d.Manifold = pan["manifold"]  # type: ignore[assignment]
    fdir_1000: np.ndarray = pan["front_dir"]  # type: ignore[assignment]
    ext_1000 = mesh_1000.bounds[1] - mesh_1000.bounds[0]
    assert ext_1000[0] >= 999.0

    seed_1000 = int(np.argmax(mesh_1000.face_normals @ fdir_1000))
    patch_1000 = grow_contiguous_patch(mesh_1000, seed_1000, angle_threshold_deg=40.0, max_seed_normal_angle_deg=80.0)
    progress_msgs: list[str] = []
    nd_1000 = apply_nondestructive_region_painting(
        mesh_1000,
        img,
        fils,
        paint_mask=PaintableSurfaceMask(
            mode="selected_faces",
            selected_face_ids=patch_1000,
            resolution_mm_per_px=12.0,
            max_grid_cells=2500,
            ram_budget_mb=512,
            tile_size_cells=24,
        ),
        protected_mask=ProtectedGeometryMask(min_structural_wall_mm=1.6),
        matching_mode="smart_hybrid",
        orig_manifold=mf_1000,
        progress_cb=lambda _p, m: progress_msgs.append(m),
    )
    assert nd_1000.gate_passed is True
    assert any("tile" in m.lower() for m in progress_msgs)
    assert nd_1000.region_audit[0]["grid_info"]["clamped_by_budget"] is False or nd_1000.region_audit[0]["grid_info"]["cell_count"] <= 2500

    int_1000 = export_nondestructive_integral_3mf(nd_1000, fils, tmp_path / "integral_1000")
    assert int_1000["original_extents_mm"][0] >= 999.0
    assert int_1000["reloaded_bbox_error_mm"] <= 1e-3
    assert int_1000["machine_fit_certified"] is False


def test_u5_unsupported_cavity_undercut_fails_closed_without_destructive_fallback() -> None:
    # Ultra-thin 1.0 mm plate (< 1.6 mm min_structural_wall_mm) MUST fail closed, never fall back destructively
    thin_mf = m3d.Manifold.cube([60.0, 60.0, 1.0], center=True)
    thin_mesh = manifold_to_trimesh(thin_mf)
    top_faces = [int(i) for i in np.where(thin_mesh.face_normals[:, 2] > 0.9)[0]]
    img = _make_pattern_image((20, 180, 220), (240, 80, 80))
    fils = default_vice_city_8_palette()

    with pytest.raises(GeometryGateError):
        apply_nondestructive_region_painting(
            thin_mesh,
            img,
            fils,
            paint_mask=PaintableSurfaceMask(mode="selected_faces", selected_face_ids=top_faces),
            protected_mask=ProtectedGeometryMask(min_structural_wall_mm=1.6),
            orig_manifold=thin_mf,
        )


def test_u6_studio_gui_universal_workflow_headless_e2e(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", os.environ.get("QT_QPA_PLATFORM", "offscreen"))
    monkeypatch.setenv("SURFACEFORGE_NO_DIALOGS", "1")
    monkeypatch.setenv("SURFACEFORGE_USER_DATA_DIR", str(tmp_path / "userdata"))
    from PySide6.QtCore import QEventLoop, QTimer
    from PySide6.QtWidgets import QApplication
    from desktop.main_window import MainWindow
    from desktop.project_io import StudioProject
    from engine.geometry.surface_selection import pick_visible_face

    app = QApplication.instance() or QApplication([])

    def _wait(worker, timeout_ms: int = 120000) -> tuple[str, object]:
        loop = QEventLoop()
        res: dict[str, object] = {"state": "timeout", "payload": None}
        worker.finished_ok.connect(lambda p: (res.update(state="ok", payload=p), loop.quit()))
        worker.failed.connect(lambda e: (res.update(state="failed", payload=e), loop.quit()))
        worker.cancelled.connect(lambda: (res.update(state="cancelled"), loop.quit()))
        QTimer.singleShot(timeout_ms, loop.quit)
        loop.exec()
        for _ in range(5):
            app.processEvents()
        return str(res["state"]), res["payload"]

    fix_ob = make_oblique_curved_multiface_fixture()
    ob_stl = tmp_path / "oblique.stl"
    fix_ob["mesh"].export(str(ob_stl))  # type: ignore[union-attr]

    fix_388 = make_large_shell_388mm_fixture()
    stl_388 = tmp_path / "shell_388.stl"
    fix_388["mesh"].export(str(stl_388))  # type: ignore[union-attr]

    art1 = tmp_path / "art1.png"
    art2 = tmp_path / "art2.png"
    _make_pattern_image((20, 60, 210), (240, 200, 40)).save(art1)
    _make_pattern_image((215, 70, 30), (30, 175, 85)).save(art2)

    proj = StudioProject.default_vice_city_8slot()
    proj.model_path = str(ob_stl)
    proj.image_path = str(art1)
    proj.output_dir = str(tmp_path / "exports_1")
    proj.export_mode = "integral"
    proj.resolution_mm_per_px = 3.0

    win = MainWindow(initial_project=proj)
    win.resize(1280, 820)
    win.show()
    for _ in range(5):
        app.processEvents()

    assert win._loaded_mesh is not None
    assert len(win.project.mesh_sha256) == 64

    # 1. Pick visible patch via viewport camera projection + raycast + patch grow
    win.viewport3d.set_tool_mode("patch")
    seed_front = int(fix_ob["front_seed_face"])  # type: ignore[arg-type]
    uv_pts, _ = win.viewport3d.project_world_points(win._loaded_mesh.triangles_center[seed_front : seed_front + 1])
    ray_o, ray_d = win.viewport3d.pixel_to_world_ray(float(uv_pts[0, 0]), float(uv_pts[0, 1]))
    hit_f, _ = pick_visible_face(win._loaded_mesh, ray_o, ray_d)
    assert hit_f is not None and hit_f >= 0
    patch_front = grow_contiguous_patch(win._loaded_mesh, hit_f, angle_threshold_deg=40.0)
    win.viewport3d.region_faces_picked.emit(patch_front, "set")
    app.processEvents()

    assert len(win.project.decor_regions) == 1
    assert len(win.viewport3d._live_region_overlays) == 1

    # Adjust live artwork transform and add 2nd disjoint region with art2
    win.sp_off_x.setValue(0.05)
    win.sp_scale.setValue(1.1)
    win.sp_rot.setValue(10.0)
    win._on_add_decor_region()
    seed_side = int(fix_ob["side_seed_face"])  # type: ignore[arg-type]
    patch_side = [
        int(f) for f in grow_contiguous_patch(win._loaded_mesh, seed_side, angle_threshold_deg=28.0)
        if f not in set(patch_front)
    ] or [seed_side]
    win.viewport3d.region_faces_picked.emit(patch_side, "set")
    win._handle_dropped_file(str(art2))
    assert len(win.project.decor_regions) == 2
    assert len(win.viewport3d._live_region_overlays) == 2

    # Save & reload StudioProject verifying universal schema persistence
    saved_p = tmp_path / "univ.sfproj.json"
    win._sync_project_from_ui()
    win.project.save(saved_p)
    reloaded = StudioProject.load(saved_p)
    assert reloaded.mesh_sha256 == win.project.mesh_sha256
    assert len(reloaded.decor_regions) == 2
    assert Path(reloaded.decor_regions[1].image_path).name == "art2.png"

    # Run Engine -> integral unsplit multi-region 3MF
    win._on_run_engine()
    assert win._engine_worker is not None
    st_1, pl_1 = _wait(win._engine_worker)
    assert st_1 == "ok", f"Engine multi-region failed: {pl_1}"
    assert isinstance(pl_1, dict)
    assert pl_1["export_kind"] == "integral_unsplit_design"
    assert pl_1["machine_fit_certified"] is False
    assert pl_1["unselected_faces_intact"] is True
    assert Path(pl_1["exported_3mf"][0]).is_file()

    # 2. Swap to 388mm mesh -> stale selections MUST be invalidated automatically
    win._handle_dropped_file(str(stl_388))
    assert len(win.project.decor_regions) == 0

    seed_388 = int(np.argmax(win._loaded_mesh.face_normals[:, 2]))
    patch_388 = grow_contiguous_patch(win._loaded_mesh, seed_388, angle_threshold_deg=55.0)
    win.viewport3d.region_faces_picked.emit(patch_388, "set")
    win._handle_dropped_file(str(art1))
    win.sp_res_mm_px.setValue(4.0)
    win.ed_outdir.setText(str(tmp_path / "exports_388"))
    win._on_run_engine()
    st_2, pl_2 = _wait(win._engine_worker)
    assert st_2 == "ok", f"Engine 388mm integral failed: {pl_2}"
    assert pl_2["split_summary"]["original_extents_mm"][0] >= 387.0
    assert pl_2["machine_fit_certified"] is False

    # 3. Optional Plate Prep on Large Format 400
    idx_lf = win.cb_printer_profile.findData("Large Format 400")
    assert idx_lf >= 0
    win.cb_printer_profile.setCurrentIndex(idx_lf)
    win._on_split_plates()
    assert win._split_worker is not None
    st_sp, pl_sp = _wait(win._split_worker)
    assert st_sp == "ok", f"Optional split failed: {pl_sp}"
    assert pl_sp["all_modules_fit_bed"] is True
    assert pl_sp["machine_fit_certified"] is False
    assert all(Path(p).is_file() for p in pl_sp["exported_3mf"])
    win.close()

