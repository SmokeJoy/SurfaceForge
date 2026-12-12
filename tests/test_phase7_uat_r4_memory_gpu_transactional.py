"""P7-UAT-R4 verification tests: adaptive preflight RAM guard, transactional mesh rollback,
OpenGL 4.3 Compute CIEDE2000 & mesh kernels, signed volume sanitization, integral mode, and leak check.
"""

from __future__ import annotations

import gc
import os
from pathlib import Path

os.environ.setdefault("SURFACEFORGE_NO_DIALOGS", "1")

import numpy as np
from PIL import Image
import pytest
import trimesh

from desktop.project_io import StudioProject
from desktop.workers import EngineRunWorker
from engine.compute.gpu_backend import (
    AUTO_GPU_MESH_CROSSOVER_FACES,
    AUTO_GPU_OPTICS_CROSSOVER_OPS,
    gpu_compute_face_normals_and_areas,
    gpu_match_srgb_to_gamut_ciede2000,
    resolve_compute_backend,
)
from engine.compute.resource_monitor import (
    MemoryBudgetExceededError,
    ResourceBudget,
    read_process_memory_mb,
)
from engine.geometry.nondestructive_engine import (
    SIGNED_VOLUME_ARTIFACT_TOL_MM3,
    GeometryGateError,
    _sanitize_signed_volume_mm3,
    verify_nondestructive_complementary,
)
from engine.geometry.surface_selection import (
    MeshSelectionIndex,
    compute_mesh_identity,
    select_faces_by_axis,
)
from engine.optics.multifilament import (
    build_multifilament_gamut,
    default_vice_city_8_palette,
    get_last_optical_backend_info,
    match_image_to_gamut,
)


def test_r4_preflight_ram_refusal_blocks_before_mesh_load(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import engine.compute.resource_monitor as rm

    monkeypatch.setattr(rm, "read_system_memory_gb", lambda: {"total_gb": 31.29, "available_gb": 0.71, "load_pct": 97.7})
    monkeypatch.setattr(rm, "read_process_memory_mb", lambda: {"working_set_mb": 220.0, "private_mb": 200.0, "peak_working_set_mb": 220.0})

    called = {"loaded": False}

    def _boom(*args, **kwargs):
        called["loaded"] = True
        return trimesh.creation.box((10, 10, 10))

    monkeypatch.setattr(trimesh, "load", _boom)

    budget = ResourceBudget(preview_ram_limit_gb=8.0, min_system_free_gb=6.0, emergency_system_free_gb=1.5)
    with pytest.raises(MemoryBudgetExceededError, match=r"0\.71 GB"):
        budget.preflight_check("mesh_load", estimated_mb=180.0, mode="preview")
    assert called["loaded"] is False


def test_r4_advisory_low_memory_mode_halves_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    import engine.compute.resource_monitor as rm

    monkeypatch.setattr(rm, "read_system_memory_gb", lambda: {"total_gb": 31.29, "available_gb": 3.50, "load_pct": 88.8})
    monkeypatch.setattr(rm, "read_process_memory_mb", lambda: {"working_set_mb": 450.0, "private_mb": 400.0, "peak_working_set_mb": 450.0})

    budget = ResourceBudget(preview_ram_limit_gb=8.0, min_system_free_gb=6.0, emergency_system_free_gb=1.5)
    info = budget.preflight_check("mesh_load", estimated_mb=120.0, mode="preview")
    assert info["low_memory_mode"] is True
    assert budget.low_memory_mode is True
    assert budget.recommended_ray_chunk_size(1024) == 256
    assert budget.recommended_optical_chunk_px(65536) == 16384


def test_r4_transactional_mainwindow_rollback_on_low_ram(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("SURFACEFORGE_USER_DATA_DIR", str(tmp_path / "user_data"))
    from PySide6.QtWidgets import QApplication
    from desktop.main_window import MainWindow
    import engine.compute.resource_monitor as rm

    app = QApplication.instance() or QApplication([])

    stl_old = tmp_path / "active_good.stl"
    stl_new = tmp_path / "new_heavy_cover.stl"
    trimesh.creation.box(extents=(60.0, 40.0, 12.0)).export(stl_old)
    trimesh.creation.box(extents=(80.0, 50.0, 14.0)).export(stl_new)

    proj = StudioProject()
    proj.model_path = str(stl_old)
    win = MainWindow(initial_project=proj)
    try:
        win._load_mesh_into_studio(stl_old, check_invalidation=False, sync=True)
        app.processEvents()
        old_mesh = win._loaded_mesh
        assert old_mesh is not None
        assert Path(win.ed_model.text()).name == "active_good.stl"

        # Now simulate critical low system RAM (0.71 GB < 1.50 GB guard) before dropping stl_new
        monkeypatch.setattr(rm, "read_system_memory_gb", lambda: {"total_gb": 31.29, "available_gb": 0.71, "load_pct": 97.7})
        win._handle_dropped_file(str(stl_new))
        app.processEvents()

        # Transactional invariant: active mesh, ed_model, and project.model_path remain on active_good.stl!
        assert win._loaded_mesh is old_mesh
        assert Path(win.ed_model.text()).name == "active_good.stl"
        assert Path(win.project.model_path).name == "active_good.stl"
        info_txt = win.lbl_mesh_info.text()
        assert "FALLITO" in info_txt
        assert "new_heavy_cover.stl" in info_txt
        assert "active_good.stl" in info_txt
    finally:
        win.close()
        app.processEvents()


def test_r4_gpu_crossover_and_compute_parity() -> None:
    # Small workload under gpu_auto must pick cpu_numpy cleanly
    dec_small = resolve_compute_backend("gpu_auto", workload_ops=AUTO_GPU_OPTICS_CROSSOVER_OPS // 4)
    assert dec_small["backend"] == "cpu_numpy"

    fils = default_vice_city_8_palette()[:4]
    gamut = build_multifilament_gamut(fils, layer_height_mm=0.12, max_top_layers=4)
    rng = np.random.default_rng(42)
    # 128x128 (16,384 px) => > 1.3M ops with K combos, well above crossover when GPU is native
    target = rng.uniform(0.05, 0.95, size=(128, 128, 3)).astype(np.float64)

    cpu_idx, _ = match_image_to_gamut(
        target,
        gamut,
        selective_dither_de_threshold=0.0,
        compute_backend="cpu_numpy",
    )
    assert get_last_optical_backend_info()["actual_backend"] == "cpu_numpy"

    # Attempt GPU force (on Windows RTX 4060 desktop runs OpenGL 4.3 Compute; under offscreen skips cleanly)
    best_gpu, used_gpu, gpu_info = gpu_match_srgb_to_gamut_ciede2000(
        target.reshape(-1, 3),
        gamut.lab,
        top_k=8,
        requested_backend="gpu_force",
    )
    if used_gpu != "gpu_opengl_compute":
        pytest.skip(f"OpenGL 4.3 Compute context unavailable in current Qt/driver mode ({gpu_info.get('reason')})")

    match_pct = float(np.mean(best_gpu.reshape(128, 128) == cpu_idx) * 100.0)
    assert match_pct >= 99.9, f"GPU CIEDE2000 match too low: {match_pct:.3f}%"

    # Verify smart_hybrid end-to-end forwarding uses GPU OpenGL 4.3 Compute too
    from engine.optics.smart_hybrid import SmartHybridConfig, optimize_smart_hybrid_states

    paint_m = np.ones((128, 128), dtype=bool)
    z_m = np.zeros((128, 128), dtype=np.float64)
    sh_cfg = SmartHybridConfig(name="SMART_QUALITY", bg_max_top_layers=2, bg_swap_penalty_de=0.5, layer_prune_de_budget=0.8, roi_dither_de=0.0)
    optimize_smart_hybrid_states(
        target,
        gamut,
        paint_m,
        z_m,
        0.12,
        config=sh_cfg,
        compute_backend="gpu_force",
    )
    assert get_last_optical_backend_info()["actual_backend"] == "gpu_opengl_compute"

    # Dense mesh normals/areas OpenGL 4.3 compute vs CPU
    sphere = trimesh.creation.icosphere(subdivisions=5, radius=40.0)  # 20,480 faces
    verts = np.asarray(sphere.vertices, dtype=np.float32)
    faces = np.asarray(sphere.faces, dtype=np.uint32)
    n_gpu, a_gpu, cos_gpu, used_m, _ = gpu_compute_face_normals_and_areas(
        verts,
        faces,
        axis_dir=(0.0, 0.0, 1.0),
        requested_backend="gpu_force",
    )
    assert used_m == "gpu_opengl_compute"
    max_n_diff = float(np.max(np.abs(n_gpu - np.asarray(sphere.face_normals, dtype=np.float32))))
    max_a_diff = float(np.max(np.abs(a_gpu - np.asarray(sphere.area_faces, dtype=np.float32))))
    assert max_n_diff < 1e-4
    assert max_a_diff < 1e-3
    assert cos_gpu is not None and cos_gpu.shape == (len(faces),)


def test_r4_sanitize_signed_volume_and_audit_scopes() -> None:
    # Tiny floating-point negative artifact within [-1e-3, 0) clamps cleanly to 0.0
    errs: list[str] = []
    clamped = _sanitize_signed_volume_mm3(-1e-6, "test_sliver", failures=errs)
    assert clamped == 0.0
    assert errs == []
    assert SIGNED_VOLUME_ARTIFACT_TOL_MM3 == pytest.approx(1e-3)

    # Large negative volume must fail closed (both list-append mode and raise mode)
    errs_fail: list[str] = []
    _sanitize_signed_volume_mm3(-0.5, "corrupt_sol", failures=errs_fail)
    assert len(errs_fail) == 1 and "corrupt_sol" in errs_fail[0]
    with pytest.raises(GeometryGateError):
        _sanitize_signed_volume_mm3(-0.5, "corrupt_sol")

    import manifold3d as m3d

    box_mf = m3d.Manifold.cube([20.0, 20.0, 10.0], center=True)
    comp = verify_nondestructive_complementary(box_mf, box_mf, {})
    assert comp["symmetric_diff_mm3"] >= 0.0
    assert comp["signed_volume_artifact_tol_mm3"] == pytest.approx(1e-3)


def test_r4_export_mode_integral_honored_on_legacy_axis(tmp_path: Path) -> None:
    stl_p = tmp_path / "oversize_panel.stl"
    img_p = tmp_path / "art.png"
    trimesh.creation.box(extents=(380.0, 290.0, 8.0)).export(stl_p)
    Image.new("RGB", (64, 64), (210, 40, 80)).save(img_p)

    proj = StudioProject()
    proj.model_path = str(stl_p)
    proj.image_path = str(img_p)
    proj.output_dir = str(tmp_path / "out_integral")
    proj.selection_workflow_mode = "legacy_axis"
    proj.decorable_axis = "+Z"
    proj.export_mode = "integral"
    proj.decor_regions = []
    proj.filaments = StudioProject.default_vice_city_8slot().filaments[:3]
    proj.resolution_mm_per_px = 5.0
    proj.compute_backend = "cpu_numpy"

    worker = EngineRunWorker(proj)
    results: list[dict] = []
    errors: list[str] = []
    worker.finished_ok.connect(results.append)
    worker.failed.connect(errors.append)
    worker.run()

    assert not errors, f"EngineRunWorker failed: {errors}"
    assert len(results) == 1
    res = results[0]
    assert res["export_kind"] == "integral_unsplit_design"
    assert res["coverage_audit"]["coverage_metric_scope"] == "sampled_valid_grid_cells_not_exhaustive_triangles"
    assert Path(res["exported_3mf"][0]).is_file()


def test_r4_multi_cycle_load_select_release_leak_stability(tmp_path: Path) -> None:
    sphere = trimesh.creation.icosphere(subdivisions=4, radius=55.0)  # 5,120 tris
    stl_p = tmp_path / "cycle_mesh.stl"
    sphere.export(stl_p)

    gc.collect()
    pm_start = read_process_memory_mb()["working_set_mb"]

    for _ in range(3):
        m = trimesh.load(stl_p, force="mesh")
        if hasattr(m, "_cache"):
            m._cache.clear()
        _ = compute_mesh_identity(m)
        idx = MeshSelectionIndex(m)
        idx.ensure_csr()
        fids = select_faces_by_axis(m, "+Z", min_normal_cos=0.25, compute_backend="cpu_numpy")
        assert len(fids) > 100
        del idx, m
        gc.collect()

    pm_end = read_process_memory_mb()["working_set_mb"]
    delta_mb = pm_end - pm_start
    assert delta_mb < 150.0, f"Unexpected working set growth across 3 cycles: {delta_mb:.2f} MB"
