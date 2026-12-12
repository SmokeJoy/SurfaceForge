"""P7-UAT-R11 RAM optimization regressions: commit/VRAM telemetry, preflight memory plan,
parent transient cache release with lazy BVH/selection rebuild, tiled streaming build_trimesh_outputs=False
with 3MF roundtrip, and isolated GUI worker memory telemetry.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys

os.environ.setdefault("SURFACEFORGE_NO_DIALOGS", "1")

import numpy as np
from PIL import Image, ImageDraw
import pytest
import trimesh

from desktop.isolated_engine_worker import load_3mf_parts_for_studio
from desktop.main_window import MainWindow
from desktop.project_io import DecorRegionProjectConfig, StudioProject
import desktop.workers as workers_mod
from engine.compute.resource_monitor import (
    estimate_nondestructive_run_memory_mb,
    read_gpu_memory_mb,
    read_system_memory_gb,
)
import engine.geometry.nondestructive_engine as nde
from engine.geometry.nondestructive_engine import (
    DecorRegionSpec,
    ProtectedGeometryMask,
    apply_nondestructive_multi_region_painting,
    export_nondestructive_integral_3mf,
    manifold_to_trimesh,
)
from engine.geometry.surface_selection import (
    _SELECTION_INDEX_CACHE,
    compute_mesh_identity,
    get_mesh_selection_index,
    grow_contiguous_patch,
)
from engine.geometry.raycast_accel import SharedMeshRaycaster
from engine.geometry.universal_fixtures import make_oblique_curved_multiface_fixture
from engine.optics.multifilament import default_vice_city_8_palette


def _wait_qt_worker(app, worker, timeout_ms: int = 120000) -> tuple[str, object]:
    from PySide6.QtCore import QEventLoop, QTimer

    loop = QEventLoop()
    outcome: dict[str, object] = {"state": "timeout", "payload": "timeout"}

    def _ok(pl) -> None:
        outcome["state"] = "ok"
        outcome["payload"] = pl
        loop.quit()

    def _fail(msg: str) -> None:
        outcome["state"] = "failed"
        outcome["payload"] = msg
        loop.quit()

    def _can() -> None:
        outcome["state"] = "cancelled"
        outcome["payload"] = "cancelled"
        loop.quit()

    worker.finished_ok.connect(_ok)
    worker.failed.connect(_fail)
    worker.cancelled.connect(_can)
    QTimer.singleShot(timeout_ms, loop.quit)
    loop.exec()
    worker.wait(5000)
    for _ in range(5):
        app.processEvents()
    return str(outcome["state"]), outcome["payload"]


def _curved_two_layer_shell(span_x: float = 56.0, span_y: float = 42.0, thickness: float = 3.2):
    xs = np.linspace(-0.5 * span_x, 0.5 * span_x, 29)
    ys = np.linspace(-0.5 * span_y, 0.5 * span_y, 21)
    xg, yg = np.meshgrid(xs, ys)
    z_top = thickness + 0.0012 * (xg ** 2) - 0.0010 * (yg ** 2)
    z_bot = z_top - thickness
    ny, nx = xg.shape
    verts = np.vstack([
        np.column_stack([xg.ravel(), yg.ravel(), z_top.ravel()]),
        np.column_stack([xg.ravel(), yg.ravel(), z_bot.ravel()]),
    ])
    off = ny * nx
    faces = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            a = j * nx + i
            b = a + 1
            c = (j + 1) * nx + i + 1
            d = (j + 1) * nx + i
            faces.extend([[a, b, c], [a, c, d], [off + a, off + c, off + b], [off + a, off + d, off + c]])
    for i in range(nx - 1):
        a, b = i, i + 1
        faces.extend([[a, off + b, b], [a, off + a, off + b]])
        a2, b2 = (ny - 1) * nx + i, (ny - 1) * nx + i + 1
        faces.extend([[a2, b2, off + b2], [a2, off + b2, off + a2]])
    for j in range(ny - 1):
        a, b = j * nx, (j + 1) * nx
        faces.extend([[a, b, off + b], [a, off + b, off + a]])
        a2, b2 = j * nx + (nx - 1), (j + 1) * nx + (nx - 1)
        faces.extend([[a2, off + b2, b2], [a2, off + a2, off + b2]])
    tm0 = trimesh.Trimesh(vertices=verts, faces=np.asarray(faces, dtype=np.int64), process=True)
    trimesh.repair.fix_winding(tm0)
    mf0, _ = nde.trimesh_to_manifold_audited(tm0, allow_repair=True)
    rot = trimesh.transformations.euler_matrix(0.06, -0.08, 0.04)[:3, :4].tolist()
    mf_rot = mf0.transform(rot)
    tm_clean = manifold_to_trimesh(mf_rot)
    nrm_top = float(np.max(tm_clean.face_normals[:, 2]))
    seed = int(np.where(tm_clean.face_normals[:, 2] >= nrm_top - 0.05)[0][0])
    fids = grow_contiguous_patch(tm_clean, seed, angle_threshold_deg=42.0)
    return tm_clean, mf_rot, fids


def _multicolor_artwork(size: tuple[int, int] = (72, 72)) -> Image.Image:
    w, h = size
    im = Image.new("RGB", (w, h), (35, 110, 210))
    drw = ImageDraw.Draw(im)
    drw.rectangle([0, 0, w // 2, h // 2], fill=(240, 120, 30))
    drw.rectangle([w // 2, 0, w, h // 2], fill=(225, 45, 130))
    drw.rectangle([0, h // 2, w // 2, h], fill=(45, 185, 120))
    return im


def _make_demo_gui_project(tmp_path: Path, stl_path: Path, img_path: Path, out_dir: Path) -> StudioProject:
    fx = make_oblique_curved_multiface_fixture()
    fx["mesh"].export(str(stl_path))
    _multicolor_artwork((64, 64)).save(img_path)

    proj = StudioProject.default_vice_city_8slot()
    proj.model_path = str(stl_path)
    proj.image_path = str(img_path)
    proj.output_dir = str(out_dir)
    proj.export_mode = "integral"
    proj.resolution_mm_per_px = 3.0
    proj.compute_backend = "cpu_numpy"
    front_seed = int(fx["front_seed_face"])
    fids = grow_contiguous_patch(fx["mesh"], front_seed, angle_threshold_deg=40.0)
    proj.mesh_sha256 = str(compute_mesh_identity(fx["mesh"])["mesh_sha256"])
    proj.decor_regions = [
        DecorRegionProjectConfig(
            region_id="reg_1",
            name="Regione_1",
            face_ids=fids,
            image_path=str(img_path),
            projection_mode="planar_local",
        )
    ]
    return proj


def test_r11_ram_system_and_gpu_telemetry_fields() -> None:
    """System and GPU monitors must expose commit headroom and dedicated VRAM fields."""
    sm = read_system_memory_gb()
    assert "total_gb" in sm
    assert "available_gb" in sm
    assert "commit_total_gb" in sm
    assert "commit_avail_gb" in sm
    assert sm["commit_total_gb"] > 0.0
    if sys.platform == "win32":
        assert sm["commit_total_gb"] >= sm["total_gb"] - 0.1
    assert sm["commit_avail_gb"] >= 0.0

    gm = read_gpu_memory_mb(force=True)
    assert "used_mb" in gm
    assert "total_mb" in gm
    assert "dedicated_used_mb" in gm
    assert "dedicated_total_mb" in gm


def test_r11_ram_preflight_memory_plan_feasibility() -> None:
    """estimate_nondestructive_run_memory_mb is calibrated to dense runs, keeps 1.50 GB reserve & commit headroom."""
    dense_plan_low_avail = estimate_nondestructive_run_memory_mb(
        1_634_390,
        58_112,
        19,
        is_isolated_gui=True,
        parent_private_mb=1465.0,
        emergency_reserve_gb=1.5,
        available_gb=3.8,
        commit_avail_gb=12.0,
    )
    assert 3300.0 <= dense_plan_low_avail["estimated_child_peak_ws_mb"] <= 4000.0
    assert 4000.0 <= dense_plan_low_avail["estimated_child_peak_private_mb"] <= 4800.0
    assert dense_plan_low_avail["feasible"] is False
    assert "available_ram_shortfall" in dense_plan_low_avail["reason"]
    assert dense_plan_low_avail["required_available_gb"] > 4.5
    assert dense_plan_low_avail["required_available_conservative_gb"] > dense_plan_low_avail["required_available_gb"]
    assert dense_plan_low_avail["uncertainty_margin_pct"] == 15.0
    assert dense_plan_low_avail["calibration_basis"] == "workload_scaled_from_1_63m_live_measurement_not_hard_guarantee"
    assert "stima indicativa" in dense_plan_low_avail["guidance_it"].lower()

    dense_plan_low_commit = estimate_nondestructive_run_memory_mb(
        1_634_390,
        58_112,
        19,
        is_isolated_gui=True,
        parent_private_mb=1465.0,
        emergency_reserve_gb=1.5,
        available_gb=12.0,
        commit_avail_gb=3.8,
    )
    assert dense_plan_low_commit["feasible"] is False
    assert "commit_headroom_shortfall" in dense_plan_low_commit["reason"]
    assert dense_plan_low_commit["required_commit_avail_gb"] > 4.2

    dense_plan_ok = estimate_nondestructive_run_memory_mb(
        1_634_390,
        58_112,
        19,
        is_isolated_gui=True,
        parent_private_mb=1465.0,
        emergency_reserve_gb=1.5,
        available_gb=10.0,
        commit_avail_gb=12.0,
    )
    assert dense_plan_ok["feasible"] is True
    assert dense_plan_ok["reason"] == "feasible"


def test_r11_ram_isolated_worker_preflight_blocks_before_spawn(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When preflight detects insufficient RAM/commit, EngineRunWorker fails BEFORE spawning Popen."""
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    ud_dir = tmp_path / "userdata"
    ud_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("SURFACEFORGE_USER_DATA_DIR", str(ud_dir))

    proj = _make_demo_gui_project(
        tmp_path,
        tmp_path / "model.stl",
        tmp_path / "art.png",
        tmp_path / "exports",
    )

    monkeypatch.setattr(
        workers_mod,
        "read_system_memory_gb",
        lambda: {
            "total_gb": 32.0,
            "available_gb": 1.60,
            "commit_total_gb": 48.0,
            "commit_avail_gb": 0.90,
            "load_pct": 95.0,
        },
    )

    def _forbidden_popen(*args, **kwargs):
        raise AssertionError("subprocess.Popen must NOT be called when preflight memory_plan fails!")

    monkeypatch.setattr(workers_mod.subprocess, "Popen", _forbidden_popen)

    worker = workers_mod.EngineRunWorker(proj, isolate_process=True)
    worker.start()
    state, payload = _wait_qt_worker(app, worker, timeout_ms=30000)

    assert state == "failed"
    assert "Preflight memoria insufficiente" in str(payload)
    assert worker.last_crash_diagnostic_path is not None
    diag = json.loads(Path(worker.last_crash_diagnostic_path).read_text(encoding="utf-8"))
    assert "memory_at_start" in diag
    assert "memory_plan" in diag
    assert diag["memory_plan"]["feasible"] is False
    assert "post_reap_memory" in diag


def test_r11_ram_parent_transient_cache_release_and_lazy_rebuild(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Parent GUI cache trimming releases BVH, selection index cache, and staging buffers, then rebuilds lazily."""
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    ud_dir = tmp_path / "userdata_parent"
    ud_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("SURFACEFORGE_USER_DATA_DIR", str(ud_dir))

    proj = _make_demo_gui_project(
        tmp_path,
        tmp_path / "panel.stl",
        tmp_path / "art.png",
        tmp_path / "out",
    )
    win = MainWindow(initial_project=proj)
    try:
        mesh_loaded = trimesh.load(proj.model_path, force="mesh")
        win._loaded_mesh = mesh_loaded
        win._loaded_raycaster = SharedMeshRaycaster(mesh_loaded)
        assert win._loaded_mesh is not None
        assert win._loaded_raycaster is not None
        if win.viewport3d._gl_canvas is not None:
            win.viewport3d._gl_canvas.set_base_mesh_data(
                np.asarray(win._loaded_mesh.vertices, dtype=np.float32),
                np.asarray(win._loaded_mesh.vertex_normals, dtype=np.float32),
                np.full((len(win._loaded_mesh.vertices), 3), 0.7, dtype=np.float32),
                np.asarray(win._loaded_mesh.faces, dtype=np.int32),
            )

        win._loaded_raycaster.ensure_bvh()
        get_mesh_selection_index(win._loaded_mesh)
        assert win._loaded_raycaster._bvh_warmed is True
        assert hasattr(win._loaded_mesh, "ray")
        assert win._loaded_mesh._cache.cache.get("triangles_tree") is not None
        assert win._loaded_mesh in _SELECTION_INDEX_CACHE

        trim_info = win.release_transient_caches_for_isolated_run()
        assert "pre_trim_mb" in trim_info
        assert "post_trim_mb" in trim_info
        assert "os_ws_trimmed" in trim_info
        assert win._loaded_raycaster._bvh_warmed is False
        assert hasattr(win._loaded_mesh, "ray")
        assert win._loaded_mesh._cache.cache.get("triangles_tree") is None
        assert win._loaded_mesh not in _SELECTION_INDEX_CACHE
        if win.viewport3d._gl_canvas is not None:
            assert win.viewport3d._gl_canvas._pending_overlays == []
            assert win.viewport3d._gl_canvas._pending_material_parts == []
        assert win._loaded_mesh is not None and len(win._loaded_mesh.faces) > 0

        # Lazy rebuild works transparently after trimming
        win._loaded_raycaster.ensure_bvh()
        assert win._loaded_raycaster._bvh_warmed is True
        assert win._loaded_mesh._cache.cache.get("triangles_tree") is not None
        rebuilt_fids = grow_contiguous_patch(win._loaded_mesh, int(proj.decor_regions[0].face_ids[0]), angle_threshold_deg=40.0)
        assert len(rebuilt_fids) == len(proj.decor_regions[0].face_ids)
    finally:
        win.close()
        app.processEvents()


def test_r11_ram_tiled_engine_build_trimesh_outputs_false_roundtrip(tmp_path: Path) -> None:
    """build_trimesh_outputs=False skips duplicate Trimesh dict construction while passing P0 gates & 3MF roundtrip."""
    mesh, orig_mf, fids = _curved_two_layer_shell()
    art = _multicolor_artwork((72, 72))
    fils = default_vice_city_8_palette()
    spec = DecorRegionSpec(
        name="Patch_RAM_Opt",
        face_ids=fids,
        image=art,
        fit_mode="contain",
        projection_mode="planar_local",
        roi_regions=[{"name": "RoiCenter", "shape": "rect", "points": [[0.2, 0.2], [0.8, 0.8]], "coord_space": "image"}],
    )
    res = apply_nondestructive_multi_region_painting(
        mesh,
        [spec],
        fils,
        protected_mask=ProtectedGeometryMask(min_structural_wall_mm=1.60),
        resolution_mm_per_px=1.6,
        tile_size_cells=12,
        orig_manifold=orig_mf,
        build_trimesh_outputs=False,
    )
    assert res.gate_passed is True, f"Gate failed unexpectedly: {res.gate_failures}"
    assert res.meshes == {}
    assert not res.core_manifold.is_empty()
    assert len(res.material_manifolds) >= 1

    exp_info = export_nondestructive_integral_3mf(
        res,
        fils,
        tmp_path / "exports",
        filename="ram_opt_test.3mf",
    )
    assert exp_info["modules"][0]["roundtrip"]["roundtrip_passed"] is True
    assert exp_info["modules"][0]["roundtrip_vs_cad"]["roundtrip_passed"] is True
    reloaded, _cols, parts = load_3mf_parts_for_studio(exp_info["exported_paths"][0], fils)
    assert "StructuralCore_F0" in reloaded
    assert len(parts) >= 2


def test_r11_ram_isolated_gui_run_records_memory_plan_and_watchdog(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Full MainWindow isolated execution records memory_plan, parent_watchdog, parent_reload_memory, and passes."""
    sm = read_system_memory_gb()
    if sm["available_gb"] < 2.5 or sm.get("commit_avail_gb", sm["available_gb"]) < 1.5:
        pytest.skip(
            f"Host memory reserve pressure during interactive session "
            f"(avail={sm['available_gb']:.2f} GB, commit_avail={sm.get('commit_avail_gb', 0.0):.2f} GB)"
        )

    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    ud_dir = tmp_path / "userdata_e2e"
    ud_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("SURFACEFORGE_USER_DATA_DIR", str(ud_dir))

    proj = _make_demo_gui_project(
        tmp_path,
        tmp_path / "e2e_panel.stl",
        tmp_path / "e2e_art.png",
        tmp_path / "e2e_out",
    )
    win = MainWindow(initial_project=proj)
    outcomes: list[tuple[str, object]] = []
    rel_info: dict[str, object] = {}
    try:
        win._on_run_engine(isolate_override=True)
        worker = win._engine_worker
        assert worker is not None
        st, pl = _wait_qt_worker(app, worker, timeout_ms=120000)
        outcomes.append((st, pl))
        rel_info = win.release_final_result_memory()
    finally:
        win.close()
        app.processEvents()

    assert len(outcomes) == 1
    st, pl = outcomes[0]
    assert st == "ok", f"Isolated GUI run failed: {pl}"
    assert isinstance(pl, dict)
    assert "process_tree_mb" in rel_info
    sp = pl.get("stage_profile") or {}
    assert "memory_at_start" in sp
    assert "memory_plan" in sp
    assert "parent_watchdog" in sp
    assert "post_reap_memory" in sp
    assert "parent_reload_memory" in sp
    assert "peak_process_tree_private_mb" in sp
