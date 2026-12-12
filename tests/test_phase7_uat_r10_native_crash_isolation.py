"""Phase 7 UAT-R10 regressions: serialized rtree locking, viewport GPU hover guard,
Win32 ctypes HANDLE hardening, full crash traceback diagnostics, and isolated GUI worker recovery.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import threading

import numpy as np
from PIL import Image
import pytest
import trimesh

from desktop.main_window import MainWindow
from desktop.project_io import DecorRegionProjectConfig, StudioProject
from engine.compute.resource_monitor import (
    _init_win32_apis,
    read_process_memory_mb,
    read_process_tree_memory_mb,
    read_system_memory_gb,
)
from engine.geometry.raycast_accel import SharedMeshRaycaster
from engine.geometry.universal_fixtures import make_oblique_curved_multiface_fixture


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


def _make_demo_gui_project(tmp_path: Path, stl_path: Path, img_path: Path, out_dir: Path) -> StudioProject:
    fx = make_oblique_curved_multiface_fixture()
    fx["mesh"].export(str(stl_path))
    arr = np.full((64, 64, 3), [40, 180, 220], dtype=np.uint8)
    arr[16:48, 16:48] = [245, 200, 45]
    Image.fromarray(arr).save(img_path)

    proj = StudioProject.default_vice_city_8slot()
    proj.model_path = str(stl_path)
    proj.image_path = str(img_path)
    proj.output_dir = str(out_dir)
    proj.export_mode = "integral"
    proj.resolution_mm_per_px = 3.0
    proj.compute_backend = "cpu_numpy"
    front_seed = int(fx["front_seed_face"])
    from engine.geometry.surface_selection import compute_mesh_identity, grow_contiguous_patch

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


def test_r10_shared_raycaster_concurrent_rtree_serialized_no_access_violation() -> None:
    """Concurrent queries across multiple threads sharing a Trimesh/rtree Index must NEVER cause access violations."""
    mesh = trimesh.creation.icosphere(subdivisions=4)
    rc = SharedMeshRaycaster(mesh, default_chunk_size=128)
    rc.ensure_bvh()

    rng = np.random.default_rng(42)
    origins = rng.uniform(-1.5, 1.5, size=(240, 3)).astype(np.float64)
    origins[:, 2] = 3.0
    dirs = np.tile([0.0, 0.0, -1.0], (len(origins), 1))
    errors: list[tuple[str, str]] = []
    hit_counts: list[int] = []
    lock = threading.Lock()

    def _worker() -> None:
        try:
            for _ in range(15):
                locs, _, _ = rc.intersects_location_chunked(origins, dirs, multiple_hits=True, chunk_size=80)
                with lock:
                    hit_counts.append(len(locs))
        except Exception as exc:
            with lock:
                errors.append((type(exc).__name__, str(exc)))

    threads = [threading.Thread(target=_worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30.0)

    assert errors == []
    assert len(hit_counts) == 60
    assert len(set(hit_counts)) == 1 and hit_counts[0] > 0


def test_r10_viewport_gpu_background_hover_no_cpu_rtree_and_busy_locks_picking(monkeypatch: pytest.MonkeyPatch) -> None:
    """When GPU canvas returns None (empty background), hover MUST NOT fall back to CPU rtree pick_visible_face;
    furthermore _set_busy(True) must lock viewport picking interactions cleanly.
    """
    from PySide6.QtWidgets import QApplication
    import desktop.viewport3d as vp3d

    os.environ.setdefault("SURFACEFORGE_NO_DIALOGS", "1")
    app = QApplication.instance() or QApplication([])
    assert app is not None

    win = MainWindow()
    try:
        mesh = trimesh.creation.box(extents=(40.0, 40.0, 8.0))
        win.viewport3d._mesh = mesh
        cpu_calls = {"n": 0}

        def _fail_if_called(*args, **kwargs):
            cpu_calls["n"] += 1
            return 0, np.zeros(3)

        monkeypatch.setattr(vp3d, "pick_visible_face", _fail_if_called)

        class _FakeGLCanvas:
            gl_error_reason = ""

            def pick_face_at_pixel(self, _x: int, _y: int):
                return None  # empty background click/hover

        win.viewport3d._gl_canvas = _FakeGLCanvas()  # type: ignore[assignment]
        win.viewport3d._show_uv_mode = False
        assert win.viewport3d._pick_face_fast(12.0, 14.0) is None
        assert cpu_calls["n"] == 0, "Empty background hover under active GPU MUST NOT fall back to CPU rtree"

        # Busy lock prevents both click and brush picking regardless of backend
        win.viewport3d._gl_canvas = None
        win._set_busy(True)
        assert win.viewport3d._interaction_locked is True
        win.viewport3d._apply_click_pick(12.0, 14.0, modifiers=0)  # type: ignore[arg-type]
        win.viewport3d._apply_brush_at(12.0, 14.0, mode="add")
        assert cpu_calls["n"] == 0
        win._set_busy(False)
        assert win.viewport3d._interaction_locked is False
    finally:
        win.close()


def test_r10_resource_monitor_win32_ctypes_argtypes_and_multithread_safety() -> None:
    """Verify thread-safe Win32 ctypes initialization with 64-bit c_void_p HANDLEs and stress safety."""
    if sys.platform == "win32":
        import ctypes

        apis = _init_win32_apis()
        assert apis["k32"].GetCurrentProcess.restype is ctypes.c_void_p
        assert apis["k32"].OpenProcess.restype is ctypes.c_void_p
        assert apis["psapi"].GetProcessMemoryInfo.argtypes[0] is ctypes.c_void_p

    errs: list[str] = []

    def _hammer() -> None:
        try:
            for _ in range(40):
                pm = read_process_memory_mb()
                sm = read_system_memory_gb()
                pt = read_process_tree_memory_mb()
                assert pm["working_set_mb"] >= 0.0
                assert sm["total_gb"] > 0.0
                assert pt["self_working_set_mb"] >= 0.0
        except Exception as exc:
            errs.append(f"{type(exc).__name__}: {exc}")

    ts = [threading.Thread(target=_hammer) for _ in range(4)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(timeout=20.0)
    assert errs == []


def test_r10_crash_diagnostic_captures_traceback_and_taints_inproc_state(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """In-process access violation must write timestamped traceback JSON (preserving last_geometry_gate_diagnostic.json)
    and block subsequent in-process retries fail-closed until restart.
    """
    from PySide6.QtWidgets import QApplication

    ud = tmp_path / "ud_inproc"
    ud.mkdir(parents=True, exist_ok=True)
    diag_dir = ud / "diagnostics"
    diag_dir.mkdir(parents=True, exist_ok=True)
    preserved_gate = diag_dir / "last_geometry_gate_diagnostic.json"
    preserved_gate.write_text('{"keep": true}', encoding="utf-8")

    monkeypatch.setenv("SURFACEFORGE_USER_DATA_DIR", str(ud))
    monkeypatch.setenv("SURFACEFORGE_NO_DIALOGS", "1")
    app = QApplication.instance() or QApplication([])
    assert app is not None

    proj = _make_demo_gui_project(tmp_path, tmp_path / "ob.stl", tmp_path / "art.png", tmp_path / "exports")
    win = MainWindow(initial_project=proj)
    try:
        win._on_run_engine(isolate_override=False, inject_fault_mode="access_violation")
        assert win._engine_worker is not None
        st, pl = _wait_qt_worker(app, win._engine_worker, timeout_ms=30000)
        assert st == "failed"
        assert "access violation" in str(pl).lower()
        assert win._native_state_tainted is True
        assert preserved_gate.read_text(encoding="utf-8") == '{"keep": true}'

        crashes = sorted(diag_dir.glob("crash_diagnostic_*.json"))
        assert len(crashes) == 1
        cdata = json.loads(crashes[0].read_text(encoding="utf-8"))
        assert cdata["native_state_tainted"] is True
        assert cdata["worker_name"] == "EngineRunWorker[inproc]"
        assert "workers.py" in str(cdata.get("traceback", "")) and "access violation" in str(cdata.get("traceback", ""))

        # Subsequent in-process retry MUST be blocked fail-closed
        prev_worker = win._engine_worker
        win._on_run_engine(isolate_override=False)
        assert win._engine_worker is prev_worker
        assert "invalidato" in win.statusBar().currentMessage().lower()
    finally:
        win.close()


def test_r10_isolated_gui_worker_lifecycle_abort_crash_cancel_and_5x_recovery(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Real GUI lifecycle test using isolated child processes (--engine-worker-job):
    memory abort -> retry OK -> native child crash 0xC0000005 -> retry OK -> forced GUI cancel -> 5 consecutive runs + Plate Prep OK.
    """
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication

    ud = tmp_path / "ud_iso"
    out_dir = tmp_path / "exports_iso"
    monkeypatch.setenv("SURFACEFORGE_USER_DATA_DIR", str(ud))
    monkeypatch.setenv("SURFACEFORGE_NO_DIALOGS", "1")
    monkeypatch.setenv("SURFACEFORGE_ISOLATE_ENGINE_WORKER", "1")
    app = QApplication.instance() or QApplication([])
    assert app is not None

    proj = _make_demo_gui_project(tmp_path, tmp_path / "ob.stl", tmp_path / "art.png", out_dir)
    win = MainWindow(initial_project=proj)
    try:
        # 1) Simulated memory abort -> retry succeeds
        win._on_run_engine(inject_fault_mode="memory_abort", isolate_override=True)
        assert win._engine_worker is not None
        st1, pl1 = _wait_qt_worker(app, win._engine_worker, timeout_ms=45000)
        assert st1 == "failed"
        assert "memory abort" in str(pl1).lower()
        assert win._native_state_tainted is False

        # 2a) Simulated Python OSError access violation in child process -> parent GUI survives & recovers
        win._on_run_engine(inject_fault_mode="access_violation", isolate_override=True)
        st2, pl2 = _wait_qt_worker(app, win._engine_worker, timeout_ms=45000)
        assert st2 == "failed"
        assert "access violation" in str(pl2).lower()
        assert win._native_state_tainted is False

        # 2b) Simulated hard native process termination (exit 0xC0000005 on Win / 8-bit exit code 5 on POSIX) -> parent GUI survives & logs crash diagnostic
        win._on_run_engine(inject_fault_mode="native_abort", isolate_override=True)
        st2b, pl2b = _wait_qt_worker(app, win._engine_worker, timeout_ms=45000)
        assert st2b == "failed"
        pl2b_low = str(pl2b).lower()
        assert "terminato in modo anomalo" in pl2b_low
        if sys.platform.startswith("win"):
            assert "0xc0000005" in pl2b_low
        else:
            assert "0x00000005" in pl2b_low or "exit code 5" in pl2b_low
        assert win._native_state_tainted is False
        diag_files = sorted((ud / "diagnostics").glob("crash_diagnostic_*.json"))
        assert len(diag_files) >= 3

        # 3) Forced cancellation via GUI while child is blocked inside slow_block
        win._on_run_engine(inject_fault_mode="slow_block", isolate_override=True)
        assert win._engine_worker is not None
        QTimer.singleShot(450, win._on_cancel)
        st3, _ = _wait_qt_worker(app, win._engine_worker, timeout_ms=30000)
        assert st3 == "cancelled"
        assert not any(p.name.startswith(".staging") for p in out_dir.iterdir() if p.is_dir())

        # 4) 5 consecutive successful runs in the exact same MainWindow session via isolated child processes
        parent_pid = os.getpid()
        child_pids: list[int] = []
        for idx in range(5):
            win._on_run_engine(isolate_override=True)
            assert win._engine_worker is not None
            st_ok, pl_ok = _wait_qt_worker(app, win._engine_worker, timeout_ms=120000)
            assert st_ok == "ok", f"Consecutive isolated run {idx + 1}/5 failed: {pl_ok}"
            assert isinstance(pl_ok, dict)
            assert pl_ok.get("worker_isolated") is True
            wpid = int(pl_ok["worker_pid"])
            assert wpid != parent_pid
            child_pids.append(wpid)
            assert len(list(pl_ok.get("exported_3mf") or [])) == 1
            assert Path(str(pl_ok["exported_3mf"][0])).is_file()
            ptols = dict(pl_ok.get("part_tolerances") or {})
            assert ptols and "StructuralCore_F0" in ptols

        assert len(set(child_pids)) == 5

        from desktop.isolated_engine_worker import reconstruct_nd_result_from_3mf
        from engine.optics.beer_lambert import Filament

        fils_check = [Filament(f.name, tuple(int(c) for c in f.rgb), td_mm=float(f.td_mm)) for f in win.project.filaments[:8]]
        rec_check = reconstruct_nd_result_from_3mf(
            pl_ok["exported_3mf"][0],
            win.project.model_path,
            fils_check,
            part_tolerances=dict(pl_ok.get("part_tolerances") or {}),
        )
        for ep_name, ep_mf, _ in rec_check.material_export_parts:
            if ep_name in pl_ok["part_tolerances"] and hasattr(ep_mf, "get_tolerance"):
                assert float(ep_mf.get_tolerance()) >= float(pl_ok["part_tolerances"][ep_name]) - 1e-18

        # 5) Downstream Plate Prep splitting from isolated integral 3MF must succeed identically
        win._on_split_plates()
        assert win._split_worker is not None
        st_sp, pl_sp = _wait_qt_worker(app, win._split_worker, timeout_ms=120000)
        assert st_sp == "ok", f"Plate Prep after isolated export failed: {pl_sp}"
        assert isinstance(pl_sp, dict) and Path(str(pl_sp["exported_3mf"][0])).is_file()
    finally:
        win.close()


def test_r10_plate_split_tile_box_canonical_disjoint_preserves_cad_and_core(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Verify 3MF-reconstructed 388mm Plate Prep passes all P0/reassembly gates and
    can deterministically fall back to tile_box_canonical_disjoint when trim_by_plane triggers a sliver.
    """
    from desktop.isolated_engine_worker import reconstruct_nd_result_from_3mf
    from desktop.workers import execute_engine_pipeline
    import engine.geometry.nondestructive_engine as nde
    from engine.geometry.surface_selection import grow_contiguous_patch
    from engine.optics.beer_lambert import Filament
    from tests.test_phase7_universal_3d_decorator import _make_pattern_image, make_large_shell_388mm_fixture

    ud = tmp_path / "ud_split_fb"
    monkeypatch.setenv("SURFACEFORGE_USER_DATA_DIR", str(ud))
    fix = make_large_shell_388mm_fixture()
    stl_388 = tmp_path / "shell_388.stl"
    fix["mesh"].export(str(stl_388))
    art = tmp_path / "art.png"
    _make_pattern_image((20, 60, 210), (240, 200, 40)).save(art)

    proj = StudioProject.default_vice_city_8slot()
    proj.model_path = str(stl_388)
    proj.image_path = str(art)
    proj.output_dir = str(tmp_path / "exports_int")
    proj.export_mode = "integral"
    proj.resolution_mm_per_px = 4.0
    seed_388 = int(np.argmax(fix["mesh"].face_normals[:, 2]))
    patch_388 = grow_contiguous_patch(fix["mesh"], seed_388, angle_threshold_deg=55.0)
    proj.decor_regions = [
        DecorRegionProjectConfig(region_id="r1", name="Regione 1", face_ids=list(patch_388), image_path=str(art))
    ]

    res = execute_engine_pipeline(proj)
    nd_orig = res["nd_result"]
    ptols = {"StructuralCore_F0": float(nd_orig.core_manifold.get_tolerance())}
    for ep_name, ep_mf, _ in nd_orig.material_export_parts:
        ptols[str(ep_name)] = float(ep_mf.get_tolerance())

    fils = [Filament(f.name, tuple(int(c) for c in f.rgb), td_mm=float(f.td_mm)) for f in proj.filaments[:8]]
    nd_rec = reconstruct_nd_result_from_3mf(res["exported_3mf"][0], stl_388, fils, part_tolerances=ptols)
    prof = nde.get_printer_profile("Large Format 400")

    sp_ok = nde.split_nondestructive_assembly_to_bed(
        nd_rec, fils, tmp_path / "split_direct", paint_axis="+Z", auto_split=True, printer_profile=prof
    )
    assert sp_ok["reassembly_audit"]["reassembly_passed"] is True

    # Simulate trim_by_plane + tile_box_boolean Gate failure on first 2 attempts of module 2 -> force canonical disjoint fallback
    real_exp = nde._export_and_verify_tile
    calls_per_out: dict[str, int] = {}

    def _mock_exp(parts_mf, out_path, rot_mat, brim_mm, prime_tower_mm, printer_profile=None):
        key = Path(out_path).name
        calls_per_out[key] = calls_per_out.get(key, 0) + 1
        if key == "studio_nondestructive_mod_2.3mf" and calls_per_out[key] <= 2:
            raise nde.GeometryGateError("Simulated Linux sliver negative overlap on trim_by_plane/tile_box_boolean")
        return real_exp(parts_mf, out_path, rot_mat, brim_mm, prime_tower_mm, printer_profile=printer_profile)

    monkeypatch.setattr(nde, "_export_and_verify_tile", _mock_exp)
    sp_fb = nde.split_nondestructive_assembly_to_bed(
        nd_rec, fils, tmp_path / "split_fallback", paint_axis="+Z", auto_split=True, printer_profile=prof
    )
    assert sp_fb["reassembly_audit"]["reassembly_passed"] is True
    assert float(sp_fb["reassembly_audit"]["symmetric_diff_mm3"]) <= 0.01
    assert float(sp_fb["reassembly_audit"]["max_pairwise_overlap_mm3"]) <= 0.001
    mod2_rep = [m for m in sp_fb["modules"] if m["module_id"] == 2][0]
    assert mod2_rep["tile_clip_strategy"] == "tile_box_canonical_disjoint"


def test_r10_combined_process_tree_budget_and_telemetry(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify read_pid_memory_mb, non-double-counted process-tree aggregation, combined GUI+child limit, and StageProfiler peak tree stats."""
    import engine.compute.resource_monitor as rm

    self_pid = os.getpid()
    live_self = rm.read_pid_memory_mb(self_pid)
    assert live_self["working_set_mb"] > 0.0

    # Synthetic process tree: parent(10000) -> child(20000 = self) -> grandchild(30000)
    monkeypatch.setattr(rm, "_find_child_pids", lambda root: [20000, 30000] if root == 10000 else [30000])
    monkeypatch.setattr(
        rm,
        "read_process_memory_mb",
        lambda: {"working_set_mb": 4096.0, "private_mb": 3800.0, "peak_working_set_mb": 4200.0},
    )
    pid_map = {
        10000: {"working_set_mb": 3072.0, "private_mb": 2900.0, "peak_working_set_mb": 3200.0},
        20000: {"working_set_mb": 4096.0, "private_mb": 3800.0, "peak_working_set_mb": 4200.0},
        30000: {"working_set_mb": 2048.0, "private_mb": 1900.0, "peak_working_set_mb": 2100.0},
    }
    monkeypatch.setattr(rm, "read_pid_memory_mb", lambda p: dict(pid_map[int(p)]))
    monkeypatch.setattr(rm, "read_system_memory_gb", lambda: {"total_gb": 32.0, "available_gb": 14.0, "load_pct": 56.0})
    monkeypatch.setattr(rm, "read_gpu_memory_mb", lambda: {"available": True, "name": "MockGPU", "used_mb": 500.0, "total_mb": 8192.0, "free_mb": 7692.0, "util_pct": 5.0})

    # Even if called from self_pid (when root=10000 and self_pid already in descendants), no double counting occurs
    monkeypatch.setattr(os, "getpid", lambda: 20000)
    tree = rm.read_process_tree_memory_mb(root_pid=10000)
    assert tree["root_pid"] == 10000
    assert tree["tree_working_set_mb"] == pytest.approx(3072.0 + 4096.0 + 2048.0, abs=0.1)
    assert tree["tree_private_mb"] == pytest.approx(2900.0 + 3800.0 + 1900.0, abs=0.1)
    assert tree["child_process_count"] == 2
    assert sorted(tree["pids_measured"]) == [10000, 20000, 30000]

    # Combined GUI + child + grandchild is 9.0 GB > 8.0 GB limit, even though each process alone is <= 4.0 GB
    budget = rm.ResourceBudget(final_ram_limit_gb=8.0, process_tree_root_pid=10000)
    with pytest.raises(rm.MemoryBudgetExceededError, match="combinato"):
        budget.check_memory("combined_stage", mode="final")

    # StageProfiler captures peak_process_tree_ws_mb / peak_process_tree_private_mb across stages
    prof = rm.StageProfiler(process_tree_root_pid=10000)
    prof.record("s1", dt_s=0.1)
    pid_map[30000] = {"working_set_mb": 512.0, "private_mb": 400.0, "peak_working_set_mb": 2100.0}
    summary = prof.summary()
    assert summary["process_tree_root_pid"] == 10000
    assert summary["peak_process_tree_ws_mb"] == pytest.approx(9216.0, abs=0.1)
    assert summary["peak_process_tree_private_mb"] == pytest.approx(8600.0, abs=0.1)


def test_r10_parent_watchdog_kills_child_on_memory_breach_and_no_false_success(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Verify parent wait-loop watchdog kills & reaps live slow_block child on <1.50 GB RAM, cleans scoped staging, and emits failed."""
    from PySide6.QtWidgets import QApplication
    import desktop.workers as workers_mod
    import engine.compute.resource_monitor as rm

    ud = tmp_path / "ud_wd"
    out_dir = tmp_path / "exports_wd"
    out_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("SURFACEFORGE_USER_DATA_DIR", str(ud))
    monkeypatch.setenv("SURFACEFORGE_NO_DIALOGS", "1")
    app = QApplication.instance() or QApplication([])
    assert app is not None

    proj = _make_demo_gui_project(tmp_path, tmp_path / "ob_wd.stl", tmp_path / "art_wd.png", out_dir)
    worker = workers_mod.EngineRunWorker(
        proj,
        isolate_process=True,
        inject_fault_mode="slow_block",
        watchdog_interval_s=0.05,
    )
    own_stage = out_dir / f".staging_{worker.run_id}"
    other_stage = out_dir / ".staging_other999"
    own_stage.mkdir(parents=True, exist_ok=True)
    other_stage.mkdir(parents=True, exist_ok=True)

    import subprocess as sp_mod

    spawned: dict[str, object] = {}
    real_popen = sp_mod.Popen

    def _spy_popen(*args, **kwargs):
        p = real_popen(*args, **kwargs)
        spawned["proc"] = p
        return p

    monkeypatch.setattr(workers_mod.subprocess, "Popen", _spy_popen)
    real_check = rm.ResourceBudget.check_memory

    def _mock_check(self, stage: str, mode: str = "final"):
        if str(stage).startswith("parent_watchdog:"):
            raise rm.MemoryBudgetExceededError(f"Simulated parent watchdog breach at '{stage}': 1.20 GB < 1.50 GB")
        return real_check(self, stage, mode=mode)

    monkeypatch.setattr(rm.ResourceBudget, "check_memory", _mock_check)

    worker.start()
    st, payload = _wait_qt_worker(app, worker, timeout_ms=30000)
    assert st == "failed"
    assert "watchdog" in str(payload).lower() or "1.50 gb" in str(payload).lower()
    assert spawned.get("proc") is not None
    assert spawned["proc"].poll() is not None  # type: ignore[union-attr]
    assert not own_stage.exists()
    assert other_stage.is_dir()
    diags = sorted((ud / "diagnostics").glob(f"crash_diagnostic_*_{worker.run_id}.json"))
    assert len(diags) == 1
    ddata = json.loads(diags[0].read_text(encoding="utf-8"))
    assert ddata.get("watchdog_triggered") is True
    assert ddata.get("parent_watchdog", {}).get("triggered") is True


def test_r10_parent_result_reload_preflight_bounds_and_release_memory(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Verify parent result reload preflight blocks on memory exhaustion without false success, and normal run populates reload stats + release frees meshes."""
    from PySide6.QtWidgets import QApplication
    import engine.compute.resource_monitor as rm

    ud = tmp_path / "ud_rel"
    out_dir = tmp_path / "exports_rel"
    monkeypatch.setenv("SURFACEFORGE_USER_DATA_DIR", str(ud))
    monkeypatch.setenv("SURFACEFORGE_NO_DIALOGS", "1")
    monkeypatch.setenv("SURFACEFORGE_ISOLATE_ENGINE_WORKER", "1")
    app = QApplication.instance() or QApplication([])
    assert app is not None

    proj = _make_demo_gui_project(tmp_path, tmp_path / "ob_rel.stl", tmp_path / "art_rel.png", out_dir)
    win = MainWindow(initial_project=proj)
    try:
        # Part A: simulated preflight block during parent_result_reload -> fail closed, no exported_3mf exposed
        real_preflight = rm.ResourceBudget.preflight_check

        def _block_reload(self, stage: str, *, estimated_mb: float = 0.0, mode: str = "final"):
            if stage == "parent_result_reload":
                raise rm.MemoryBudgetExceededError("Simulated low RAM on parent_result_reload")
            return real_preflight(self, stage, estimated_mb=estimated_mb, mode=mode)

        monkeypatch.setattr(rm.ResourceBudget, "preflight_check", _block_reload)
        win._on_run_engine(isolate_override=True)
        assert win._engine_worker is not None
        st_blk, pl_blk = _wait_qt_worker(app, win._engine_worker, timeout_ms=60000)
        assert st_blk == "failed"
        assert "parent_result_reload" in str(pl_blk).lower()
        assert win._last_exported_3mfs == []

        # Part B: normal isolated run -> verifies parent_watchdog + parent_reload_memory telemetry + explicit release
        monkeypatch.setattr(rm.ResourceBudget, "preflight_check", real_preflight)
        win._on_run_engine(isolate_override=True)
        assert win._engine_worker is not None
        st_ok, pl_ok = _wait_qt_worker(app, win._engine_worker, timeout_ms=90000)
        assert st_ok == "ok", f"Isolated run failed unexpectedly: {pl_ok}"
        assert isinstance(pl_ok, dict)
        sp = dict(pl_ok.get("stage_profile") or {})
        assert isinstance(sp.get("parent_watchdog"), dict)
        assert int(sp["parent_watchdog"].get("samples", 0)) >= 1
        assert sp["parent_watchdog"].get("triggered") is False
        prm = dict(sp.get("parent_reload_memory") or {})
        assert float(prm.get("estimated_reload_mb", 0.0)) > 0.0
        assert isinstance(prm.get("pre_reload_tree_mb"), dict)
        assert isinstance(prm.get("post_reload_tree_mb"), dict)
        assert len(win.viewport3d._final_meshes) > 0

        rel_info = win.release_final_result_memory()
        assert len(win.viewport3d._final_meshes) == 0
        assert win.viewport3d._cpu_final_mesh is None
        assert win._last_nd_result is None
        assert isinstance(rel_info.get("process_tree_mb"), dict)
    finally:
        win.close()


def test_r10_supervisor_exception_reaps_child_and_scoped_staging_cleanup(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Verify a supervisor exception while slow_block child runs terminates/reaps the child and deletes only this run's .staging dir."""
    from PySide6.QtWidgets import QApplication
    import desktop.workers as workers_mod
    import subprocess as sp_mod

    ud = tmp_path / "ud_sup"
    out_dir = tmp_path / "exports_sup"
    out_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("SURFACEFORGE_USER_DATA_DIR", str(ud))
    monkeypatch.setenv("SURFACEFORGE_NO_DIALOGS", "1")
    app = QApplication.instance() or QApplication([])
    assert app is not None

    proj = _make_demo_gui_project(tmp_path, tmp_path / "ob_sup.stl", tmp_path / "art_sup.png", out_dir)
    worker = workers_mod.EngineRunWorker(
        proj,
        isolate_process=True,
        inject_fault_mode="slow_block",
        watchdog_interval_s=0.05,
    )
    own_stage = out_dir / f".staging_{worker.run_id}"
    other_stage = out_dir / ".staging_otherjob999"
    own_stage.mkdir(parents=True, exist_ok=True)
    other_stage.mkdir(parents=True, exist_ok=True)

    spawned: dict[str, object] = {}
    real_popen = sp_mod.Popen

    def _spy_popen(*args, **kwargs):
        p = real_popen(*args, **kwargs)
        spawned["proc"] = p
        return p

    monkeypatch.setattr(workers_mod.subprocess, "Popen", _spy_popen)

    def _boom_on_watchdog(self, stage: str, mode: str = "final"):
        if str(stage).startswith("parent_watchdog:"):
            raise RuntimeError("Injected supervisor error while child active")
        return {"stage": stage, "working_set_mb": 100.0, "private_mb": 100.0, "tree_working_set_mb": 100.0, "tree_private_mb": 100.0, "available_gb": 10.0}

    monkeypatch.setattr(workers_mod.ResourceBudget, "check_memory", _boom_on_watchdog)

    worker.start()
    st, payload = _wait_qt_worker(app, worker, timeout_ms=30000)
    assert st == "failed"
    assert "injected supervisor error" in str(payload).lower()
    assert spawned.get("proc") is not None
    assert spawned["proc"].poll() is not None  # type: ignore[union-attr]
    assert not own_stage.exists()
    assert other_stage.is_dir()
