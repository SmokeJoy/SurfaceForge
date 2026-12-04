"""Phase 7 UAT-R9 regressions: shape-equiv phantom audit, explicit grid cap,
numerical uncertainty provenance, cooperative vs isolated native cancellation, and build SHA exposure.
"""

from __future__ import annotations

import os
from pathlib import Path
import time

import manifold3d as m3d
import numpy as np
from PIL import Image
import pytest

from desktop.build_info import get_build_metadata
from desktop.main_window import MainWindow
from engine.compute.cancellable_runner import IsolatedCancellableTask
from engine.geometry import nondestructive_engine as nde
from engine.geometry.nondestructive_engine import (
    DecorRegionSpec,
    ProtectedGeometryMask,
    apply_nondestructive_multi_region_painting,
    export_nondestructive_integral_3mf,
    manifold_to_trimesh,
)
from engine.geometry.surface_selection import compute_adaptive_grid_for_region
from engine.optics.multifilament import default_vice_city_8_palette
from tests.test_phase7_uat_r8_tiled_streaming_and_palette import (
    _asymmetric_marker_artwork,
    _oblique_curved_plate_with_clip,
)


def _cooperative_cancel_target(mesh, regs, fils, *, cancel_cb=None):
    return apply_nondestructive_multi_region_painting(
        mesh,
        regs,
        fils,
        protected_mask=ProtectedGeometryMask(min_structural_wall_mm=1.60),
        matching_mode="smart_hybrid",
        layer_height_mm=0.12,
        max_top_layers=4,
        resolution_mm_per_px=1.0,
        tile_size_cells=12,
        compute_backend="cpu_numpy",
        cancel_cb=cancel_cb,
    )


def _native_blocked_boolean_target(n_steps: int = 8, *, cancel_cb=None):
    """Simulate a long blocking C++ manifold3d operation without intermediate cancel polling."""
    _ = cancel_cb
    a = m3d.Manifold.sphere(14.0, 96)
    b = m3d.Manifold.sphere(14.0, 96).translate([6.0, 0.0, 0.0])
    cur = a
    for k in range(max(1, int(n_steps))):
        cur = (cur + b.translate([0.05 * k, 0.0, 0.0])) - a.translate([0.0, 12.0, 0.0])
    return float(cur.volume())


def test_r9_phantom_cleanup_rejects_equal_volume_shape_shift() -> None:
    """Equal-volume geometric equivalence check MUST reject subtractions that change shape even when volume delta <= 1e-4."""
    cube_a = m3d.Manifold.cube([4.0, 4.0, 4.0], center=True)
    # Shift along X by 0.5 mm: identical volume (64 mm^3) but totally different shape & bbox
    cube_shifted = cube_a.translate([0.5, 0.0, 0.0])
    ok_shift, sd_s, bb_s, reason_s = nde._verify_manifold_geometric_equivalence(cube_a, cube_shifted)
    assert ok_shift is False
    assert bb_s >= 0.49
    assert "bbox_disp_exceeded" in reason_s

    # Identical volume & exact same bbox, but rotated/permuted wedge interior shift > 1e-4 mm^3
    shell_a = m3d.Manifold.cube([6.0, 6.0, 6.0], center=True) - m3d.Manifold.cube([2.0, 2.0, 2.0], center=True).translate([-1.0, 0.0, 0.0])
    shell_b = m3d.Manifold.cube([6.0, 6.0, 6.0], center=True) - m3d.Manifold.cube([2.0, 2.0, 2.0], center=True).translate([1.0, 0.0, 0.0])
    ok_hole, sd_h, bb_h, reason_h = nde._verify_manifold_geometric_equivalence(shell_a, shell_b)
    assert abs(float(shell_a.volume()) - float(shell_b.volume())) <= 1e-6
    assert bb_h == 0.0
    assert ok_hole is False
    assert sd_h > 1.0
    assert "sym_diff_exceeded" in reason_h

    # Genuine identical manifold must pass
    ok_same, sd_same, bb_same, reason_same = nde._verify_manifold_geometric_equivalence(cube_a, cube_a)
    assert ok_same is True and sd_same == 0.0 and bb_same == 0.0 and reason_same == "ok"


def test_r9_explicit_max_grid_cells_honored_without_silent_raise() -> None:
    """Explicit integer max_grid_cells MUST be honored even when allow_tiled_streaming=True."""
    g_explicit = compute_adaptive_grid_for_region(
        390.0,
        260.0,
        resolution_mm_per_px=1.5,
        max_grid_cells=16384,
        ram_budget_mb=4096,
        tile_size_cells=64,
        allow_tiled_streaming=True,
    )
    assert int(g_explicit["cell_count"]) <= 16384
    assert g_explicit["clamped_by_budget"] is True
    assert g_explicit["clamp_reason"] == "max_grid_cells_cap"
    assert g_explicit["requested_max_grid_cells"] == 16384
    assert g_explicit["effective_max_grid_cells"] == 16384

    # Default None with allow_tiled_streaming=True allows > 16,384 up to 262,144 cells
    g_default = compute_adaptive_grid_for_region(
        390.0,
        260.0,
        resolution_mm_per_px=1.5,
        max_grid_cells=None,
        ram_budget_mb=4096,
        tile_size_cells=64,
        allow_tiled_streaming=True,
    )
    assert int(g_default["cell_count"]) > 40000
    assert g_default["clamped_by_budget"] is False
    assert g_default["clamp_reason"] == "none"
    assert g_default["requested_max_grid_cells"] is None
    assert g_default["effective_max_grid_cells"] == 262144


def test_r9_dual_3mf_audit_reports_numerical_uncertainty_and_preserves_fail_closed(tmp_path: Path) -> None:
    """Dual reload audit executes once, reports numerical_uncertainty + raw/resolved fields,
    and populates stage_timings_s & honest partitioning_mode in engine outputs.
    """
    mesh, orig_mf, fids = _oblique_curved_plate_with_clip()
    fils = default_vice_city_8_palette()[:5]
    img = _asymmetric_marker_artwork((64, 64))
    reg = DecorRegionSpec(name="ObliqueU9", face_ids=fids, image=img, projection_mode="planar_local")
    cp_file = tmp_path / "r9_checkpoint.json"

    res = apply_nondestructive_multi_region_painting(
        mesh,
        [reg],
        fils,
        protected_mask=ProtectedGeometryMask(min_structural_wall_mm=1.60),
        matching_mode="smart_hybrid",
        layer_height_mm=0.12,
        max_top_layers=4,
        resolution_mm_per_px=1.0,
        tile_size_cells=12,
        orig_manifold=orig_mf,
        compute_backend="cpu_numpy",
        checkpoint_path=cp_file,
        max_runtime_s=300.0,
    )
    assert res.gate_passed is True
    assert cp_file.is_file()
    assert res.region_audit[0]["partitioning_mode"] == "tiled_partitioning_global_pocket"
    timings = res.collision_audit.get("stage_timings_s")
    assert isinstance(timings, dict)
    assert float(timings["total_solve"]) > 0.0
    for required_stage in ("parameterize_and_raycast", "optical_matching", "global_pocket_carve_and_wall_repair"):
        assert required_stage in timings

    exp = export_nondestructive_integral_3mf(res, fils, tmp_path / "exports")
    mod = exp["modules"][0]
    rt_part = mod["roundtrip"]
    rt_cad = mod["roundtrip_vs_cad"]
    assert rt_part["roundtrip_passed"] is True
    assert rt_cad["roundtrip_passed"] is True
    assert "numerical_uncertainty" in rt_cad
    unc = rt_cad["numerical_uncertainty"]
    assert int(unc["provenance_matched_parts_count"]) == int(rt_cad["reloaded_parts"])
    assert float(unc["max_vertex_disp_mm"]) <= 1e-7
    assert "provenance_volume_uncertainty_upper_bound_mm3" in unc
    assert "provenance_note" in unc and "B-Rep" in unc["provenance_note"]


def test_r9_cooperative_vs_isolated_process_cancellation_long_boolean(tmp_path: Path) -> None:
    """Test both genuine cooperative cancellation across tiles and isolated process termination
    during a blocked native C++ manifold3d operation (never conflating the two modes).
    """
    mesh, _orig_mf, fids = _oblique_curved_plate_with_clip()
    fils = default_vice_city_8_palette()[:5]
    img = _asymmetric_marker_artwork((64, 64))
    reg = DecorRegionSpec(name="CancelTest", face_ids=fids, image=img, projection_mode="planar_local")

    # 1) Cooperative cancellation triggered right inside tiled partitioning across blocks
    cancel_state = {"stop": False, "seen_tile_progress": False}

    def _on_prog(_pct: int, msg: str) -> None:
        if "Partizione tiled" in msg or "blocchi" in msg:
            cancel_state["seen_tile_progress"] = True
            cancel_state["stop"] = True

    with pytest.raises(RuntimeError, match=r"annullat[oa] cooperativamente"):
        apply_nondestructive_multi_region_painting(
            mesh,
            [reg],
            fils,
            protected_mask=ProtectedGeometryMask(min_structural_wall_mm=1.60),
            matching_mode="smart_hybrid",
            layer_height_mm=0.12,
            max_top_layers=4,
            resolution_mm_per_px=1.0,
            tile_size_cells=12,
            compute_backend="cpu_numpy",
            progress_cb=_on_prog,
            cancel_cb=lambda: bool(cancel_state["stop"]),
        )
    assert cancel_state["seen_tile_progress"] is True

    # 2) Isolated spawned process cancellation while blocked inside native C++ manifold3d
    staging_dummy = tmp_path / ".staging_native_cancel"
    staging_dummy.mkdir(parents=True, exist_ok=True)
    (staging_dummy / "partial.tmp").write_text("incomplete", encoding="utf-8")

    task = IsolatedCancellableTask(
        _native_blocked_boolean_target,
        args=(250,),
        staging_dir=staging_dummy,
        cooperative_grace_s=0.15,
    )
    task.start()
    time.sleep(0.1)
    cancel_res = task.cancel_and_wait(terminate_timeout_s=3.0)
    assert cancel_res.status == "cancelled"
    assert cancel_res.cancellation_mode == "isolated_process_terminated"
    assert cancel_res.elapsed_s < 8.0
    assert not staging_dummy.exists()


def test_r9_build_metadata_exposed_in_studio_version_and_window() -> None:
    """Build SHA metadata must be populated and visible in MainWindow title."""
    from PySide6.QtWidgets import QApplication

    meta = get_build_metadata()
    assert meta["core_version"]
    assert meta["build_sha"] and meta["build_sha"] != "unknown"
    assert meta["source"] in {"git_head", "embedded_build_meta"}

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    os.environ.setdefault("SURFACEFORGE_NO_DIALOGS", "1")
    app = QApplication.instance() or QApplication([])
    assert app is not None
    win = MainWindow()
    try:
        title = win.windowTitle()
        assert meta["core_version"] in title
        assert f"build {meta['build_sha']}" in title
    finally:
        win.close()


def test_r9_build_metadata_parses_utf8_bom_meta_json(tmp_path: Path, monkeypatch) -> None:
    """get_build_metadata() MUST parse embedded _build_meta.json even when encoded with a UTF-8 BOM."""
    import json
    from desktop import build_info

    meta_file = tmp_path / "desktop" / "_build_meta.json"
    meta_file.parent.mkdir(parents=True, exist_ok=True)
    payload = {"build_sha": "abc1234", "build_sha_full": "abc1234deadbeef", "build_timestamp_utc": "2026-12-04T12:00:00Z"}
    meta_file.write_bytes(b"\xef\xbb\xbf" + json.dumps(payload).encode("utf-8"))

    monkeypatch.setattr(build_info, "resolve_resource_path", lambda rel: tmp_path / rel)
    build_info.get_build_metadata.cache_clear()
    try:
        parsed = build_info.get_build_metadata()
        assert parsed["source"] == "embedded_build_meta"
        assert parsed["build_sha"] == "abc1234"
        assert parsed["build_sha_full"] == "abc1234deadbeef"
    finally:
        build_info.get_build_metadata.cache_clear()


def test_r9_multiregion_adjacent_wall_repair_passes_p0_without_relaxation(tmp_path: Path) -> None:
    """Adjacent multi-region carving on oblique multiface fixture must pass P0 Final multi-region core check without relaxing limits."""
    from engine.geometry.surface_selection import grow_contiguous_patch
    from engine.geometry.universal_fixtures import make_oblique_curved_multiface_fixture

    fix = make_oblique_curved_multiface_fixture()
    mesh = fix["mesh"]
    seed_front = int(fix["front_seed_face"])
    seed_side = int(fix["side_seed_face"])
    patch_front = grow_contiguous_patch(mesh, seed_front, angle_threshold_deg=40.0)
    patch_side = [f for f in grow_contiguous_patch(mesh, seed_side, angle_threshold_deg=30.0) if f not in set(patch_front)]
    if not patch_side:
        patch_side = [seed_side]

    art1 = np.full((64, 64, 3), [35, 195, 225], dtype=np.uint8)
    art1[16:48, 16:48] = [245, 200, 45]
    art2 = np.full((64, 64, 3), [220, 60, 70], dtype=np.uint8)
    art2[16:48, 16:48] = [240, 240, 235]

    regs = [
        DecorRegionSpec(name="Regione_2", face_ids=patch_side, image=Image.fromarray(art2), priority=2),
        DecorRegionSpec(name="Regione_1", face_ids=patch_front, image=Image.fromarray(art1), priority=1),
    ]
    fils = default_vice_city_8_palette()
    res = apply_nondestructive_multi_region_painting(
        mesh,
        regs,
        fils,
        protected_mask=ProtectedGeometryMask(min_structural_wall_mm=1.60),
        matching_mode="smart_hybrid",
        layer_height_mm=0.12,
        max_top_layers=6,
        resolution_mm_per_px=2.5,
        compute_backend="cpu_numpy",
    )
    assert res.gate_passed is True
    assert bool(res.unselected_faces_intact) is True
    ex = export_nondestructive_integral_3mf(res, fils, tmp_path / "exports")
    mod = ex["modules"][0]
    assert Path(mod["threemf_path"]).is_file()
    assert bool(mod["roundtrip"]["roundtrip_passed"]) is True
    assert bool(mod["roundtrip_vs_cad"]["roundtrip_passed"]) is True
