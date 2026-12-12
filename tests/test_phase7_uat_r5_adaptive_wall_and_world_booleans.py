"""P7-UAT-R5 verification tests: non-cancelling signed volume audit, world-space exact booleans,
adaptive local wall repair on adversarial steep thin walls, multi-region final check & UI diagnostics.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("SURFACEFORGE_NO_DIALOGS", "1")

import manifold3d as m3d
import numpy as np
from PIL import Image, ImageDraw
import pytest
import trimesh

from desktop.project_io import StudioProject
from engine.geometry.nondestructive_engine import (
    DecorRegionSpec,
    PaintableSurfaceMask,
    ProtectedGeometryMask,
    apply_nondestructive_multi_region_painting,
    apply_nondestructive_region_painting,
    export_nondestructive_integral_3mf,
    verify_nondestructive_complementary,
    verify_3mf_roundtrip_against_cad,
)
from engine.geometry.universal_fixtures import (
    make_adversarial_steep_thin_wall_fixture,
    make_oblique_curved_multiface_fixture,
)
from engine.optics.multifilament import default_vice_city_8_palette


def _test_artwork(size: tuple[int, int] = (96, 96)) -> Image.Image:
    im = Image.new("RGB", size, (35, 95, 225))
    drw = ImageDraw.Draw(im)
    drw.rectangle([0, size[1] // 2, size[0], size[1]], fill=(235, 65, 130))
    drw.ellipse([size[0] // 4, size[1] // 4, 3 * size[0] // 4, 3 * size[1] // 4], fill=(245, 210, 40))
    return im


def test_r5_invalid_negative_excess_never_cancels_missing() -> None:
    """An invalid negative difference constituent must NEVER cancel a positive difference term."""
    class _FakeOrig:
        def is_empty(self) -> bool:
            return False

        def volume(self) -> float:
            return 4000.0

        def status(self):
            return m3d.Error.NoError

        def __sub__(self, other):
            return _FakeCore(0.069030)

        def __xor__(self, other):
            return m3d.Manifold()

    class _FakeCore:
        def __init__(self, vol: float) -> None:
            self._vol = vol

        def is_empty(self) -> bool:
            return False

        def volume(self) -> float:
            return self._vol

        def status(self):
            return m3d.Error.NoError

        def __sub__(self, other):
            # union - orig -> -0.012540 (reproducing UAT-R5 bug!)
            return _FakeCore(-0.012540)

        def __add__(self, other):
            return self

        def __xor__(self, other):
            return m3d.Manifold()

    orig_mf = _FakeOrig()
    fake_core = _FakeCore(3999.94351)
    # Bypass trimesh conversion inside verify_nondestructive_complementary by patching manifold_to_trimesh on fake
    import engine.geometry.nondestructive_engine as nde

    orig_m2t = nde.manifold_to_trimesh
    try:
        nde.manifold_to_trimesh = lambda mf: trimesh.creation.box((20, 20, 10)) if isinstance(mf, (_FakeOrig, _FakeCore)) else orig_m2t(mf)
        audit = verify_nondestructive_complementary(orig_mf, fake_core, {})  # type: ignore[arg-type]
    finally:
        nde.manifold_to_trimesh = orig_m2t

    assert audit["gate_passed"] is False
    assert audit["symmetric_diff_valid"] is False
    assert audit["symmetric_diff_status"] == "INVALID_SIGNED_VOLUME_CONSTITUENT"
    assert audit["symmetric_diff_mm3"] is None
    assert audit["raw_missing_from_orig_mm3"] == pytest.approx(0.069030)
    assert audit["raw_excess_outside_orig_mm3"] == pytest.approx(-0.012540)
    assert any("INVALID" in f for f in audit["gate_failures"])


def test_r5_world_space_booleans_eliminate_affine_roundtrip_slivers() -> None:
    """World-space booleans preserve exact untouched CAD coordinates with zero affine roundtrip slivers."""
    fx = make_oblique_curved_multiface_fixture()
    mesh: trimesh.Trimesh = fx["mesh"]  # type: ignore[assignment]
    front_dir: np.ndarray = fx["front_dir"]  # type: ignore[assignment]
    sel = [int(i) for i in range(len(mesh.faces)) if float(np.dot(mesh.face_normals[i], front_dir)) > 0.35]

    res = apply_nondestructive_region_painting(
        mesh,
        _test_artwork(),
        default_vice_city_8_palette()[:4],
        paint_mask=PaintableSurfaceMask(selected_face_ids=sel, projection_mode="auto", resolution_mm_per_px=2.5),
        protected_mask=ProtectedGeometryMask(min_structural_wall_mm=1.60),
        layer_height_mm=0.12,
        max_top_layers=4,
        selective_dither_de=0.0,
    )
    ca = res.collision_audit
    assert res.gate_passed is True
    assert ca["symmetric_diff_valid"] is True
    assert ca["symmetric_diff_status"] == "VALID"
    assert 0.0 <= float(ca["symmetric_diff_mm3"]) <= 1e-3
    assert float(ca["max_core_material_overlap_mm3"]) <= 1e-4


def test_r5_adversarial_steep_thin_wall_adaptive_local_repair(tmp_path: Path) -> None:
    """Adversarial curved shell with abrupt inner rib step must converge to 0 residual wall violations
    while preserving unchanged 1.60 mm / 0.01 mm3 / 0.001 mm3 thresholds and original CAD bbox."""
    fx = make_adversarial_steep_thin_wall_fixture()
    mesh: trimesh.Trimesh = fx["mesh"]  # type: ignore[assignment]
    sel: list[int] = fx["selected_faces"]  # type: ignore[assignment]
    fils = default_vice_city_8_palette()[:4]

    res = apply_nondestructive_region_painting(
        mesh,
        _test_artwork(),
        fils,
        paint_mask=PaintableSurfaceMask(selected_face_ids=sel, projection_mode="auto", resolution_mm_per_px=2.4),
        protected_mask=ProtectedGeometryMask(min_structural_wall_mm=1.60),
        layer_height_mm=0.12,
        max_top_layers=6,
        selective_dither_de=0.0,
    )
    assert res.gate_passed is True, f"Adversarial fixture failed gate: {res.gate_failures}"
    assert res.collision_audit["symmetric_diff_valid"] is True
    assert 0.0 <= float(res.collision_audit["symmetric_diff_mm3"]) <= 0.01
    rw = res.thickness_audit["residual_core_wall"]
    assert int(rw["violations"]) == 0
    assert float(rw["min_residual_perp_wall_mm"]) >= 1.55
    awr = res.thickness_audit["adaptive_wall_repair"]
    assert awr["final_violations"] == 0
    assert awr["coverage_loss_pct"] >= 0.0

    # Verify integral 3MF export & roundtrip at original CAD extents
    exp_info = export_nondestructive_integral_3mf(res, fils, tmp_path / "integral_out", physical_slots=[1, 2, 3, 4])
    rt = verify_3mf_roundtrip_against_cad(
        exp_info["exported_paths"][0],
        res.original_manifold,
    )
    assert rt["roundtrip_passed"] is True
    assert float(exp_info["reloaded_bbox_error_mm"]) <= 1e-3


def test_r5_multi_region_final_core_wall_audit() -> None:
    """Final merged Core across multiple regions must pass residual wall check on every earlier region."""
    fx = make_oblique_curved_multiface_fixture()
    mesh: trimesh.Trimesh = fx["mesh"]  # type: ignore[assignment]
    front_dir: np.ndarray = fx["front_dir"]  # type: ignore[assignment]
    sel_all = [int(i) for i in range(len(mesh.faces)) if float(np.dot(mesh.face_normals[i], front_dir)) > 0.35]
    centers = mesh.triangles_center[sel_all]
    med_x = float(np.median(centers[:, 0]))
    reg1_f = [fid for fid, c in zip(sel_all, centers) if float(c[0]) <= med_x]
    reg2_f = [fid for fid, c in zip(sel_all, centers) if float(c[0]) > med_x]
    assert len(reg1_f) > 10 and len(reg2_f) > 10

    res = apply_nondestructive_multi_region_painting(
        mesh,
        [
            DecorRegionSpec(name="Left", face_ids=reg1_f, image=_test_artwork(), priority=2),
            DecorRegionSpec(name="Right", face_ids=reg2_f, image=_test_artwork(), priority=1),
        ],
        default_vice_city_8_palette()[:4],
        protected_mask=ProtectedGeometryMask(min_structural_wall_mm=1.60),
        layer_height_mm=0.12,
        max_top_layers=4,
        selective_dither_de=0.0,
        resolution_mm_per_px=2.5,
        compute_backend="cpu_numpy",
    )
    assert res.gate_passed is True
    assert res.collision_audit["symmetric_diff_valid"] is True


def test_r5_ui_failed_diagnostic_preserves_selection_highlights_and_saves_local(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Failed geometry gate must keep mesh & selections intact, render problem markers, and save local diagnostics."""
    monkeypatch.setenv("SURFACEFORGE_USER_DATA_DIR", str(tmp_path / "user_data"))
    from PySide6.QtWidgets import QApplication
    from desktop.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    stl_p = tmp_path / "panel.stl"
    m = trimesh.creation.box(extents=(60.0, 40.0, 10.0))
    m.export(stl_p)

    proj = StudioProject()
    proj.model_path = str(stl_p)
    win = MainWindow(initial_project=proj)
    try:
        win._load_mesh_into_studio(stl_p, check_invalidation=False, sync=True)
        app.processEvents()
        reg = win._ensure_active_region()
        reg.face_ids = [0, 1, 2, 3]
        orig_mesh = win._loaded_mesh

        diag = {
            "failures": ["Residual Core wall check failed at 2/100 carved cells (min=1.310 mm < 1.550 mm)."],
            "collision_audit": {"symmetric_diff_valid": True, "symmetric_diff_mm3": 0.0002},
            "thickness_audit": {"min_structural_wall_mm": 1.60},
            "adaptive_wall_repair": {"initial_violations": 2, "final_violations": 2},
            "reduced_cells_world_xyz": [[1.0, 2.0, 5.0]],
            "excluded_cells_world_xyz": [[3.0, 4.0, 5.0]],
            "failed_cells_world_xyz": [[-1.0, -2.0, 5.0]],
        }
        win._on_engine_failed_diagnostic(diag)
        app.processEvents()

        # Selection, mesh, and problem markers remain populated
        assert win._loaded_mesh is orig_mesh
        assert win.project.decor_regions[0].face_ids == [0, 1, 2, 3]
        assert win.viewport3d._problem_reduced_pts is not None
        assert win.viewport3d._problem_bad_pts is not None
        assert "FALLITO" in win.txt_report.toPlainText()

        saved = win.save_last_diagnostic_report(tmp_path / "diag_out")
        assert saved is not None and saved.is_file()
        loaded_diag = json.loads(saved.read_text(encoding="utf-8"))
        assert loaded_diag["failures"] == diag["failures"]
    finally:
        win.close()
        app.processEvents()


def test_r5_3mf_roundtrip_perturbed_vertex_still_fails(tmp_path: Path) -> None:
    """Verify the exact-match fast-path never hides real vertex deviations across 3MF reload."""
    from engine.export.threemf import MaterialSpec, export_multimaterial_3mf
    from engine.geometry.nondestructive_engine import _reload_3mf_manifolds_and_verify, manifold_to_trimesh

    box_mf = m3d.Manifold.cube([20.0, 20.0, 10.0], center=True)
    tm_pert = manifold_to_trimesh(box_mf).copy()
    tm_pert.vertices[0, 2] += 0.05  # Real +0.05 mm deviation
    p_3mf = export_multimaterial_3mf(
        [("StructuralCore_F0", tm_pert, MaterialSpec("Core", (24, 24, 26), 1))],
        tmp_path / "perturbed.3mf",
        bed_center_xy=(0.0, 0.0),
    )
    summary, _, _, _, _ = _reload_3mf_manifolds_and_verify(
        p_3mf,
        box_mf,
        expected_part_manifolds={"StructuralCore_F0": (box_mf, 1)},
    )
    assert summary["roundtrip_passed"] is False
    assert float(summary["symmetric_diff_mm3"]) > 0.01
