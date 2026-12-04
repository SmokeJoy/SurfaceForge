"""P7-UAT-R7 tests: fail-closed AppData isolation (pytest & smoke CLI) and
3MF reload pairwise overlap geometric equivalence audit.
"""

from __future__ import annotations

import os
from pathlib import Path
from unittest import mock

os.environ.setdefault("SURFACEFORGE_NO_DIALOGS", "1")

import manifold3d as m3d
import pytest

import engine.geometry.nondestructive_engine as nde
from desktop.app import _resolve_smoke_isolated_user_data_dir
from desktop.runtime_paths import get_host_default_user_data_dir, get_user_data_dir
from engine.export.threemf import MaterialSpec, export_multimaterial_3mf
from engine.geometry.nondestructive_engine import (
    _reload_3mf_manifolds_and_verify,
    _verify_manifold_geometric_equivalence,
)


def test_r7_pytest_guard_blocks_real_appdata_without_override(monkeypatch: pytest.MonkeyPatch) -> None:
    """Running get_user_data_dir() under pytest without SURFACEFORGE_USER_DATA_DIR MUST fail closed."""
    host_dir = get_host_default_user_data_dir()
    assert str(host_dir).strip() != ""
    monkeypatch.delenv("SURFACEFORGE_USER_DATA_DIR", raising=False)
    monkeypatch.delenv("SURFACEFORGE_ALLOW_REAL_APPDATA_IN_TESTS", raising=False)
    with pytest.raises(RuntimeError, match="SURFACEFORGE_USER_DATA_DIR"):
        get_user_data_dir()


def test_r7_smoke_cli_auto_isolates_user_data_dir(tmp_path: Path) -> None:
    """Smoke modes must auto-isolate SURFACEFORGE_USER_DATA_DIR into <smoke_dir>/_smoke_userdata."""
    smoke_dir = tmp_path / "smoke_out"
    assert (
        _resolve_smoke_isolated_user_data_dir(["--uat-r3-smoke-dir", str(smoke_dir)], env={})
        == str(smoke_dir / "_smoke_userdata")
    )
    assert (
        _resolve_smoke_isolated_user_data_dir(["--beta-smoke-dir", str(smoke_dir)], env={})
        == str(smoke_dir / "_smoke_userdata")
    )
    assert (
        _resolve_smoke_isolated_user_data_dir(["--universal-smoke-dir", str(smoke_dir)], env={})
        == str(smoke_dir / "_smoke_userdata")
    )
    assert (
        _resolve_smoke_isolated_user_data_dir([], env={"SURFACEFORGE_UAT_R3_SMOKE_DIR": str(smoke_dir)})
        == str(smoke_dir / "_smoke_userdata")
    )
    # Explicit SURFACEFORGE_USER_DATA_DIR override is preserved (helper returns None)
    assert (
        _resolve_smoke_isolated_user_data_dir(
            ["--uat-r3-smoke-dir", str(smoke_dir)],
            env={"SURFACEFORGE_USER_DATA_DIR": str(tmp_path / "custom")},
        )
        is None
    )
    # Normal app startup without smoke flags does not alter user data dir
    assert _resolve_smoke_isolated_user_data_dir([], env={}) is None


def test_r7_compensating_geometry_change_equal_volume_rejected() -> None:
    """Compensating +dV/-dV shift with identical bbox and identical volume MUST be rejected."""
    outer = m3d.Manifold.cube([10.0, 10.0, 10.0], center=False)
    cav_a = m3d.Manifold.cube([2.0, 2.0, 2.0], center=False).translate([2.0, 4.0, 4.0])
    cav_b = m3d.Manifold.cube([2.0, 2.0, 2.0], center=False).translate([6.0, 4.0, 4.0])
    frame_a = outer - cav_a
    frame_b = outer - cav_b
    assert abs(float(frame_a.volume()) - float(frame_b.volume())) <= 1e-9

    ok_same, sd_same, bb_same, reason_same = _verify_manifold_geometric_equivalence(frame_a, frame_a)
    assert ok_same is True
    assert sd_same == 0.0
    assert bb_same == 0.0
    assert reason_same == "ok"

    ok_diff, sd_diff, bb_diff, reason_diff = _verify_manifold_geometric_equivalence(frame_a, frame_b)
    assert ok_diff is False
    assert bb_diff <= 1e-9  # Same outer bbox!
    assert sd_diff >= 15.9  # 8 + 8 mm3 compensating displacement
    assert reason_diff.startswith("sym_diff_exceeded")


def test_r7_reload_overlap_no_optimistic_min_and_reports_raw_vs_resolved(tmp_path: Path) -> None:
    """Unresolved overlap (>0.001 mm3) fails closed, avoids optimistic min(iv, ivs),
    rejects equal-volume simplify spoofs, and logs raw vs resolved audit evidence.
    """
    b1 = m3d.Manifold.cube([10.0, 10.0, 10.0], center=False)
    # Real overlap of 0.02 * 10 * 10 = 2.0 mm3 (> 0.001 mm3)
    b2 = m3d.Manifold.cube([2.0, 10.0, 10.0], center=False).translate([9.98, 0.0, 0.0])
    union_mf = b1 + b2
    p3 = tmp_path / "overlapping_parts.3mf"
    export_multimaterial_3mf(
        [
            ("StructuralCore_F0", nde.manifold_to_trimesh(b1), MaterialSpec("Core", (20, 20, 20), 1)),
            ("Decor_F1", nde.manifold_to_trimesh(b2), MaterialSpec("Top", (240, 240, 240), 2)),
        ],
        p3,
    )

    # 1. Genuine unresolved overlap -> FAIL with explicit audit record
    summary, _, _, _, _ = _reload_3mf_manifolds_and_verify(p3, union_mf, compare_in_bed_frame=True)
    assert summary["roundtrip_passed"] is False
    assert summary["pairwise_overlaps_valid"] is False
    assert summary["max_pairwise_overlap_mm3"] is None
    assert summary["ambiguous_overlap_pairs_count"] == 1
    assert summary["resolved_overlap_pairs_count"] == 0
    assert summary["unresolved_overlap_pairs_count"] == 1
    audit = summary["pairwise_overlap_audit"]
    assert len(audit) == 1
    assert audit[0]["resolution_method"] == "unresolved"
    assert audit[0]["resolved_clean"] is False
    assert float(audit[0]["raw_overlap_mm3"]) > 1.9
    assert float(audit[0]["resolved_overlap_mm3"]) == pytest.approx(float(audit[0]["raw_overlap_mm3"]), rel=1e-9)

    # 2. Adversarial spoof: simplify() preserves bbox & volume via internal cavity shift to dodge overlap
    orig_t2m = nde.trimesh_to_manifold
    orig_batch = m3d.Manifold.batch_boolean

    # Specifically construct two exact-equal-volume cubes with swapped interior voids for part 0
    voided_p3 = tmp_path / "voided_parts.3mf"
    core_void_a = m3d.Manifold.cube([10.0, 10.0, 10.0], center=False) - m3d.Manifold.cube(
        [1.0, 2.0, 2.0], center=False
    ).translate([8.0, 4.0, 4.0])
    # Overlap region [9.5..10, 4..6, 4..6] vs void shifted so simplify returns core_void_shifted (same vol & bbox!)
    core_void_shifted = m3d.Manifold.cube([10.0, 10.0, 10.0], center=False) - m3d.Manifold.cube(
        [1.0, 2.0, 2.0], center=False
    ).translate([2.0, 4.0, 4.0])
    dec_part = m3d.Manifold.cube([2.0, 10.0, 10.0], center=False).translate([9.98, 0.0, 0.0])
    export_multimaterial_3mf(
        [
            ("StructuralCore_F0", nde.manifold_to_trimesh(core_void_a), MaterialSpec("Core", (20, 20, 20), 1)),
            ("Decor_F1", nde.manifold_to_trimesh(dec_part), MaterialSpec("Top", (240, 240, 240), 2)),
        ],
        voided_p3,
    )

    counter = {"n": 0}

    class _SpoofProxy:
        def __init__(self, inner: m3d.Manifold, idx: int) -> None:
            self._inner = inner
            self._idx = idx

        def __getattr__(self, name: str):
            return getattr(self._inner, name)

        def __xor__(self, other):
            rhs = other._inner if isinstance(other, _SpoofProxy) else other
            return self._inner ^ rhs

        def __sub__(self, other):
            rhs = other._inner if isinstance(other, _SpoofProxy) else other
            return self._inner - rhs

        def simplify(self, tol: float = 0.0):
            if self._idx == 0:
                return core_void_shifted
            # Keep dec_part simplified, shifted clear of voided core wouldn't change anyway; overlap > 0.001 persists
            return self._inner.simplify(tol)

    def _spy_t2m(g, allow_repair=False):
        idx = counter["n"]
        counter["n"] += 1
        return _SpoofProxy(orig_t2m(g, allow_repair=allow_repair), idx)

    def _unwrap_batch(lst, op):
        return orig_batch([x._inner if isinstance(x, _SpoofProxy) else x for x in lst], op)

    with (
        mock.patch.object(nde, "trimesh_to_manifold", _spy_t2m),
        mock.patch.object(nde.m3d.Manifold, "batch_boolean", staticmethod(_unwrap_batch)),
    ):
        spoof_summary, _, _, _, _ = _reload_3mf_manifolds_and_verify(
            voided_p3, core_void_a + dec_part, compare_in_bed_frame=True
        )

    assert spoof_summary["roundtrip_passed"] is False
    assert spoof_summary["pairwise_overlaps_valid"] is False
    assert spoof_summary["unresolved_overlap_pairs_count"] == 1
    assert spoof_summary["resolved_overlap_pairs_count"] == 0
    assert spoof_summary["pairwise_overlap_audit"][0]["simp_equiv_i_ok"] is False
    assert spoof_summary["pairwise_overlap_audit"][0]["simplified_overlap_mm3"] is None
