"""P7-UAT-R6 regression tests: canonical boundary-only boolean partition, strict
pairwise overlap constituent validation (no negative cancellation), deterministic
3x repeat + nearby selection stability, residual wall zero-silent-skip accounting,
ray_mode_used/cylindrical honesty, and 3MF reload negative-overlap rejection.
"""

from __future__ import annotations

import os
from pathlib import Path
from unittest import mock

os.environ.setdefault("SURFACEFORGE_NO_DIALOGS", "1")

import manifold3d as m3d
import numpy as np
from PIL import Image, ImageDraw
import pytest

import engine.geometry.nondestructive_engine as nde
from engine.geometry.nondestructive_engine import (
    DecorRegionSpec,
    ProtectedGeometryMask,
    _build_boundary_only_grid_manifold_world,
    _reload_3mf_manifolds_and_verify,
    apply_nondestructive_multi_region_painting,
    export_nondestructive_integral_3mf,
    verify_3mf_roundtrip_against_cad,
    verify_nondestructive_complementary,
    verify_residual_wall_thickness,
)
from engine.geometry.surface_selection import grow_contiguous_patch
from engine.geometry.universal_fixtures import (
    make_adversarial_steep_thin_wall_fixture,
    make_large_shell_388mm_fixture,
    make_oblique_curved_multiface_fixture,
)
from engine.optics.multifilament import default_vice_city_8_palette


def _multicolor_artwork(size: tuple[int, int] = (96, 96)) -> Image.Image:
    im = Image.new("RGB", size, (28, 92, 224))
    drw = ImageDraw.Draw(im)
    drw.rectangle([0, size[1] // 2, size[0], size[1]], fill=(235, 65, 130))
    drw.ellipse([size[0] // 4, size[1] // 4, 3 * size[0] // 4, 3 * size[1] // 4], fill=(245, 210, 40))
    drw.rectangle([size[0] // 3, 0, 2 * size[0] // 3, size[1] // 2], fill=(38, 198, 226))
    return im


def _cylindrical_shell_fixture() -> tuple:
    """Create a >60 deg cylindrical curved shell (>60 deg triggers cylindrical_local)."""
    xs_th = np.linspace(-1.05, 1.05, 36)
    ys_v = np.linspace(-35.0, 35.0, 16)
    th_g, v_g = np.meshgrid(xs_th, ys_v)
    r_out = 52.0
    r_in = 47.0
    # Cylinder around Y axis in world/local XZ
    x_out = r_out * np.sin(th_g)
    z_out = r_out * np.cos(th_g)
    x_in = r_in * np.sin(th_g)
    z_in = r_in * np.cos(th_g)
    ny, nx = th_g.shape
    verts = np.vstack([
        np.column_stack([x_out.ravel(), v_g.ravel(), z_out.ravel()]),
        np.column_stack([x_in.ravel(), v_g.ravel(), z_in.ravel()]),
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
    import trimesh

    tm = trimesh.Trimesh(vertices=verts, faces=np.asarray(faces, dtype=np.int64), process=True)
    trimesh.repair.fix_winding(tm)
    mf, _ = nde.trimesh_to_manifold_audited(tm, allow_repair=True)
    tm_clean = nde.manifold_to_trimesh(mf)
    seed = int(np.argmax(tm_clean.face_normals[:, 2]))
    fids = grow_contiguous_patch(tm_clean, seed, angle_threshold_deg=35.0, max_seed_normal_angle_deg=85.0)
    return tm_clean, mf, fids


def test_r6_pairwise_overlap_negative_constituent_fails_closed_no_cancellation() -> None:
    """Negative pairwise signed overlap <-0.001 mm3 MUST fail closed and NEVER cancel positive overlaps."""
    class _FakeInter:
        def __init__(self, vol: float, tris: int = 12) -> None:
            self._vol = vol
            self._tris = tris

        def is_empty(self) -> bool:
            return False

        def volume(self) -> float:
            return self._vol

        def status(self):
            return m3d.Error.NoError

        def num_tri(self) -> int:
            return self._tris

    class _FakeSolid:
        def __init__(self, tag: str, vol: float, overlaps: dict[str, float] | None = None) -> None:
            self.tag = tag
            self._vol = vol
            self._overlaps = overlaps or {}

        def is_empty(self) -> bool:
            return False

        def volume(self) -> float:
            return self._vol

        def status(self):
            return m3d.Error.NoError

        def num_tri(self) -> int:
            return 24

        def __sub__(self, other):
            return _FakeInter(0.0)

        def __add__(self, other):
            return self

        def __xor__(self, other):
            key = f"{self.tag}^{getattr(other, 'tag', '')}"
            if key in self._overlaps:
                return _FakeInter(self._overlaps[key], tris=64)
            rev = f"{getattr(other, 'tag', '')}^{self.tag}"
            if rev in self._overlaps:
                return _FakeInter(self._overlaps[rev], tris=64)
            return m3d.Manifold()

    orig = _FakeSolid("orig", 1000.0)
    core = _FakeSolid("core", 800.0, {"core^m0": 0.0002})
    m0 = _FakeSolid("m0", 100.0)
    m1 = _FakeSolid("m1", 50.0, {"m1^m2": -0.011919})
    m2 = _FakeSolid("m2", 50.0)

    with (
        mock.patch.object(nde.m3d.Manifold, "batch_boolean", staticmethod(lambda _lst, _op: orig)),
        mock.patch.object(nde, "manifold_to_trimesh", lambda mf: type("_TM", (), {"is_watertight": True})()),
    ):
        audit = verify_nondestructive_complementary(orig, core, {0: m0, 1: m1, 2: m2})

    assert audit["gate_passed"] is False
    assert audit["pairwise_overlaps_valid"] is False
    assert audit["pairwise_overlap_status"] == "INVALID_SIGNED_OVERLAP"
    assert audit["total_pairwise_overlap_mm3"] is None
    assert audit["min_raw_pairwise_overlap_mm3"] == pytest.approx(-0.011919, abs=1e-9)
    assert any("pairwise_overlap_Decor_F1^Decor_F2" in f for f in audit["gate_failures"])


def test_r6_boundary_only_pinch_and_canonical_partition_all_unions() -> None:
    """Boundary-only world builder handles checkerboard pinch patterns cleanly and canonical split
    gives consistent near-zero missing/excess across batch, sequential, reverse, and core+mats unions.
    """
    u = np.linspace(-10.0, 10.0, 9)
    v = np.linspace(-8.0, 8.0, 7)
    ug, vg = np.meshgrid(u, v)
    d_top = np.full_like(ug, 4.0)
    d_bot = np.full_like(ug, 1.0)
    mask = np.zeros((6, 8), dtype=bool)
    mask[1:5, 1:7] = True
    # Introduce explicit 2x2 checkerboard pinch hole
    mask[2, 3] = False
    mask[3, 4] = False
    tx = np.eye(4, dtype=np.float64)
    mf = _build_boundary_only_grid_manifold_world(ug, vg, d_top, d_bot, mask, tx)
    assert mf.status() == m3d.Error.NoError
    assert not mf.is_empty()
    assert mf.volume() == pytest.approx(22.0 * (20.0 / 8.0) * (16.0 / 6.0) * 3.0, rel=1e-4)

    fix = make_oblique_curved_multiface_fixture()
    mesh = fix["mesh"]
    seed = int(fix["front_seed_face"])
    fids = grow_contiguous_patch(mesh, seed, angle_threshold_deg=35.0)
    spec = DecorRegionSpec(name="Oblique", face_ids=fids, image=_multicolor_artwork((96, 96)), projection_mode="auto")
    fils = default_vice_city_8_palette()[:8]
    res = apply_nondestructive_multi_region_painting(
        mesh,
        [spec],
        fils,
        protected_mask=ProtectedGeometryMask(min_structural_wall_mm=1.60),
        matching_mode="smart_hybrid",
        resolution_mm_per_px=2.0,
        orig_manifold=fix["manifold"],
    )
    assert res.gate_passed is True
    ca = res.collision_audit
    assert ca["pairwise_overlaps_valid"] is True
    assert ca["max_core_material_overlap_mm3"] <= 1e-6
    assert ca["max_material_material_overlap_mm3"] <= 1e-6

    orig_mf = res.original_manifold
    core_mf = res.core_manifold
    mats = res.material_manifolds
    keys = sorted(mats.keys())
    u_batch = m3d.Manifold.batch_boolean([core_mf] + [mats[k] for k in keys], m3d.OpType.Add)
    u_seq = core_mf
    for k in keys:
        u_seq = u_seq + mats[k]
    u_rev = mats[keys[-1]]
    for k in reversed(keys[:-1]):
        u_rev = u_rev + mats[k]
    u_rev = u_rev + core_mf
    u_cm = core_mf + m3d.Manifold.batch_boolean([mats[k] for k in keys], m3d.OpType.Add)
    for umf in (u_batch, u_seq, u_rev, u_cm):
        miss = float((orig_mf - umf).volume())
        exc = float((umf - orig_mf).volume())
        assert abs(miss) < 0.005
        assert abs(exc) < 0.005


def test_r6_dense_curved_selection_stability_3x_repeat_and_variations(tmp_path: Path) -> None:
    """3 consecutive identical runs + 2 nearby selection variations pass unchanged gates and 3MF roundtrip."""
    fix = make_large_shell_388mm_fixture()
    mesh = fix["mesh"]
    seed = int(np.argmax(mesh.face_normals[:, 2]))
    fids_base = grow_contiguous_patch(mesh, seed, angle_threshold_deg=35.0)
    fids_narrow = grow_contiguous_patch(mesh, seed, angle_threshold_deg=31.0)
    fids_trimmed = fids_base[:-8] if len(fids_base) > 40 else fids_base

    fils = default_vice_city_8_palette()[:8]
    img = _multicolor_artwork((96, 96))
    prot = ProtectedGeometryMask(min_structural_wall_mm=1.60)

    snapshots = []
    for run_i in range(3):
        spec = DecorRegionSpec(name="ShellBase", face_ids=list(fids_base), image=img, projection_mode="auto")
        res = apply_nondestructive_multi_region_painting(
            mesh,
            [spec],
            fils,
            protected_mask=prot,
            matching_mode="smart_hybrid",
            resolution_mm_per_px=4.0,
            orig_manifold=fix["manifold"],
        )
        assert res.gate_passed is True, res.gate_failures
        ca = res.collision_audit
        assert ca["pairwise_overlaps_valid"] is True
        assert ca["symmetric_diff_valid"] is True
        assert ca["symmetric_diff_mm3"] <= 0.01
        rcw = res.thickness_audit["residual_core_wall"]
        assert rcw["violations"] == 0
        assert rcw["checked_total_paint_cells"] + rcw["unprobed_ray_cells"] == rcw["total_paint_cells"]
        snapshots.append((
            round(float(ca["symmetric_diff_mm3"]), 9),
            int(res.thickness_audit["valid_surface_cells"]),
            tuple(sorted((k, round(float(m.volume()), 6)) for k, m in res.material_manifolds.items())),
        ))
        if run_i == 0:
            exp = export_nondestructive_integral_3mf(res, fils, tmp_path / "run0", physical_slots=list(range(1, 9)))
            rt = exp["modules"][0]["roundtrip"]
            assert rt["roundtrip_passed"] is True
            assert rt["pairwise_overlaps_valid"] is True

    assert snapshots[0] == snapshots[1] == snapshots[2]

    for tag, var_fids, var_res in [
        ("narrow_31deg", fids_narrow, 4.0),
        ("trimmed_perimeter", fids_trimmed, 4.0),
        ("res_3mm", fids_base, 3.0),
    ]:
        spec_v = DecorRegionSpec(name=tag, face_ids=list(var_fids), image=img, projection_mode="auto")
        res_v = apply_nondestructive_multi_region_painting(
            mesh,
            [spec_v],
            fils,
            protected_mask=prot,
            matching_mode="smart_hybrid",
            resolution_mm_per_px=var_res,
            orig_manifold=fix["manifold"],
        )
        assert res_v.gate_passed is True, f"{tag}: {res_v.gate_failures}"
        assert res_v.collision_audit["pairwise_overlaps_valid"] is True
        assert res_v.collision_audit["symmetric_diff_mm3"] <= 0.01


def test_r6_residual_wall_accounting_no_silent_skip() -> None:
    """verify_residual_wall_thickness accounts for every paint cell (carved + shallow + unprobed)."""
    fix = make_adversarial_steep_thin_wall_fixture()
    mesh = fix["mesh"]
    fids = list(fix["selected_faces"])
    res = apply_nondestructive_multi_region_painting(
        mesh,
        [DecorRegionSpec(name="Adv", face_ids=fids, image=_multicolor_artwork((64, 64)), projection_mode="auto")],
        default_vice_city_8_palette()[:8],
        protected_mask=ProtectedGeometryMask(min_structural_wall_mm=1.60),
        matching_mode="smart_hybrid",
        resolution_mm_per_px=2.0,
    )
    mf = res.original_manifold
    assert res.gate_passed is True
    rcw = res.thickness_audit["residual_core_wall"]
    assert rcw["verification_status"] == "SOLID_RAY_VERIFIED"
    assert rcw["total_paint_cells"] == res.thickness_audit["valid_surface_cells"]
    assert rcw["checked_carved_cells"] + rcw["checked_shallow_or_uncarved_cells"] + rcw["unprobed_ray_cells"] == rcw["total_paint_cells"]
    assert rcw["checked_total_paint_cells"] == rcw["checked_carved_cells"] + rcw["checked_shallow_or_uncarved_cells"]

    # Explicitly test missing cylindrical frame fails closed with UNKNOWN_UNVERIFIED
    u_g = np.array([[0.0, 1.0], [0.0, 1.0]])
    v_g = np.array([[0.0, 0.0], [1.0, 1.0]])
    d_o = np.full((2, 2), 5.0)
    w_p = np.full((2, 2), 4.0)
    nc = np.ones((2, 2))
    pc = np.ones((1, 1), dtype=bool)
    st, fails = verify_residual_wall_thickness(mf, mesh, u_g, v_g, d_o, w_p, nc, pc, 1.60, "cylindrical_local_y")
    assert st["verification_status"] == "UNKNOWN_UNVERIFIED"
    assert fails


def test_r6_ray_mode_used_logged_and_cylindrical_honesty() -> None:
    """region_audit logs ray_mode_used separately from projection_mode, and cylindrical branch verifies solid wall
    via ray probes without claiming POST_CLAMP_SOLID_EVALUATION for unverified radial optics.
    """
    mesh, mf, fids = _cylindrical_shell_fixture()
    res = apply_nondestructive_multi_region_painting(
        mesh,
        [DecorRegionSpec(name="Cyl", face_ids=fids, image=_multicolor_artwork((64, 64)), projection_mode="auto")],
        default_vice_city_8_palette()[:8],
        protected_mask=ProtectedGeometryMask(min_structural_wall_mm=1.60),
        matching_mode="smart_hybrid",
        resolution_mm_per_px=2.5,
        orig_manifold=mf,
    )
    assert res.gate_passed is True, res.gate_failures
    ra0 = res.region_audit[0]
    assert ra0["projection_mode"] == "cylindrical_local"
    assert ra0["ray_mode_used"] == "cylindrical_local_y"
    assert res.thickness_audit["residual_core_wall"]["verification_status"] == "SOLID_RAY_VERIFIED"
    assert res.post_clamp_optics["optical_fidelity_source"] == "PRE_CLAMP_SIMULATED_UNVERIFIED_RADIAL"
    assert res.post_clamp_optics["solid_optical_verified"] is False


def test_r6_reload_3mf_negative_overlap_fails_closed(tmp_path: Path) -> None:
    """_reload_3mf_manifolds_and_verify rejects negative signed pairwise intersection <-0.001 mm3."""
    b1 = m3d.Manifold.cube([10.0, 10.0, 2.0], center=True).translate([0.0, 0.0, 1.0])
    b2 = m3d.Manifold.cube([10.0, 10.0, 2.0], center=True).translate([0.0, 0.0, -1.0])
    union_mf = b1 + b2
    p3 = tmp_path / "two_parts.3mf"
    from engine.export.threemf import MaterialSpec, export_multimaterial_3mf

    export_multimaterial_3mf(
        [
            ("StructuralCore_F0", nde.manifold_to_trimesh(b1), MaterialSpec("Core", (20, 20, 20), 1)),
            ("Decor_F1", nde.manifold_to_trimesh(b2), MaterialSpec("Top", (240, 240, 240), 2)),
        ],
        p3,
    )

    class _NegInter:
        def is_empty(self) -> bool:
            return False

        def volume(self) -> float:
            return -0.0085

        def status(self):
            return m3d.Error.NoError

    orig_trimesh_to_mf = nde.trimesh_to_manifold
    wrapped = []

    def _spy_t2m(g, allow_repair=False):
        mf = orig_trimesh_to_mf(g, allow_repair=allow_repair)
        wrapped.append(mf)
        return mf

    class _ProxyMf:
        def __init__(self, inner: m3d.Manifold) -> None:
            self._inner = inner

        def __getattr__(self, name: str):
            return getattr(self._inner, name)

        def __xor__(self, other):
            return _NegInter()

        def simplify(self, tol: float = 0.0):
            return _ProxyMf(self._inner.simplify(tol))

    orig_batch = m3d.Manifold.batch_boolean

    def _spy_t2m_neg(g, allow_repair=False):
        return _ProxyMf(orig_trimesh_to_mf(g, allow_repair=allow_repair))

    def _unwrap_batch(lst, op):
        return orig_batch([x._inner if isinstance(x, _ProxyMf) else x for x in lst], op)

    with (
        mock.patch.object(nde, "trimesh_to_manifold", _spy_t2m_neg),
        mock.patch.object(nde.m3d.Manifold, "batch_boolean", staticmethod(_unwrap_batch)),
    ):
        summary, _, _, _, _ = _reload_3mf_manifolds_and_verify(
            p3,
            union_mf,
            compare_in_bed_frame=True,
        )

    assert summary["roundtrip_passed"] is False
    assert summary["pairwise_overlaps_valid"] is False
    assert summary["max_pairwise_overlap_mm3"] is None
    assert any("reloaded_overlap" in f or "INVALID" in f for f in summary["failures"])


def test_r6_3mf_integral_roundtrip_single_tier_zero_reload_drift(tmp_path: Path) -> None:
    """Single-tier export parts avoid folded-edge Mesh64 topology re-triangulation so every part
    has <= 1e-5 mm3 reload volume drift and passes both per-part and full-CAD 3MF roundtrip.
    """
    fix = make_large_shell_388mm_fixture()
    mesh = fix["mesh"]
    seed = int(np.argmax(mesh.face_normals[:, 2]))
    fids = grow_contiguous_patch(mesh, seed, angle_threshold_deg=35.0)
    fils = default_vice_city_8_palette()[:8]
    img = _multicolor_artwork((96, 96))

    res = apply_nondestructive_multi_region_painting(
        mesh,
        [DecorRegionSpec(name="Shell3mm", face_ids=fids, image=img, projection_mode="auto")],
        fils,
        protected_mask=ProtectedGeometryMask(min_structural_wall_mm=1.60),
        matching_mode="smart_hybrid",
        resolution_mm_per_px=3.0,
        orig_manifold=fix["manifold"],
    )
    assert res.gate_passed is True, res.gate_failures
    assert len(res.material_export_parts) >= len(res.material_manifolds)

    for pname, mf, _ in [("StructuralCore_F0", res.core_manifold, 0), *res.material_export_parts]:
        em = mf.to_mesh64()
        v = np.array(em.vert_properties[:, :3], dtype=np.float64, order="C", copy=True)
        f = np.array(em.tri_verts, dtype=np.uint64, order="C", copy=True)
        mo = m3d.Mesh64(vert_properties=v, tri_verts=f)
        mo.merge()
        m_re = m3d.Manifold(mo)
        assert abs(float(m_re.volume()) - float(mf.volume())) <= 1e-5, f"{pname} reload drift detected"

    exp = export_nondestructive_integral_3mf(res, fils, tmp_path / "int_3mm", physical_slots=list(range(1, 9)))
    rt_per_part = exp["modules"][0]["roundtrip"]
    assert rt_per_part["roundtrip_passed"] is True, rt_per_part["failures"]
    assert rt_per_part["pairwise_overlaps_valid"] is True
    assert float(rt_per_part["max_pairwise_overlap_mm3"]) <= 1e-3
    assert float(rt_per_part["symmetric_diff_mm3"]) <= 0.01
    assert float(exp["reloaded_bbox_error_mm"]) <= 1e-3

    rt_full = verify_3mf_roundtrip_against_cad(
        exp["exported_paths"][0],
        res.original_manifold,
        compare_in_bed_frame=True,
    )
    assert rt_full["roundtrip_passed"] is True, rt_full["failures"]
    assert rt_full["pairwise_overlaps_valid"] is True
    assert float(rt_full["max_pairwise_overlap_mm3"]) <= 1e-3
    assert float(rt_full["symmetric_diff_mm3"]) <= 0.01
