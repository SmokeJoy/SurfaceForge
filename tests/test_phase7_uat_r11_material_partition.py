"""P7-UAT-R11 regression tests: bounded intra-tile top/bot coplanar alignment,
post-compose constituent-tile disjointness verification & local uncompose,
non-truncated offending pairwise overlap audit, and per-strategy fallback audit.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("SURFACEFORGE_NO_DIALOGS", "1")

import manifold3d as m3d
import numpy as np
from PIL import Image, ImageDraw
import trimesh

import engine.geometry.nondestructive_engine as nde
from engine.geometry.nondestructive_engine import (
    DecorRegionSpec,
    ProtectedGeometryMask,
    apply_nondestructive_multi_region_painting,
    export_nondestructive_integral_3mf,
    manifold_to_trimesh,
    verify_nondestructive_complementary,
)
from engine.geometry.surface_selection import grow_contiguous_patch
from engine.optics.multifilament import default_vice_city_8_palette


def _multicolor_twolayer_artwork(size: tuple[int, int] = (96, 96)) -> Image.Image:
    """High-contrast multi-hue bands so SMART_QUALITY engages two-layer top/bot partitioning."""
    w, h = size
    im = Image.new("RGB", (w, h), (35, 110, 210))
    drw = ImageDraw.Draw(im)
    drw.rectangle([0, 0, w // 2, h // 2], fill=(240, 120, 30))
    drw.rectangle([w // 2, 0, w, h // 2], fill=(225, 45, 130))
    drw.rectangle([0, h // 2, w // 2, h], fill=(45, 185, 120))
    drw.rectangle([w // 4, h // 4, (3 * w) // 4, (3 * h) // 4], fill=(245, 220, 60))
    return im


def _curved_two_layer_shell(span_x: float = 64.0, span_y: float = 48.0, thickness: float = 3.2) -> tuple[trimesh.Trimesh, m3d.Manifold, list[int]]:
    """Curved shell thick enough for two-layer carving (>= 1.60 mm core + optical top/bot)."""
    xs = np.linspace(-0.5 * span_x, 0.5 * span_x, 33)
    ys = np.linspace(-0.5 * span_y, 0.5 * span_y, 25)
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
    rot = trimesh.transformations.euler_matrix(0.08, -0.10, 0.05)[:3, :4].tolist()
    mf_rot = mf0.transform(rot)
    tm_clean = manifold_to_trimesh(mf_rot)
    rot_z = np.asarray(rot)[:3, 2]
    seed = int(np.argmax(tm_clean.face_normals @ rot_z))
    fids = grow_contiguous_patch(tm_clean, seed, angle_threshold_deg=25.0, max_seed_normal_angle_deg=55.0)
    return tm_clean, mf_rot, fids


def test_r11_compose_bbox_scaling_uncompose_and_3mf_roundtrip(tmp_path: Path) -> None:
    """_resolve_compose_scaling_artifacts uncomposes ONLY buckets proven disjoint at tile scale
    and keeps real constituent overlaps fail-closed; end-to-end multi-tile two-layer export passes dual 3MF roundtrip.
    """
    # Scenario A: constituent tiles are strictly disjoint (shared plane z=1.0),
    # while a composed surrogate overlaps > 1e-4 mm3 (mimicking Manifold.compose bbox scaling artifact).
    bot_t0 = m3d.Manifold.cube([10.0, 10.0, 1.0], center=False).translate([0.0, 0.0, 0.0])
    bot_t1 = m3d.Manifold.cube([10.0, 10.0, 1.0], center=False).translate([0.0, 180.0, 0.0])
    top_t0 = m3d.Manifold.cube([10.0, 10.0, 1.0], center=False).translate([0.0, 0.0, 1.0])
    top_t1 = m3d.Manifold.cube([10.0, 10.0, 1.0], center=False).translate([0.0, 180.0, 1.0])

    # Simulated composed artifact shifts top_t1 into z=0.95 inside the composed solid only while
    # constituents remain strictly disjoint -> must trigger uncompose ONLY because constituents are disjoint.
    top_t1_artifact = m3d.Manifold.cube([10.0, 10.0, 1.0], center=False).translate([0.0, 180.0, 0.95])
    constituents_a = {
        (1, "bot", 0): [(bot_t0, nde._safe_bbox(bot_t0)), (bot_t1, nde._safe_bbox(bot_t1))],
        (2, "top", 0): [(top_t0, nde._safe_bbox(top_t0)), (top_t1, nde._safe_bbox(top_t1))],
    }
    composed_a = {
        1: {"bot": {0: m3d.Manifold.compose([bot_t0, bot_t1])}},
        2: {"top": {0: m3d.Manifold.compose([top_t0, top_t1_artifact])}},
    }
    uncompose_a, audit_a = nde._resolve_compose_scaling_artifacts(constituents_a, composed_a)
    assert (1, "bot", 0) in uncompose_a
    assert (2, "top", 0) in uncompose_a
    assert len(audit_a) == 1
    assert audit_a[0]["reason"] == "compose_bbox_scaling_artifact"
    assert float(audit_a[0]["constituent_max_overlap_mm3"]) <= 1e-6

    # Scenario B: constituent tiles actually overlap -> MUST NOT uncompose (fail-closed)
    real_bad_top_t1 = m3d.Manifold.cube([10.0, 10.0, 1.0], center=False).translate([0.0, 180.0, 0.90])
    constituents_b = {
        (1, "bot", 0): [(bot_t0, nde._safe_bbox(bot_t0)), (bot_t1, nde._safe_bbox(bot_t1))],
        (2, "top", 0): [(top_t0, nde._safe_bbox(top_t0)), (real_bad_top_t1, nde._safe_bbox(real_bad_top_t1))],
    }
    composed_b = {
        1: {"bot": {0: m3d.Manifold.compose([bot_t0, bot_t1])}},
        2: {"top": {0: m3d.Manifold.compose([top_t0, real_bad_top_t1])}},
    }
    uncompose_b, audit_b = nde._resolve_compose_scaling_artifacts(constituents_b, composed_b)
    assert len(uncompose_b) == 0
    assert len(audit_b) == 1
    assert audit_b[0]["reason"] == "real_constituent_overlap_fail_closed"
    assert float(audit_b[0]["constituent_max_overlap_mm3"]) > 1e-3

    # End-to-end multi-tile synthetic run & 3MF dual roundtrip
    mesh, orig_mf, fids = _curved_two_layer_shell()
    fils = default_vice_city_8_palette()[:6]
    reg = DecorRegionSpec(
        name="CurvedTwoLayer",
        face_ids=fids,
        image=_multicolor_twolayer_artwork((96, 96)),
        projection_mode="planar_local",
    )
    res = apply_nondestructive_multi_region_painting(
        mesh,
        [reg],
        fils,
        protected_mask=ProtectedGeometryMask(min_structural_wall_mm=1.60),
        matching_mode="smart_hybrid",
        layer_height_mm=0.12,
        max_top_layers=4,
        resolution_mm_per_px=1.2,
        max_grid_cells=16384,
        tile_size_cells=14,
        orig_manifold=orig_mf,
        compute_backend="cpu_numpy",
    )
    assert res.gate_passed is True, res.gate_failures
    assert res.unselected_faces_intact is True
    assert float(res.collision_audit["max_material_material_overlap_mm3"]) <= 0.001
    assert float(res.collision_audit["symmetric_diff_mm3"]) <= 0.01
    assert "compose_unmerged_audit" in res.collision_audit
    assert "intra_tile_tier_align_audit" in res.collision_audit

    exp = export_nondestructive_integral_3mf(res, fils, tmp_path / "r11_3mf", physical_slots=[1, 2, 3, 4, 5, 6])
    man = json.loads(Path(exp["manifest_path"]).read_text(encoding="utf-8"))
    mod0 = man["modules"][0]
    assert mod0["roundtrip"]["roundtrip_passed"] is True, mod0["roundtrip"]["failures"]
    assert mod0["roundtrip_vs_cad"]["roundtrip_passed"] is True, mod0["roundtrip_vs_cad"]["failures"]


def test_r11_real_overlap_fails_closed_and_never_truncates_offending_pairs() -> None:
    """When >64 Core^Decor pairs have micro-volume entries, any offending Decor^Decor overlap
    MUST NOT be truncated by a fixed [:64] slice and MUST include bbox and components.
    """
    # Build orig_mf + Core + 66 small spaced tiles with 1e-8 contact vs Core + 1 real overlapping Decor^Decor pair
    orig = m3d.Manifold.cube([260.0, 40.0, 4.0], center=False)
    tiles: list[tuple[str, m3d.Manifold, int]] = []
    # Core spans z in [0, 3], Decor slots span z in [3.0 - 1e-9, 4.0] so Core^Decor has tiny sliver entries
    core = m3d.Manifold.cube([260.0, 40.0, 3.0], center=False)
    for k in range(66):
        x0 = 2.0 + 3.5 * k
        # Overlap Core by 2e-7 in Z (volume = 2 * 2 * 2e-7 = 8e-7 mm3 <= 1e-6 informational entry!)
        # wait: 8e-7 has abs(raw_v) <= 1e-6 so goes into info_pairs (>1e-9 triggers pairwise_overlap_pairs entry)
        p = m3d.Manifold.cube([2.0, 2.0, 1.0000002], center=False).translate([x0, 2.0, 2.9999998])
        tiles.append((f"Decor_F1_p{k}", p, 1))

    # Now add a real offending Decor^Decor overlap at [20, 20, 3] of volume = 0.25 mm3
    ov_a = m3d.Manifold.cube([4.0, 4.0, 1.0], center=False).translate([20.0, 20.0, 3.0])
    ov_b = m3d.Manifold.cube([0.5, 0.5, 1.0], center=False).translate([20.0, 20.0, 3.0])
    tiles.append(("Decor_F2_real", ov_a, 2))
    tiles.append(("Decor_F3_real", ov_b, 3))

    audit = verify_nondestructive_complementary(
        orig,
        core,
        {1: ov_a},
        export_parts=tiles,
    )
    assert audit["gate_passed"] is False
    assert float(audit["max_material_material_overlap_mm3"]) > 0.2
    pairs = list(audit["pairwise_overlap_pairs"])
    pair_map = {str(p["pair"]): p for p in pairs}
    assert "Decor_F2_real^Decor_F3_real" in pair_map, f"Missing offending pair from {list(pair_map.keys())}"
    off = pair_map["Decor_F2_real^Decor_F3_real"]
    assert float(off["raw_vol_mm3"]) > 0.2
    assert isinstance(off.get("bbox"), list) and len(off["bbox"]) == 6
    assert int(off.get("components", 0)) >= 1


def test_r11_per_strategy_audit_present() -> None:
    """per_strategy_audit MUST be recorded in collision_audit without redundant fallback retries on clean pass."""
    mesh, orig_mf, fids = _curved_two_layer_shell(span_x=36.0, span_y=32.0)
    fils = default_vice_city_8_palette()[:4]
    reg = DecorRegionSpec(
        name="AuditReg",
        face_ids=fids,
        image=_multicolor_twolayer_artwork((48, 48)),
        projection_mode="planar_local",
    )
    res = apply_nondestructive_multi_region_painting(
        mesh,
        [reg],
        fils,
        protected_mask=ProtectedGeometryMask(min_structural_wall_mm=1.60),
        matching_mode="smart_hybrid",
        layer_height_mm=0.12,
        max_top_layers=3,
        resolution_mm_per_px=1.5,
        max_grid_cells=8192,
        tile_size_cells=128,
        orig_manifold=orig_mf,
        compute_backend="cpu_numpy",
    )
    assert res.gate_passed is True, res.gate_failures
    psa = res.collision_audit.get("per_strategy_audit")
    assert isinstance(psa, list) and len(psa) == 1
    row0 = psa[0]
    assert row0["strategy"] == "s2pocket_bo_cutters"
    assert row0["gate_passed"] is True
    assert float(row0["max_material_material_overlap_mm3"]) <= 0.001
    assert row0["missing_from_orig_mm3"] is not None
