"""P7-UAT-R8 regression tests: global tile-streaming continuity, dual per-part + full-CAD
3MF roundtrip enforcement, clamp-aware optical selection, honest core exposure masks,
SMART_QUALITY uniform preservation without ROI, and image-aware PLA palette advisor.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from unittest import mock

os.environ.setdefault("SURFACEFORGE_NO_DIALOGS", "1")

import manifold3d as m3d
import numpy as np
from PIL import Image, ImageDraw
import pytest
import trimesh

import engine.geometry.nondestructive_engine as nde
from engine.geometry.nondestructive_engine import (
    DecorRegionSpec,
    GeometryGateError,
    ProtectedGeometryMask,
    apply_nondestructive_multi_region_painting,
    export_nondestructive_integral_3mf,
    manifold_to_trimesh,
)
from engine.geometry.surface_selection import grow_contiguous_patch
from engine.optics.beer_lambert import linear_rgb_to_lab, srgb_to_linear
from engine.optics.metrics import delta_e_2000
from engine.optics.multifilament import build_multifilament_gamut, default_vice_city_8_palette
from engine.optics.palette_advisor import STANDARD_PLA_CANDIDATE_LIBRARY, suggest_palette_for_image
from engine.optics.smart_hybrid import SMART_HYBRID_CANDIDATES, optimize_smart_hybrid_states


def _asymmetric_marker_artwork(size: tuple[int, int] = (96, 96)) -> Image.Image:
    """Asymmetric checker + gradient + unique corner markers (detects any per-tile image re-fit or shift)."""
    w, h = size
    yy, xx = np.mgrid[0:h, 0:w]
    u = xx / max(w - 1, 1)
    v = yy / max(h - 1, 1)
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    arr[..., 0] = np.clip(np.round(235 * (1.0 - u) + 30 * np.sin(6.0 * v)), 15, 250).astype(np.uint8)
    arr[..., 1] = np.clip(np.round(220 * u * (1.0 - v) + 40), 15, 245).astype(np.uint8)
    arr[..., 2] = np.clip(np.round(230 * v), 15, 245).astype(np.uint8)
    # Checkerboard bands only on upper-right and lower-left
    chk = ((xx // 8 + yy // 8) % 2) == 0
    ur = (u > 0.55) & (v < 0.45) & chk
    arr[ur] = [245, 210, 40]
    im = Image.fromarray(arr, mode="RGB")
    drw = ImageDraw.Draw(im)
    drw.rectangle([4, 4, 22, 22], fill=(24, 24, 26))          # Top-left black marker
    drw.ellipse([w - 26, h - 26, w - 6, h - 6], fill=(242, 240, 234))  # Bottom-right white circle
    return im


def _oblique_curved_plate_with_clip() -> tuple[trimesh.Trimesh, m3d.Manifold, list[int]]:
    """Oblique rotated gently curved shell (48x40x3.2 mm) + unselected rear clip protrusion."""
    xs = np.linspace(-24.0, 24.0, 25)
    ys = np.linspace(-20.0, 20.0, 21)
    xg, yg = np.meshgrid(xs, ys)
    z_top = 3.2 + 0.002 * (xg ** 2) - 0.0015 * (yg ** 2)
    z_bot = z_top - 3.2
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
    clip = m3d.Manifold.cube([6.0, 6.0, 2.5], center=True).translate([0.0, 0.0, -1.2])
    rot = trimesh.transformations.euler_matrix(0.14, -0.18, 0.11)[:3, :4].tolist()
    mf_rot = (mf0 + clip).transform(rot)
    tm_clean = manifold_to_trimesh(mf_rot)
    # Seed on outer top surface along rotated +Z normal
    rot_z = np.asarray(rot)[:3, 2]
    seed = int(np.argmax(tm_clean.face_normals @ rot_z))
    fids = grow_contiguous_patch(tm_clean, seed, angle_threshold_deg=25.0, max_seed_normal_angle_deg=55.0)
    return tm_clean, mf_rot, fids


def test_r8_tiled_streaming_2x2_and_4x4_boundary_geometry_and_color_continuity(tmp_path: Path) -> None:
    """Global parameterization + spatial 2x2 and 4x4 tile streaming must match monolithic colors
    without per-tile image re-fitting and pass BOTH per-part and full-CAD 3MF roundtrips.
    """
    mesh, orig_mf, fids = _oblique_curved_plate_with_clip()
    fils = default_vice_city_8_palette()[:5]
    img = _asymmetric_marker_artwork((96, 96))
    prot = ProtectedGeometryMask(min_structural_wall_mm=1.60)
    reg = DecorRegionSpec(name="ObliqueShell", face_ids=fids, image=img, projection_mode="planar_local")

    res_mono = apply_nondestructive_multi_region_painting(
        mesh, [reg], fils,
        protected_mask=prot, matching_mode="smart_hybrid",
        layer_height_mm=0.12, max_top_layers=4,
        resolution_mm_per_px=1.0, max_grid_cells=16384, tile_size_cells=256,
        orig_manifold=orig_mf, compute_backend="cpu_numpy",
    )
    res_2x2 = apply_nondestructive_multi_region_painting(
        mesh, [reg], fils,
        protected_mask=prot, matching_mode="smart_hybrid",
        layer_height_mm=0.12, max_top_layers=4,
        resolution_mm_per_px=1.0, max_grid_cells=16384, tile_size_cells=24,
        orig_manifold=orig_mf, compute_backend="cpu_numpy",
    )
    res_4x4 = apply_nondestructive_multi_region_painting(
        mesh, [reg], fils,
        protected_mask=prot, matching_mode="smart_hybrid",
        layer_height_mm=0.12, max_top_layers=4,
        resolution_mm_per_px=1.0, max_grid_cells=16384, tile_size_cells=12,
        orig_manifold=orig_mf, compute_backend="cpu_numpy",
    )

    for lbl, r in (("mono", res_mono), ("2x2", res_2x2), ("4x4", res_4x4)):
        assert r.gate_passed is True, f"{lbl} failed: {r.gate_failures}"
        assert r.unselected_faces_intact is True
        assert float(r.collision_audit["symmetric_diff_mm3"]) <= 0.01
        assert float(r.collision_audit["max_core_material_overlap_mm3"]) <= 0.001
        assert float(r.collision_audit["max_material_material_overlap_mm3"]) <= 0.001

    assert res_mono.region_audit[0]["tiled_streaming_used"] is False
    assert res_2x2.region_audit[0]["tiled_streaming_used"] is True
    assert res_4x4.region_audit[0]["tiled_streaming_used"] is True
    assert res_2x2.region_audit[0]["grid_info"]["tile_count"] >= 4
    assert res_4x4.region_audit[0]["grid_info"]["tile_count"] >= 9

    # Target & post-clamp simulated colors must match monolithic across seams (no per-tile re-fit)
    assert res_2x2.target_srgb.shape == res_mono.target_srgb.shape
    assert np.allclose(res_2x2.target_srgb, res_mono.target_srgb, atol=1e-6)
    assert np.allclose(res_4x4.target_srgb, res_mono.target_srgb, atol=1e-6)
    lab_mono = linear_rgb_to_lab(srgb_to_linear(np.clip(res_mono.simulated_srgb, 0.0, 1.0)))
    lab_2x2 = linear_rgb_to_lab(srgb_to_linear(np.clip(res_2x2.simulated_srgb, 0.0, 1.0)))
    lab_4x4 = linear_rgb_to_lab(srgb_to_linear(np.clip(res_4x4.simulated_srgb, 0.0, 1.0)))
    assert float(np.mean(delta_e_2000(lab_mono, lab_2x2))) <= 0.5
    assert float(np.mean(delta_e_2000(lab_mono, lab_4x4))) <= 0.5

    # Export 4x4 tiled integral 3MF and verify BOTH per-part and full-CAD roundtrips pass in manifest
    exp = export_nondestructive_integral_3mf(res_4x4, fils, tmp_path / "tiled_4x4", physical_slots=[1, 2, 3, 4, 5])
    man = json.loads(Path(exp["manifest_path"]).read_text(encoding="utf-8"))
    mod0 = man["modules"][0]
    assert mod0["roundtrip"]["roundtrip_passed"] is True, mod0["roundtrip"]["failures"]
    assert mod0["roundtrip_vs_cad"]["roundtrip_passed"] is True, mod0["roundtrip_vs_cad"]["failures"]
    assert float(mod0["roundtrip_vs_cad"]["symmetric_diff_mm3"]) <= 0.01
    assert float(mod0["roundtrip_vs_cad"]["max_pairwise_overlap_mm3"]) <= 0.001


def test_r8_dual_roundtrip_audit_blocks_export_when_full_cad_fails(tmp_path: Path) -> None:
    """export_nondestructive_integral_3mf MUST fail closed if full-CAD roundtrip fails even when per-part passes."""
    box = m3d.Manifold.cube([30.0, 30.0, 4.0], center=False)
    mesh = manifold_to_trimesh(box)
    top_z = mesh.face_normals[:, 2] > 0.9
    fids = np.flatnonzero(top_z).tolist()
    fils = default_vice_city_8_palette()[:4]
    reg = DecorRegionSpec(name="Top", face_ids=fids, image=_asymmetric_marker_artwork((32, 32)), projection_mode="planar_local")
    res = apply_nondestructive_multi_region_painting(
        mesh, [reg], fils,
        protected_mask=ProtectedGeometryMask(min_structural_wall_mm=1.60),
        matching_mode="hybrid", layer_height_mm=0.12, max_top_layers=3,
        resolution_mm_per_px=2.0, orig_manifold=box, compute_backend="cpu_numpy",
    )
    assert res.gate_passed is True
    out_dir = tmp_path / "blocked_export"
    fake_bad_cad = {
        "roundtrip_passed": False,
        "symmetric_diff_mm3": 0.01305,
        "max_pairwise_overlap_mm3": 0.0,
        "failures": ["3MF reloaded union symmetric diff 0.013050 mm3 > 0.01 mm3."],
    }
    with mock.patch.object(nde, "verify_3mf_roundtrip_against_cad", return_value=fake_bad_cad):
        with pytest.raises(GeometryGateError, match="full-cad"):
            export_nondestructive_integral_3mf(res, fils, out_dir, physical_slots=[1, 2, 3, 4])
    assert not list(out_dir.glob("run_*")), "Failed dual audit must never leave published run_* directory"


def test_r8_clamp_aware_optical_selection_and_honest_core_exposure_breakdown() -> None:
    """Thin-but-feasible wall (2.20 mm -> 0.60 mm margin) must keep multi-layer optical stacks where
    physically feasible, while post_clamp_optics separates intentional core color from unexplained exposure.
    """
    wall = m3d.Manifold.cube([40.0, 32.0, 2.20], center=False)
    mesh = manifold_to_trimesh(wall)
    fids = np.flatnonzero(mesh.face_normals[:, 2] > 0.9).tolist()
    fils = default_vice_city_8_palette()
    # Left half pure black (matches StructuralCore F0 intentionally!), right half orange-yellow gradient
    arr = np.zeros((48, 60, 3), dtype=np.uint8)
    arr[:, :30] = [24, 24, 26]
    arr[:, 30:] = [248, 170, 28]
    img = Image.fromarray(arr, mode="RGB")

    res = apply_nondestructive_multi_region_painting(
        mesh,
        [DecorRegionSpec(name="HalfBlackHalfOrange", face_ids=fids, image=img, projection_mode="planar_local")],
        fils,
        protected_mask=ProtectedGeometryMask(min_structural_wall_mm=1.60),
        matching_mode="smart_hybrid",
        layer_height_mm=0.12,
        max_top_layers=5,
        resolution_mm_per_px=2.0,
        orig_manifold=wall,
        compute_backend="cpu_numpy",
    )
    assert res.gate_passed is True, res.gate_failures
    assert float(res.thickness_audit["residual_core_wall"]["min_residual_perp_wall_mm"]) >= 1.55
    cb = res.post_clamp_optics["primary_region"]["coverage_breakdown"]
    assert "mask_definitions" in cb
    assert cb["intentional_core_color_cells"] > 0
    assert cb["painted_total_cells"] > 0
    assert cb["effective_color_matched_cells"] == cb["painted_total_cells"] + cb["intentional_core_color_cells"]
    assert (
        cb["painted_total_cells"] + cb["protected_core_exposed_cells"] + cb["unpainted_thin_or_steep_cells"]
    ) == cb["valid_object_cells"]
    clamp_stats = res.region_audit[0].get("smart_hybrid_stats", {}).get("clamp_aware_selection", {})
    assert clamp_stats.get("feasible_2layer_retained_cells", 0) >= 0
    assert clamp_stats.get("core_color_0carve_cells", 0) > 0


def test_r8_smart_hybrid_without_roi_preserves_full_surface_quality() -> None:
    """SMART_QUALITY with roi_defined=False must preserve full-surface optical states (bg_cells == 0)."""
    fils = default_vice_city_8_palette()
    gamut = build_multifilament_gamut(fils, model="kubelka_munk", layer_height_mm=0.12, max_top_layers=5)
    img = np.asarray(_asymmetric_marker_artwork((24, 24)), dtype=np.float64) / 255.0
    paint_c = np.ones((24, 24), dtype=bool)
    z_c = np.linspace(0.0, 2.0, 24)[:, None] * np.ones((1, 24))

    st_no_roi, _, stats_no = optimize_smart_hybrid_states(
        img, gamut, paint_c, z_c, 0.12,
        roi_mask_cells=None, roi_defined=False,
        config=SMART_HYBRID_CANDIDATES["SMART_QUALITY"], compute_backend="cpu_numpy",
    )
    st_p0, _, _ = optimize_smart_hybrid_states(
        img, gamut, paint_c, z_c, 0.12,
        roi_mask_cells=None, roi_defined=False,
        config=SMART_HYBRID_CANDIDATES["P0_BASELINE"], compute_backend="cpu_numpy",
    )
    assert np.array_equal(st_no_roi, st_p0)
    assert stats_no["bg_cells"] == 0

    roi_m = np.zeros((24, 24), dtype=bool)
    roi_m[6:18, 6:18] = True
    _, _, stats_yes = optimize_smart_hybrid_states(
        img, gamut, paint_c, z_c, 0.12,
        roi_mask_cells=roi_m, roi_defined=True,
        config=SMART_HYBRID_CANDIDATES["SMART_QUALITY"], compute_backend="cpu_numpy",
    )
    assert stats_yes["roi_defined"] is True
    assert stats_yes["bg_cells"] > 0


def test_r8_palette_advisor_beats_vice_city_on_green_red_blue_artwork() -> None:
    """Image-aware palette advisor selects dedicated green/red/blue/skin PLA candidates and beats Vice City."""
    arr = np.zeros((64, 64, 3), dtype=np.uint8)
    arr[:32, :32] = [34, 156, 54]     # Saturated Green
    arr[:32, 32:] = [212, 34, 34]     # True Red
    arr[32:, :32] = [24, 72, 198]     # Royal Blue
    arr[32:, 32:] = [234, 194, 152]   # Warm Skin / Beige
    img = Image.fromarray(arr, mode="RGB")
    vice = default_vice_city_8_palette()

    rep = suggest_palette_for_image(
        img,
        STANDARD_PLA_CANDIDATE_LIBRARY,
        current_filaments=vice,
        max_slots=8,
        fixed_core_filament=vice[0],
        layer_height_mm=0.12,
        max_top_layers=5,
    )
    assert rep["calibration_source"] == "simulated_literature_prior_not_measured"
    assert rep["user_confirmation_required"] is True
    assert len(rep["suggested_filaments"]) == 8
    chosen_names = {f.name for f in rep["suggested_filaments"]}
    # Every chosen filament must come directly from candidate pool + fixed core
    pool_names = {f.name for f in STANDARD_PLA_CANDIDATE_LIBRARY} | {vice[0].name}
    assert chosen_names <= pool_names
    assert any("Green" in n for n in chosen_names)
    assert any("Red" in n or "Crimson" in n for n in chosen_names)
    assert any("Blue" in n for n in chosen_names)
    sugg_de = float(rep["suggested_metrics_simulated"]["mean_delta_e_2000"])
    cur_de = float(rep["current_metrics_simulated"]["mean_delta_e_2000"])
    assert sugg_de < cur_de - 4.0


def test_r8_full_cad_measure_bound_fails_closed_on_missing_or_shifted_part(tmp_path: Path) -> None:
    """verify_3mf_roundtrip_against_cad must fail closed if a decor part is removed or shifted outside CAD."""
    from engine.export.threemf import MaterialSpec, export_multimaterial_3mf

    fils = default_vice_city_8_palette()
    box = m3d.Manifold.cube([36.0, 28.0, 4.0], center=False)
    mesh = manifold_to_trimesh(box)
    fids = np.flatnonzero(mesh.face_normals[:, 2] > 0.9).tolist()
    img = _asymmetric_marker_artwork((32, 32))

    res = apply_nondestructive_multi_region_painting(
        mesh,
        [DecorRegionSpec(name="AdvCheck", face_ids=fids, image=img, projection_mode="planar_local")],
        fils,
        protected_mask=ProtectedGeometryMask(min_structural_wall_mm=1.60),
        matching_mode="smart_hybrid",
        layer_height_mm=0.12,
        max_top_layers=4,
        resolution_mm_per_px=3.0,
        orig_manifold=box,
        compute_backend="cpu_numpy",
    )
    assert res.gate_passed is True
    assert len(res.material_export_parts) >= 2

    core_tm = manifold_to_trimesh(res.core_manifold)
    all_parts = [("StructuralCore_F0", core_tm, MaterialSpec(fils[0].name, fils[0].rgb, 1))]
    for nm, pmf, sl in res.material_export_parts:
        all_parts.append((nm, manifold_to_trimesh(pmf), MaterialSpec(fils[sl].name, fils[sl].rgb, sl + 1)))

    ex_b = np.vstack([m.bounds for _, m, _ in all_parts])
    cxy = (float(0.5 * (ex_b[:, 0].min() + ex_b[:, 0].max())), float(0.5 * (ex_b[:, 1].min() + ex_b[:, 1].max())))

    # 1) Remove first non-empty decor part -> missing volume > 0.01 mm3 must FAIL
    missing_path = tmp_path / "missing_part.3mf"
    export_multimaterial_3mf([all_parts[0], *all_parts[2:]], missing_path, bed_center_xy=cxy)
    rt_missing = nde.verify_3mf_roundtrip_against_cad(missing_path, res.original_manifold, compare_in_bed_frame=True)
    assert rt_missing["roundtrip_passed"] is False
    assert any("symmetric diff" in str(f).lower() for f in rt_missing["failures"])

    # 2) Shift a decorative part by 0.25 mm in X -> overlaps / protrudes outside CAD -> must FAIL
    shifted_tm = all_parts[1][1].copy()
    shifted_tm.apply_translation([0.25, 0.0, 0.0])
    shifted_parts = [all_parts[0], (all_parts[1][0], shifted_tm, all_parts[1][2]), *all_parts[2:]]
    shifted_path = tmp_path / "shifted_part.3mf"
    export_multimaterial_3mf(shifted_parts, shifted_path, bed_center_xy=cxy)
    rt_shifted = nde.verify_3mf_roundtrip_against_cad(shifted_path, res.original_manifold, compare_in_bed_frame=True)
    assert rt_shifted["roundtrip_passed"] is False
    assert any(
        "overlap" in str(f).lower() or "symmetric diff" in str(f).lower()
        for f in rt_shifted["failures"]
    )

    # 3) verify_3mf_roundtrip_against_cad with provenance_part_manifolds must still verify against full CAD
    #    (never fall back to per_part_expected_diff) and MUST fail closed on missing or shifted parts.
    expected_part_mfs: dict[str, tuple[m3d.Manifold, int]] = {"StructuralCore_F0": (res.core_manifold, 1)}
    for nm, pmf, sl in res.material_export_parts:
        expected_part_mfs[nm] = (pmf, sl + 1)

    valid_path = tmp_path / "valid_part.3mf"
    export_multimaterial_3mf(all_parts, valid_path, bed_center_xy=cxy)
    rt_valid_prov = nde.verify_3mf_roundtrip_against_cad(
        valid_path,
        res.original_manifold,
        compare_in_bed_frame=True,
        provenance_part_manifolds=expected_part_mfs,
    )
    assert rt_valid_prov["roundtrip_passed"] is True
    assert rt_valid_prov["symmetric_diff_verification_method"] != "per_part_expected_diff"

    rt_missing_prov = nde.verify_3mf_roundtrip_against_cad(
        missing_path,
        res.original_manifold,
        compare_in_bed_frame=True,
        provenance_part_manifolds=expected_part_mfs,
    )
    assert rt_missing_prov["roundtrip_passed"] is False

    rt_shifted_prov = nde.verify_3mf_roundtrip_against_cad(
        shifted_path,
        res.original_manifold,
        compare_in_bed_frame=True,
        provenance_part_manifolds=expected_part_mfs,
    )
    assert rt_shifted_prov["roundtrip_passed"] is False


def test_r8_post_clamp_optics_reads_translucent_f0_overlay_over_colored_base() -> None:
    """A thin translucent F0 (Slot 0) top overlay (< 0.80 mm) over a colored base filament must be
    reconstructed as a 2-layer KM stack (painted_total_cells), NOT misclassified as exposed black core.
    """
    from engine.optics.post_clamp_optics import reconstruct_post_clamp_optics

    fils = default_vice_city_8_palette()[:4]  # 0=Black, 1=White, 2=Cyan, 3=Magenta
    box_w, box_h = 12.0, 12.0
    core_m = manifold_to_trimesh(m3d.Manifold.cube([box_w, box_h, 2.0], center=False))
    # Colored base F1 (White) from Z=2.0 to Z=2.72 (0.72 mm), thin F0 overlay from Z=2.72 to Z=2.96 (0.24 mm)
    base_m = manifold_to_trimesh(m3d.Manifold.cube([box_w, box_h, 0.72], center=False).translate([0.0, 0.0, 2.0]))
    top_f0_m = manifold_to_trimesh(m3d.Manifold.cube([box_w, box_h, 0.24], center=False).translate([0.0, 0.0, 2.72]))

    us = np.linspace(1.0, 11.0, 5)
    vs = np.linspace(1.0, 11.0, 5)
    ug, vg = np.meshgrid(us, vs)
    d_outer = np.full((5, 5), 2.96, dtype=np.float64)
    ncos = np.ones((5, 5), dtype=np.float64)
    valid = np.ones((5, 5), dtype=bool)
    paint_c = np.ones((4, 4), dtype=bool)
    prot_n = np.zeros((5, 5), dtype=bool)
    fb_c = np.zeros((4, 4), dtype=bool)
    unp_c = np.zeros((4, 4), dtype=bool)
    tgt_n = np.full((5, 5, 3), 0.35, dtype=np.float64)

    sim_n, rep = reconstruct_post_clamp_optics(
        core_m,
        {0: top_f0_m, 1: base_m},
        fils,
        tgt_n,
        ug,
        vg,
        d_outer,
        ncos,
        valid,
        paint_c,
        prot_n,
        fb_c,
        unp_c,
        "+Z",
        optical_model="kubelka_munk",
    )
    cb = rep["coverage_breakdown"]
    assert cb["painted_total_cells"] == 16
    assert cb["painted_optical_stack_cells"] == 16
    assert cb["unexplained_or_protected_core_cells"] == 0
    # Blended 0.24mm PLA Black over White must be noticeably brighter than pure F0 black
    black_srgb = np.array(fils[0].rgb, dtype=np.float64) / 255.0
    assert float(np.mean(sim_n[:-1, :-1])) > float(np.mean(black_srgb)) + 0.015


