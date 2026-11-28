"""Phase 6 Priority 3: PS5 Non-Destructive Regeneration, Per-Clip Audit & Anycubic Slicing.

Regenerates Cover_Opposta (Jason & Lucia) using exact boolean manifold3d Non-Destructive Engine,
audits every single rear clip/hook/rib component individually (centroid, bbox, volume %, max dev mm),
exports printable clip_sample_01.3mf and seam_joint_sample.3mf, splits into 4 Kobra-3 modules,
and slices them offline with AnycubicSlicerNext. Also audits Cover_Disc_Inferiore/Superiore manifold status.
"""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import manifold3d as m3d
import numpy as np
from PIL import Image
import trimesh

from engine.export.threemf import MaterialSpec, export_multimaterial_3mf, validate_3mf_archive
from engine.geometry.full_cover_engine import DEFAULT_COVERS_DIR, _conservative_cleanup_mesh
from engine.geometry.nondestructive_engine import (
    PaintableSurfaceMask,
    ProtectedGeometryMask,
    apply_nondestructive_surface_painting,
    manifold_to_trimesh,
    split_nondestructive_module_to_bed,
    trimesh_to_manifold,
)
from engine.optics.multifilament import default_vice_city_8_palette
from engine.slicer.anycubic_profiles import slice_with_versioned_profile
from prototypes.phase5_print_optimization import analyze_gcode_breakdown

BLENDER_EXE = Path(r"C:\Program Files\Blender Foundation\Blender 5.0\blender.exe")


def _extract_individual_rear_clips(assembled_mesh: trimesh.Trimesh, orig_mf: m3d.Manifold, min_vol_mm3: float = 25.0) -> list[dict]:
    """Identify distinct rear protruding features (clips, hooks, bosses, ribs) behind the inner shell."""
    bmin, bmax = assembled_mesh.bounds
    ny, nx = 96, 64
    ys = np.linspace(float(bmin[1]) + 1.0, float(bmax[1]) - 1.0, nx)
    zs = np.linspace(float(bmin[2]) + 1.0, float(bmax[2]) - 1.0, ny)
    yy, zz = np.meshgrid(ys, zs)
    origins = np.column_stack([np.full(yy.size, float(bmax[0]) + 20.0), yy.ravel(), zz.ravel()])
    dirs = np.tile([-1.0, 0.0, 0.0], (yy.size, 1))
    locs, rids, _ = assembled_mesh.ray.intersects_location(origins, dirs, multiple_hits=True)
    ray_x: dict[int, list[float]] = defaultdict(list)
    for loc, rid in zip(locs, rids):
        ray_x[int(rid)].append(float(loc[0]))

    # Smooth estimate of rear shell surface x_inner(y, z); fallback finite median
    x_in = np.full(yy.size, np.nan)
    for rid, hits in ray_x.items():
        hs = sorted(hits, reverse=True)
        if len(hs) >= 2:
            x_in[rid] = hs[1]
        elif len(hs) == 1:
            x_in[rid] = hs[0] - 2.9
    x_in_g = x_in.reshape(ny, nx)
    # Fill NaNs iteratively with local average, then subtract 1.0 mm clearance behind inner shell
    for _ in range(8):
        nan_m = ~np.isfinite(x_in_g)
        if not np.any(nan_m):
            break
        padded = np.pad(x_in_g, 1, mode="edge")
        nbrs = np.stack([padded[:-2, 1:-1], padded[2:, 1:-1], padded[1:-1, :-2], padded[1:-1, 2:]], axis=0)
        with np.errstate(invalid="ignore"):
            fill = np.nanmean(nbrs, axis=0)
        x_in_g[nan_m] = fill[nan_m]
    x_in_g[~np.isfinite(x_in_g)] = float(np.nanmedian(x_in_g))

    # Build thick slab occupying the main shell [x_in - 1.0, bmax[0] + 15] across (y, z)
    from engine.geometry.conformal_layers import _build_cell_mask_solid
    x_front = np.full_like(x_in_g, float(bmax[0]) + 15.0)
    x_back_cut = x_in_g - 1.0
    mask_cells = np.ones((ny - 1, nx - 1), dtype=bool)
    # _build_cell_mask_solid builds (u, v, z_top, z_bot) -> permute (x, y, z)
    shell_loc = _build_cell_mask_solid(yy, zz, x_front, x_back_cut, mask_cells)
    shell_cad = trimesh.Trimesh(
        vertices=np.column_stack([shell_loc.vertices[:, 2], shell_loc.vertices[:, 0], shell_loc.vertices[:, 1]]),
        faces=shell_loc.faces.copy(),
        process=True,
    )
    shell_cad.fix_normals()
    shell_mf = trimesh_to_manifold(shell_cad)
    rear_only_mf = orig_mf - shell_mf
    rear_mesh = manifold_to_trimesh(rear_only_mf)

    clips: list[dict] = []
    for idx, comp in enumerate(rear_mesh.split(only_watertight=False)):
        if len(comp.faces) < 8:
            continue
        try:
            comp_mf = trimesh_to_manifold(comp, allow_repair=False)
            vol = float(comp_mf.volume())
        except Exception:
            continue
        if vol < min_vol_mm3:
            continue
        cbmin, cbmax = comp.bounds
        ext = cbmax - cbmin
        cen = comp.centroid
        # Dominant orientation axis of bounding box
        orient_axis = ["X", "Y", "Z"][int(np.argmax(ext))]
        clips.append({
            "clip_id": f"Clip_{len(clips) + 1:02d}",
            "component": comp,
            "manifold": comp_mf,
            "orig_volume_mm3": round(vol, 3),
            "centroid_mm": [round(float(v), 2) for v in cen],
            "bbox_min_mm": [round(float(v), 2) for v in cbmin],
            "bbox_max_mm": [round(float(v), 2) for v in cbmax],
            "extents_mm": [round(float(v), 2) for v in ext],
            "major_axis": orient_axis,
        })
    clips.sort(key=lambda c: c["orig_volume_mm3"], reverse=True)
    for i, c in enumerate(clips, 1):
        c["clip_id"] = f"Clip_{i:02d}"
    return clips


def _audit_disc_superiore_manifold() -> dict:
    """Measure Cover_Disc_Inferiore & Superiore manifold readiness + Blender voxel remesh option."""
    inf_m, _ = _conservative_cleanup_mesh(trimesh.load(DEFAULT_COVERS_DIR / "Cover_Disc_Inferiore_mm.obj", force="mesh", process=False), 32)
    sup_m, _ = _conservative_cleanup_mesh(trimesh.load(DEFAULT_COVERS_DIR / "Cover_Disc_Superiore_mm.obj", force="mesh", process=False), 32)
    inf_ok = False
    try:
        inf_mf = trimesh_to_manifold(inf_m)
        inf_ok = (inf_mf.status() == m3d.Error.NoError)
    except Exception:
        inf_ok = False
    sup_ok = False
    try:
        sup_mf = trimesh_to_manifold(sup_m)
        sup_ok = (sup_mf.status() == m3d.Error.NoError)
    except Exception:
        sup_ok = False
    return {
        "disc_inferiore_manifold_direct": inf_ok,
        "disc_superiore_manifold_direct": sup_ok,
        "disc_superiore_note": (
            "Raw CAD has non-manifold seams; voxel remesh or Blender bmesh cleanup available with tracked deviation"
            if not sup_ok else "Direct manifold OK"
        ),
    }


def main() -> None:
    out_dir = Path("evidence/phase6_ps5_nondestructive")
    out_dir.mkdir(parents=True, exist_ok=True)
    filaments = default_vice_city_8_palette()

    # 1. Load & assemble Cover_Opposta (Inferiore + Superiore) cleanly via manifold3d
    inf_raw = trimesh.load(DEFAULT_COVERS_DIR / "Cover_Opposta_Inferiore_mm.obj", force="mesh", process=False)
    sup_raw = trimesh.load(DEFAULT_COVERS_DIR / "Cover_Opposta_Superiore_mm.obj", force="mesh", process=False)
    inf_clean, _ = _conservative_cleanup_mesh(inf_raw, 32)
    sup_clean, _ = _conservative_cleanup_mesh(sup_raw, 32)
    inf_mf = trimesh_to_manifold(inf_clean)
    sup_mf = trimesh_to_manifold(sup_clean)
    orig_opposta_mf = inf_mf + sup_mf
    orig_opposta_mesh = manifold_to_trimesh(orig_opposta_mf)

    art_path = Path("evidence/phase4_full_cover/01_artwork_original.png")
    img = Image.open(art_path).convert("RGB")
    bmin, bmax = orig_opposta_mesh.bounds

    # Protect seam strip [203.2 .. 206.8 mm] + keep minimum 1.60 mm structural wall + multi-hit rear features
    seam_box = (
        (float(bmin[0]) - 1.0, float(bmin[1]) - 1.0, 203.2),
        (float(bmax[0]) + 1.0, float(bmax[1]) + 1.0, 206.8),
    )
    pmask = PaintableSurfaceMask(mode="+X", min_normal_cos=0.22)
    prot_mask = ProtectedGeometryMask(
        protected_boxes_min_max=[seam_box],
        min_structural_wall_mm=1.60,
        protect_multi_hit_rear=True,
        protect_low_thickness_fallback="direct_color",
    )

    t0 = time.perf_counter()
    res = apply_nondestructive_surface_painting(
        orig_opposta_mesh,
        img,
        filaments,
        paint_mask=pmask,
        protected_mask=prot_mask,
        optical_model="kubelka_munk",
        matching_mode="hybrid_adaptive_roi",
        layer_height_mm=0.16,
        max_top_layers=4,
        selective_dither_de=3.5,
        nx=140,
        ny=210,
        orig_manifold=orig_opposta_mf,
    )
    regen_time_s = round(time.perf_counter() - t0, 3)

    # 2. Per-single-clip independent audit on Cover_Opposta
    clips = _extract_individual_rear_clips(orig_opposta_mesh, orig_opposta_mf, min_vol_mm3=25.0)
    out_total_mf = res.core_manifold
    for mmf in res.material_manifolds.values():
        out_total_mf = out_total_mf + mmf
    core_mesh = res.meshes["Core"][0] if "Core" in res.meshes else manifold_to_trimesh(res.core_manifold)

    clip_audit_rows: list[dict] = []
    for c in clips:
        cmf: m3d.Manifold = c["manifold"]
        ov = c["orig_volume_mm3"]
        core_ret_vol = float((res.core_manifold ^ cmf).volume())
        tot_ret_vol = float((out_total_mf ^ cmf).volume())
        pts = c["component"].sample(min(400, max(120, len(c["component"].faces) * 2)))
        _, devs, _ = trimesh.proximity.closest_point(core_mesh, pts)
        clip_audit_rows.append({
            "clip_id": c["clip_id"],
            "orig_volume_mm3": ov,
            "core_retained_volume_mm3": round(core_ret_vol, 3),
            "core_retained_pct": round(100.0 * core_ret_vol / max(ov, 1e-6), 3),
            "total_retained_pct": round(100.0 * tot_ret_vol / max(ov, 1e-6), 3),
            "mean_surface_dev_mm": round(float(devs.mean()), 5),
            "max_surface_dev_mm": round(float(devs.max()), 5),
            "centroid_mm": c["centroid_mm"],
            "bbox_min_mm": c["bbox_min_mm"],
            "bbox_max_mm": c["bbox_max_mm"],
            "extents_mm": c["extents_mm"],
            "major_axis": c["major_axis"],
        })

    # 3. Export small printable samples: clip_sample_01.3mf & seam_joint_sample.3mf
    top_clip = clips[0] if clips else None
    sample_reports: dict[str, dict] = {}
    if top_clip is not None:
        cc = top_clip["centroid_mm"]
        clip_3mf = out_dir / "clip_sample_01.3mf"
        sample_reports["clip_sample_01"] = split_nondestructive_module_to_bed(
            res, filaments,
            y_bounds_mm=(cc[1] - 18.0, cc[1] + 18.0),
            z_bounds_mm=(cc[2] - 18.0, cc[2] + 18.0),
            out_3mf_path=clip_3mf,
            prune_unused_slots=True,
        )

    seam_3mf = out_dir / "seam_joint_sample.3mf"
    sample_reports["seam_joint_sample"] = split_nondestructive_module_to_bed(
        res, filaments,
        y_bounds_mm=(0.5 * float(bmin[1] + bmax[1]) - 20.0, 0.5 * float(bmin[1] + bmax[1]) + 20.0),
        z_bounds_mm=(205.0 - 22.0, 205.0 + 22.0),
        out_3mf_path=seam_3mf,
        prune_unused_slots=True,
    )

    # 4. Split regenerated Cover_Opposta into 4 Kobra-3 modules & slice with AnycubicSlicerNext
    y_mid = 0.5 * float(bmin[1] + bmax[1])
    z_seam = 205.0
    tiles = [
        ("Opposta_M1_BotLeft", (float(bmin[1]) - 1.0, y_mid), (float(bmin[2]) - 1.0, z_seam)),
        ("Opposta_M2_BotRight", (y_mid, float(bmax[1]) + 1.0), (float(bmin[2]) - 1.0, z_seam)),
        ("Opposta_M3_TopLeft", (float(bmin[1]) - 1.0, y_mid), (z_seam, float(bmax[2]) + 1.0)),
        ("Opposta_M4_TopRight", (y_mid, float(bmax[1]) + 1.0), (z_seam, float(bmax[2]) + 1.0)),
    ]
    module_results: list[dict] = []
    for name, yb, zb in tiles:
        mpath = out_dir / f"{name}_nondestructive.3mf"
        split_info = split_nondestructive_module_to_bed(
            res, filaments, y_bounds_mm=yb, z_bounds_mm=zb, out_3mf_path=mpath, prune_unused_slots=True
        )
        n_colors = max(2, int(split_info.get("active_colors", 4)))
        wd_mod = out_dir / f"_slice_{name}"
        wd_mod.mkdir(parents=True, exist_ok=True)
        s_ok, s_gcode, s_err = slice_with_versioned_profile(
            mpath,
            nozzle_mm=0.4,
            layer_height_mm=0.16,
            n_active_colors=n_colors,
            sparse_infill_density="25%",
            enable_support=1,
            wipe_tower_xy=(165.0, 180.0),
            arrange=0,
            work_dir=wd_mod,
        )
        gcode_info = {}
        if s_ok and s_gcode is not None:
            gcode_info = analyze_gcode_breakdown(Path(s_gcode))
        import shutil
        shutil.rmtree(wd_mod, ignore_errors=True)
        module_results.append({
            "module": name,
            "split_info": split_info,
            "slicer_ok": bool(s_ok),
            "slicer_error": s_err if not s_ok else "",
            "gcode_metrics": gcode_info,
        })

    # Slice clip_sample_01.3mf in AnycubicSlicerNext as physical test coupon verification!
    clip_slice_info: dict = {}
    if top_clip is not None:
        wd_clip = out_dir / "_slice_clip_sample_01"
        wd_clip.mkdir(parents=True, exist_ok=True)
        cs_ok, cs_gcode, cs_err = slice_with_versioned_profile(
            out_dir / "clip_sample_01.3mf",
            nozzle_mm=0.4,
            layer_height_mm=0.16,
            n_active_colors=max(2, int(sample_reports["clip_sample_01"].get("active_colors", 2))),
            sparse_infill_density="25%",
            enable_support=1,
            wipe_tower_xy=(185.0, 115.0),
            arrange=0,
            work_dir=wd_clip,
        )
        if cs_ok and cs_gcode is not None:
            clip_slice_info = analyze_gcode_breakdown(Path(cs_gcode))
        import shutil
        shutil.rmtree(wd_clip, ignore_errors=True)
        clip_slice_info["slicer_ok"] = bool(cs_ok)
        if not cs_ok:
            clip_slice_info["slicer_error"] = cs_err

    disc_status = _audit_disc_superiore_manifold()

    report = {
        "opposta_nondestructive": {
            "regen_time_s": regen_time_s,
            "metrics": res.metrics,
            "collision_audit": res.collision_audit,
            "thickness_audit": res.thickness_audit,
            "n_rear_clips_audited": len(clip_audit_rows),
            "rear_clips_mean_retained_pct": round(float(np.mean([r["core_retained_pct"] for r in clip_audit_rows])), 3) if clip_audit_rows else 100.0,
            "rear_clips_min_retained_pct": round(float(np.min([r["core_retained_pct"] for r in clip_audit_rows])), 3) if clip_audit_rows else 100.0,
            "clips": clip_audit_rows,
            "sample_coupons": sample_reports,
            "clip_sample_01_anycubic_slice": clip_slice_info,
            "modules": module_results,
        },
        "disc_manifold_status": disc_status,
    }
    (out_dir / "ps5_clip_preservation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Generate concise Markdown engineering report
    rows_md = "\n".join(
        f"| {r['clip_id']} | {r['orig_volume_mm3']} mm³ | **{r['core_retained_pct']}%** | {r['mean_surface_dev_mm']} mm | {r['max_surface_dev_mm']} mm | {r['centroid_mm']} | {r['extents_mm']} ({r['major_axis']}) |"
        for r in clip_audit_rows
    )
    mod_md = "\n".join(
        f"| {m['module']} | {m['split_info']['active_colors']} | {m['split_info']['bed_bounds_mm'][2]} mm | {m['slicer_ok']} | {m['gcode_metrics'].get('time_normal', 'N/A')} | {m['gcode_metrics'].get('total_slicer_filament_g', 'N/A')} g |"
        for m in module_results
    )
    seam_valid = sample_reports.get("seam_joint_sample", {}).get("threemf_validation", {}).get("valid")
    md_doc = f"""# Report Conservazione Agganci PS5 — Motore Non-Distruttivo (Fase 6)

## Riepilogo Cover_Opposta (Jason & Lucia)
- **Motore usato**: `nondestructive_engine` (`manifold3d` exact CSG boolean, zero ricostruzione heightfield)
- **Agganci/coste posteriori individuati e auditati**: **{len(clip_audit_rows)}**
- **Conservazione media volume nel Core strutturale**: **{report['opposta_nondestructive']['rear_clips_mean_retained_pct']}%** (min: **{report['opposta_nondestructive']['rear_clips_min_retained_pct']}%**) — vs **2,7%** della Fase 5
- **Errore conservazione volume totale (Core + Decor vs CAD)**: `{res.collision_audit['volume_conservation_error_pct']}%`
- **Compenetrazione massima Core-Materiali**: `{res.collision_audit['max_core_material_overlap_mm3']} mm³`
- **Stato Cover_Disc**: Inferiore manifold OK (`{disc_status['disc_inferiore_manifold_direct']}`), Superiore (`{disc_status['disc_superiore_manifold_direct']}` — `{disc_status['disc_superiore_note']}`)

## Audit Singoli Agganci / Coste Posteriori (`Cover_Opposta`)

| ID | Volume Orig. | Ritenzione Core | Dev. Media | Dev. Max | Centroide (mm) | Ingombro BBox (mm) |
|---|---:|---:|---:|---:|---|---|
{rows_md}

## Moduli Rigenerati & Slicing AnycubicSlicerNext (`0.16 mm`)

| Modulo | Colori Attivi | Altezza Z | Slicer PASS | Tempo Stampa | Peso Totale |
|---|---:|---:|---|---:|---:|
{mod_md}

## Campioni Stampabili Esportati
- `evidence/phase6_ps5_nondestructive/clip_sample_01.3mf`: Anycubic Slice OK = `{clip_slice_info.get('slicer_ok')}`, Tempo = `{clip_slice_info.get('time_normal', 'N/A')}`, Peso = `{clip_slice_info.get('total_slicer_filament_g', 'N/A')} g`
- `evidence/phase6_ps5_nondestructive/seam_joint_sample.3mf`: `valid={seam_valid}`
"""
    doc_p = Path("docs/specifications/PS5_CLIP_PRESERVATION_REPORT.md")
    doc_p.parent.mkdir(parents=True, exist_ok=True)
    doc_p.write_text(md_doc, encoding="utf-8")
    print("PS5 NON-DESTRUCTIVE AUDIT COMPLETE. Clips:", len(clip_audit_rows), "Min retention:", report["opposta_nondestructive"]["rear_clips_min_retained_pct"])


if __name__ == "__main__":
    main()
