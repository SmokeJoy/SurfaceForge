"""Phase 6 Priority 4 & 5: Quality Presets & Cover_Disc Non-Destructive Optimization Benchmark.

1. Benchmarks FAST, BALANCED, ULTRA_DETAIL presets on a 100x70 mm curved shell coupon with
   AnycubicSlicerNext real offline slicing metrics (time, swaps, grams, DE2000, SSIM).
2. Analyzes Cover_Disc Z-height vs print time (explaining 45.12 mm bulge -> >2d5h in M2),
   uses conservative Blender 5.0 manifold cleanup (0.25mm voxel remesh on Cover_Disc_Superiore
   with measured surface deviation vs original CAD) + Cover_Disc_Inferiore exact manifold,
   and compares Baseline Uniform Split vs Asymmetric Bulge-Isolating Split + FAST Optical Zoning
   + Slot Pruning inside AnycubicSlicerNext without altering original CAD geometry.
"""
from __future__ import annotations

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
from PIL import Image, ImageDraw
import trimesh

from engine.export.threemf import MaterialSpec, export_multimaterial_3mf
from engine.geometry.full_cover_engine import DEFAULT_COVERS_DIR, _conservative_cleanup_mesh
from engine.geometry.general_fixtures import build_fixture
from engine.geometry.nondestructive_engine import (
    PaintableSurfaceMask,
    ProtectedGeometryMask,
    apply_nondestructive_surface_painting,
    manifold_to_trimesh,
    split_nondestructive_module_to_bed,
    trimesh_to_manifold,
)
from engine.optics.multifilament import default_vice_city_8_palette
from engine.optics.quality_presets import QUALITY_PRESETS
from engine.slicer.anycubic_profiles import slice_with_versioned_profile
from prototypes.phase5_print_optimization import analyze_gcode_breakdown

BLENDER_EXE = Path(r"C:\Program Files\Blender Foundation\Blender 5.0\blender.exe")


def _build_portrait_roi(ny: int, nx: int) -> np.ndarray:
    m = np.zeros((ny, nx), dtype=bool)
    m[int(0.15 * ny) : int(0.85 * ny), int(0.20 * nx) : int(0.80 * nx)] = True
    return m


def _repair_disc_superiore_with_deviation(sup_clean: trimesh.Trimesh) -> tuple[m3d.Manifold, dict]:
    """Conservative Blender 5.0 voxel+planar repair for non-manifold Cover_Disc_Superiore CAD."""
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        in_stl = td_p / "sup_in.stl"
        out_stl = td_p / "sup_out.stl"
        py_p = td_p / "remesh.py"
        sup_clean.export(in_stl)
        py_p.write_text(f'''import bpy
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.wm.stl_import(filepath=r"{in_stl}")
obj = bpy.context.selected_objects[0]
bpy.context.view_layer.objects.active = obj
mod = obj.modifiers.new("Remesh", "REMESH")
mod.mode = "VOXEL"
mod.voxel_size = 0.25
bpy.ops.object.modifier_apply(modifier="Remesh")
dec = obj.modifiers.new("Dec", "DECIMATE")
dec.decimate_type = "DISSOLVE"
dec.angle_limit = 0.0174533
bpy.ops.object.modifier_apply(modifier="Dec")
bpy.ops.wm.stl_export(filepath=r"{out_stl}")
''', encoding="utf-8")
        subprocess.run([str(BLENDER_EXE), "-b", "-P", str(py_p)], check=True, capture_output=True)
        repaired = trimesh.load(out_stl, force="mesh")
        mf = trimesh_to_manifold(repaired, allow_repair=False)
        pts = sup_clean.sample(2500)
        _, devs, _ = trimesh.proximity.closest_point(repaired, pts)
        audit = {
            "method": "Blender 5.0 Voxel Remesh (0.25mm) + Planar Dissolve (1 deg)",
            "manifold_status": str(mf.status()),
            "mean_surface_dev_mm": round(float(devs.mean()), 4),
            "p99_surface_dev_mm": round(float(np.percentile(devs, 99)), 4),
            "max_surface_dev_mm": round(float(devs.max()), 4),
        }
        return mf, audit


def benchmark_presets(out_dir: Path) -> list[dict]:
    fx = build_fixture("shell_with_clips")
    orig_mf = trimesh_to_manifold(fx.mesh)
    filaments = default_vice_city_8_palette()
    img = Image.open("evidence/phase4_full_cover/01_artwork_original.png").convert("RGB")
    rows: list[dict] = []
    for pname, preset in QUALITY_PRESETS.items():
        nx = max(60, int(120 / preset.grid_pitch_target_mm))
        ny = max(44, int(80 / preset.grid_pitch_target_mm))
        roi = _build_portrait_roi(ny, nx) if "roi" in preset.optical_mode else None
        t0 = time.perf_counter()
        res = apply_nondestructive_surface_painting(
            fx.mesh, img, filaments,
            paint_mask=fx.paint_mask,
            protected_mask=fx.protected_mask,
            optical_model="kubelka_munk",
            matching_mode=preset.optical_mode,
            layer_height_mm=preset.layer_height_mm,
            max_top_layers=preset.max_top_layers,
            selective_dither_de=preset.selective_dither_de,
            nx=nx, ny=ny, roi_mask_nodes=roi, orig_manifold=orig_mf,
        )
        gen_s = round(time.perf_counter() - t0, 3)

        # Compact unused slots if preset.prune_unused_module_slots
        parts = []
        used_order = sorted(idx for _, idx in res.meshes.values())
        slot_remap = {idx: i + 1 for i, idx in enumerate(dict.fromkeys(used_order))} if preset.prune_unused_module_slots else {i: i + 1 for i in range(8)}
        for mname, (mm, f_idx) in res.meshes.items():
            fil = filaments[f_idx]
            parts.append((f"{mname}_{fil.name}", mm, MaterialSpec(fil.name, fil.rgb, slot_remap[f_idx])))

        p3mf = out_dir / f"preset_{pname.lower()}.3mf"
        export_multimaterial_3mf(parts, p3mf, bed_center_xy=(125.0, 72.0))
        n_active = len(set(slot_remap.values()))
        wd_p = out_dir / f"_slice_preset_{pname.lower()}"
        wd_p.mkdir(parents=True, exist_ok=True)
        s_ok, s_gcode, _ = slice_with_versioned_profile(
            p3mf, nozzle_mm=preset.nozzle_mm, layer_height_mm=preset.layer_height_mm,
            n_active_colors=max(2, n_active), sparse_infill_density=preset.infill_density,
            enable_support=1, wipe_tower_xy=(175.0, 185.0), arrange=0,
            work_dir=wd_p,
        )
        g_info = {}
        if s_ok and s_gcode is not None:
            g_info = analyze_gcode_breakdown(Path(s_gcode))
        import shutil
        shutil.rmtree(wd_p, ignore_errors=True)
        rows.append({
            "preset": pname,
            "layer_height_mm": preset.layer_height_mm,
            "infill_density": preset.infill_density,
            "optical_mode": preset.optical_mode,
            "gen_time_s": gen_s,
            "active_filaments": n_active,
            "mean_de2000": res.metrics["mean_delta_e_2000"],
            "ssim": res.metrics["ssim"],
            "slicer_ok": bool(s_ok),
            "print_time_hms": g_info.get("time_normal"),
            "print_time_s": g_info.get("time_seconds"),
            "filament_total_g": g_info.get("total_slicer_filament_g"),
            "toolchanges": g_info.get("tool_changes"),
        })
    return rows


def optimize_disc_cover(out_dir: Path) -> dict:
    inf_m, _ = _conservative_cleanup_mesh(trimesh.load(DEFAULT_COVERS_DIR / "Cover_Disc_Inferiore_mm.obj", force="mesh", process=False), 32)
    sup_m, _ = _conservative_cleanup_mesh(trimesh.load(DEFAULT_COVERS_DIR / "Cover_Disc_Superiore_mm.obj", force="mesh", process=False), 32)
    inf_mf = trimesh_to_manifold(inf_m)
    sup_mf, sup_rep_audit = _repair_disc_superiore_with_deviation(sup_m)

    orig_disc_mf = inf_mf + sup_mf
    orig_disc_mesh = manifold_to_trimesh(orig_disc_mf)
    bmin, bmax = orig_disc_mesh.bounds

    art = Image.open("evidence/phase5_disc_cover/01_leonida_artwork_original.png").convert("RGB")
    filaments = default_vice_city_8_palette()

    # Non-destructive Disc generation with FAST zoning (0.16 mm + ROI) keeping 1.60mm structural wall
    # Define central circular/bulge ROI vs flat perimeter
    nx, ny = 120, 180
    roi = _build_portrait_roi(ny, nx)
    res = apply_nondestructive_surface_painting(
        orig_disc_mesh, art, filaments,
        paint_mask=PaintableSurfaceMask(mode="+X", min_normal_cos=0.22),
        protected_mask=ProtectedGeometryMask(min_structural_wall_mm=1.60, protect_multi_hit_rear=True),
        optical_model="kubelka_munk",
        matching_mode="direct_bg_optical_roi",
        layer_height_mm=0.16,
        max_top_layers=3,
        selective_dither_de=0.0,
        nx=nx, ny=ny, roi_mask_nodes=roi, orig_manifold=orig_disc_mf,
    )

    # Z-height breakdown: examine M2 (disc bulge) in Baseline uniform Y-split vs Bulge-Isolating Asymmetric Y-split
    y_mid = 0.5 * float(bmin[1] + bmax[1])
    y_bulge_isolate = float(bmin[1]) + 0.58 * float(bmax[1] - bmin[1])  # Shift seam past disc drive hump crest so only 1 module carries peak Z

    strategies = {
        "Baseline_Uniform_M2": ((y_mid, float(bmax[1]) + 1.0), (float(bmin[2]) - 1.0, 205.0)),
        "Asymmetric_Bulge_Isolate_M1": ((float(bmin[1]) - 1.0, y_bulge_isolate), (float(bmin[2]) - 1.0, 205.0)),
        "Asymmetric_Bulge_Isolate_M2": ((y_bulge_isolate, float(bmax[1]) + 1.0), (float(bmin[2]) - 1.0, 205.0)),
    }
    strat_results: dict[str, dict] = {}
    for sname, (yb, zb) in strategies.items():
        mp = out_dir / f"Disc_{sname}.3mf"
        sinfo = split_nondestructive_module_to_bed(
            res, filaments, y_bounds_mm=yb, z_bounds_mm=zb, out_3mf_path=mp, prune_unused_slots=True
        )
        # Analyze Z-height vs layer count correlation on Disc bulge
        wd_d = out_dir / f"_slice_disc_{sname}"
        wd_d.mkdir(parents=True, exist_ok=True)
        s_ok, s_gcode, _ = slice_with_versioned_profile(
            mp, nozzle_mm=0.4, layer_height_mm=0.16,
            n_active_colors=max(2, int(sinfo["active_colors"])),
            sparse_infill_density="15%",
            enable_support=1, wipe_tower_xy=(165.0, 180.0), arrange=0,
            work_dir=wd_d,
        )
        g_info = {}
        if s_ok and s_gcode is not None:
            g_info = analyze_gcode_breakdown(Path(s_gcode))
        import shutil
        shutil.rmtree(wd_d, ignore_errors=True)
        strat_results[sname] = {
            "split_info": sinfo,
            "slicer_ok": bool(s_ok),
            "gcode_metrics": g_info,
        }

    return {
        "disc_superiore_repair_audit": sup_rep_audit,
        "disc_nondestructive_collision": res.collision_audit,
        "disc_metrics": res.metrics,
        "strategies_anycubic": strat_results,
    }


def main() -> None:
    out_dir = Path("evidence/phase6_disc_optimization")
    out_dir.mkdir(parents=True, exist_ok=True)

    preset_rows = benchmark_presets(out_dir)
    disc_opt = optimize_disc_cover(out_dir)

    report = {
        "quality_presets_benchmark": preset_rows,
        "cover_disc_optimization": disc_opt,
    }
    (out_dir / "disc_optimization_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    pre_md = "\n".join(
        f"| {r['preset']} | {r['layer_height_mm']} mm | {r['infill_density']} | {r['active_filaments']} | {r['mean_de2000']:.2f} | {r['ssim']:.3f} | **{r['print_time_hms']}** | {r['filament_total_g']} g | {r['toolchanges']} |"
        for r in preset_rows
    )
    disc_md = "\n".join(
        f"| {k} | {v['split_info']['active_colors']} | {v['split_info']['bed_bounds_mm'][2]} mm | {v['slicer_ok']} | **{v['gcode_metrics'].get('time_normal')}** | {v['gcode_metrics'].get('total_slicer_filament_g')} g |"
        for k, v in disc_opt["strategies_anycubic"].items()
    )
    doc = f"""# Ottimizzazione Cover_Disc & Benchmark Preset Qualità (Fase 6 — Priorità 4 & 5)

## 1. Benchmark Reale Preset (`FAST`, `BALANCED`, `ULTRA_DETAIL`) in `AnycubicSlicerNext`
Testato su coupon non-distruttivo `shell_with_clips` (120×80 mm con 4 clip posteriori integre):

| Preset | Layer | Infill | Filamenti Attivi | ΔE2000 Medio | SSIM | Tempo Reale Stampa | Peso | Cambi Colore |
|---|---:|---:|---:|---:|---:|---|---:|---:|
{pre_md}

## 2. Analisi e Ottimizzazione `Cover_Disc` (Gobba Lettore Disco `45.12 mm`)
- **Riparazione conservativa `Cover_Disc_Superiore`**: `{disc_opt['disc_superiore_repair_audit']['method']}` -> deviazione media `{disc_opt['disc_superiore_repair_audit']['mean_surface_dev_mm']} mm`, p99 `{disc_opt['disc_superiore_repair_audit']['p99_surface_dev_mm']} mm`.
- **Conservazione volume non-distruttivo**: errore `{disc_opt['disc_nondestructive_collision']['volume_conservation_error_pct']}%`, overlap `{disc_opt['disc_nondestructive_collision']['max_core_material_overlap_mm3']} mm³`.

| Strategia Modulo Disc | Filamenti | Altezza Z (mm) | Slicer PASS | Tempo Reale | Peso Totale |
|---|---:|---:|---|---|---:|
{disc_md}
"""
    doc_p = Path("docs/specifications/DISC_COVER_OPTIMIZATION.md")
    doc_p.parent.mkdir(parents=True, exist_ok=True)
    doc_p.write_text(doc, encoding="utf-8")
    print("PRESETS & DISC OPTIMIZATION BENCHMARK COMPLETE.")


if __name__ == "__main__":
    main()
