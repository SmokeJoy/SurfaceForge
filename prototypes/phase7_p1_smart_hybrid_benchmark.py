"""Phase 7 P1 Benchmark: P0_BASELINE vs SMART_QUALITY / SMART_BALANCED / SMART_FAST on public demo assets.

Slicing ALL 4 profiles offline through AnycubicSlicerNext.exe across ALL split modules, requiring
dialect_supported + metrics_valid + verify_gcode_model_slots passed for slicer_offline['ok']=True,
separating estimated vs offline-validated Pareto frontiers, enforcing global degradation bounds for
default recommendation, and exporting nozzle-effective (0.4 mm) comparative visual PNGs.
"""
from __future__ import annotations

import json
from pathlib import Path
import re
import shutil
import sys
import tempfile

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter
import trimesh

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.geometry.nondestructive_engine import (
    PaintableSurfaceMask,
    ProtectedGeometryMask,
    apply_nondestructive_surface_painting,
    split_nondestructive_assembly_to_bed,
)
from engine.optics.multifilament import default_vice_city_8_palette
from engine.optics.roi import ExplicitRoiRegion
from engine.optics.smart_hybrid import SMART_HYBRID_CANDIDATES, extract_pareto_nondominated
from engine.slicer.anycubic_profiles import ANYCUBIC_EXE, slice_with_versioned_profile, verify_gcode_model_slots
from prototypes.phase5_print_optimization import analyze_gcode_breakdown


OUT_DIR = ROOT / "evidence" / "phase7_p1_smart_hybrid"
OUT_JSON = OUT_DIR / "p1_pareto_benchmark.json"


def _parse_duration_s(raw: object) -> int | None:
    if not raw or str(raw).strip().upper() == "UNKNOWN":
        return None
    matches = re.findall(r"(\d+)\s*([dhms])", str(raw).lower())
    if not matches:
        return None
    mult = {"d": 86400, "h": 3600, "m": 60, "s": 1}
    return sum(int(v) * mult[u] for v, u in matches)


def _fmt_hms(seconds: int) -> str:
    sec = max(0, int(seconds))
    d, rem = divmod(sec, 86400)
    h, rem = divmod(rem, 3600)
    m, s = divmod(rem, 60)
    if d > 0:
        return f"{d}d {h}h {m:02d}m {s:02d}s"
    if h > 0:
        return f"{h}h {m:02d}m {s:02d}s"
    return f"{m}m {s:02d}s"


def _save_nozzle_effective_preview(
    srgb_nodal: np.ndarray,
    out_path: Path,
    pitch_mm: float = 1.6,
    nozzle_mm: float = 0.4,
    scale_px: int = 5,
) -> Image.Image:
    """Render post-clamp preview at physical nozzle-spot resolution (0.4 mm PSF blur + flipud)."""
    sigma_cells = max(0.25, (nozzle_mm * 0.55) / max(pitch_mm, 0.1))
    blurred = np.clip(gaussian_filter(np.clip(srgb_nodal, 0.0, 1.0), sigma=(sigma_cells, sigma_cells, 0.0)), 0.0, 1.0)
    u8 = np.round(np.flipud(blurred) * 255.0).astype(np.uint8)
    img = Image.fromarray(u8, mode="RGB").resize((u8.shape[1] * scale_px, u8.shape[0] * scale_px), Image.Resampling.BICUBIC)
    img.save(out_path)
    return img


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    mesh = trimesh.load(ROOT / "examples" / "shell_with_clips_fixture.stl", force="mesh")
    img = Image.open(ROOT / "examples" / "demo_sunset_geometric_artwork.png").convert("RGB")
    fils = default_vice_city_8_palette()
    phys_slots = list(range(1, len(fils) + 1))
    roi = [ExplicitRoiRegion(name="CentralSubject", shape="rect", points=[[0.25, 0.25], [0.75, 0.75]])]
    pmask = PaintableSurfaceMask(mode="+Z", min_normal_cos=0.25)
    prot_mask = ProtectedGeometryMask(min_structural_wall_mm=1.60, protect_multi_hit_rear=True)

    rows = []
    preview_panels: list[tuple[str, Image.Image]] = []
    work_root = Path(tempfile.mkdtemp(prefix="sf_p1_bench_"))
    try:
        for idx, name in enumerate(("P0_BASELINE", "SMART_QUALITY", "SMART_BALANCED", "SMART_FAST")):
            cfg = SMART_HYBRID_CANDIDATES[name]
            mode = "hybrid" if name == "P0_BASELINE" else "smart_hybrid"
            res = apply_nondestructive_surface_painting(
                mesh,
                img,
                fils,
                paint_mask=pmask,
                protected_mask=prot_mask,
                optical_model="kubelka_munk",
                matching_mode=mode,
                layer_height_mm=0.12,
                max_top_layers=5,
                selective_dither_de=cfg.roi_dither_de,
                nx=72,
                ny=56,
                roi_regions=roi,
                roi_coord_space="image",
                smart_hybrid_config=cfg,
            )
            if idx == 0:
                orig_img_p = OUT_DIR / "01_original_target.png"
                orig_panel = _save_nozzle_effective_preview(res.target_srgb, orig_img_p, pitch_mm=1.6, nozzle_mm=0.4)
                preview_panels.append(("01 Original Target", orig_panel))

            sim_img_p = OUT_DIR / f"{idx + 2:02d}_post_clamp_{name}.png"
            sim_panel = _save_nozzle_effective_preview(res.simulated_srgb, sim_img_p, pitch_mm=1.6, nozzle_mm=0.4)
            preview_panels.append((f"{name} (nozzle 0.4mm eff.)", sim_panel))

            pc = res.post_clamp_optics
            lc = res.layer_cost_estimate
            g_de = float(pc["global_valid_surface"]["mean_delta_e_2000"])
            roi_blk = pc.get("roi_post_clamp")
            roi_de = float(roi_blk["mean_delta_e_2000"]) if isinstance(roi_blk, dict) else g_de

            row: dict[str, object] = {
                "name": name,
                "matching_mode": mode,
                "gate_passed": bool(res.gate_passed),
                "roi_or_global_delta_e": round(roi_de, 4),
                "roi_delta_e_2000": round(float(roi_blk["mean_delta_e_2000"]), 4) if isinstance(roi_blk, dict) else None,
                "global_delta_e": round(g_de, 4),
                "global_ssim": float(pc["global_valid_surface"]["ssim"]),
                "estimated_total_swaps": int(lc["estimated_total_swaps"]),
                "estimated_intra_layer_swaps": int(lc["estimated_intra_layer_swaps"]),
                "estimated_inter_layer_swaps": int(lc["estimated_inter_layer_swaps"]),
                "estimated_flush_waste_mm3": float(lc["estimated_flush_waste_mm3"]),
                "estimated_flush_waste_g": float(lc["estimated_flush_waste_g"]),
                "estimated_swap_time_s": float(lc["estimated_swap_time_s"]),
                "active_slots_model": list(lc["active_slots_overall"]),
                "post_clamp_coverage": dict(pc["coverage_breakdown"]),
                "solve_time_s": res.solve_time_s,
                "preview_png": str(sim_img_p.relative_to(ROOT).as_posix()),
            }

            if res.gate_passed and ANYCUBIC_EXE is not None and Path(ANYCUBIC_EXE).is_file():
                exp_dir = work_root / f"export_{name}"
                split = split_nondestructive_assembly_to_bed(
                    res, fils, exp_dir, paint_axis="+Z", auto_split=True, physical_slots=phys_slots
                )
                mods = list(split["modules"])
                mod_reports = []
                all_mods_ok = len(mods) > 0
                for m_idx, mod in enumerate(mods):
                    ok, gcode, info = slice_with_versioned_profile(
                        Path(mod["threemf_path"]),
                        nozzle_mm=0.4,
                        layer_height_mm=0.12,
                        n_active_colors=len(phys_slots),
                        physical_slots=phys_slots,
                        bay_capacity=max(phys_slots),
                        sparse_infill_density="25%",
                        enable_support=1,
                        wipe_tower_xy=tuple(mod["wipe_tower_xy"]),
                        arrange=0,
                        work_dir=work_root / f"slice_{name}_m{m_idx + 1}",
                    )
                    if not ok or gcode is None:
                        all_mods_ok = False
                        mod_reports.append({"module": m_idx + 1, "ok": False, "info": info})
                        continue
                    bd = analyze_gcode_breakdown(gcode)
                    vslot = verify_gcode_model_slots(bd, list(info.get("used_physical_slots") or []), phys_slots)
                    m_sec = _parse_duration_s(bd.get("time_normal"))
                    m_ok = bool(bd.get("dialect_supported") and bd.get("metrics_valid") and vslot["passed"])
                    if not m_ok:
                        all_mods_ok = False
                    mod_reports.append({
                        "module": m_idx + 1,
                        "ok": m_ok,
                        "time_normal": bd.get("time_normal"),
                        "time_seconds": m_sec,
                        "total_slicer_filament_g": bd.get("total_slicer_filament_g"),
                        "tool_changes": bd.get("tool_changes"),
                        "waste_total_g": bd.get("waste_total_g"),
                        "actual_model_extruded_slots": vslot["actual_model_extruded_slots"],
                        "slot_verification_passed": vslot["passed"],
                        "dialect_status": bd.get("dialect_status"),
                    })

                if all_mods_ok:
                    all_secs = [m["time_seconds"] for m in mod_reports]
                    tot_s = int(sum(all_secs)) if all(s is not None for s in all_secs) else None
                    tot_swaps = int(sum(int(m["tool_changes"] or 0) for m in mod_reports))
                    tot_g = round(sum(float(m["total_slicer_filament_g"] or 0.0) for m in mod_reports), 2)
                    tot_waste = round(sum(float(m["waste_total_g"] or 0.0) for m in mod_reports), 2)
                    row["slicer_offline"] = {
                        "ok": True,
                        "module_count": len(mod_reports),
                        "time_normal": _fmt_hms(tot_s) if tot_s is not None else "UNKNOWN",
                        "time_seconds": tot_s,
                        "total_slicer_filament_g": tot_g,
                        "tool_changes": tot_swaps,
                        "waste_total_g": tot_waste,
                        "slot_verification_passed": True,
                        "dialect_status": "SUPPORTED",
                        "modules": mod_reports,
                    }
                    row["slicer_tool_changes"] = tot_swaps
                    row["slicer_time_seconds"] = tot_s
                else:
                    row["slicer_offline"] = {"ok": False, "module_count": len(mod_reports), "modules": mod_reports}
            rows.append(row)

        # Build side-by-side comparison sheet PNG
        if preview_panels:
            pw, ph = preview_panels[0][1].size
            cols = 3
            n_rows = int(np.ceil(len(preview_panels) / cols))
            sheet = Image.new("RGB", (cols * pw, n_rows * (ph + 26)), (20, 23, 31))
            draw = ImageDraw.Draw(sheet)
            for idx, (label, pim) in enumerate(preview_panels):
                rr, cc = divmod(idx, cols)
                x0, y0 = cc * pw, rr * (ph + 26)
                sheet.paste(pim, (x0, y0 + 24))
                draw.text((x0 + 8, y0 + 6), label, fill=(220, 235, 250))
            sheet.save(OUT_DIR / "06_visual_comparison_sheet.png")

        # Separate estimated vs validated-offline Pareto frontiers explicitly
        est_pareto = extract_pareto_nondominated(
            rows,
            objective_keys=("roi_or_global_delta_e", "global_delta_e", "estimated_total_swaps"),
        )
        for r in est_pareto:
            r["is_estimated_pareto_nondominated"] = r["is_pareto_nondominated"]

        val_input = [
            {**r, "gate_passed": bool(r.get("gate_passed") and r.get("slicer_offline", {}).get("ok"))}
            for r in est_pareto
        ]
        val_pareto = extract_pareto_nondominated(
            val_input,
            objective_keys=("roi_or_global_delta_e", "global_delta_e", "slicer_tool_changes", "slicer_time_seconds"),
        )
        for r, vr in zip(est_pareto, val_pareto):
            r["is_validated_offline_pareto_nondominated"] = vr["is_pareto_nondominated"]
            r["validated_offline_dominated_by"] = vr["dominated_by"]

        base = next(r for r in est_pareto if r["name"] == "P0_BASELINE")
        max_global_de_guard = 4.5
        for r in est_pareto:
            r["delta_swaps_est_vs_p0"] = int(r["estimated_total_swaps"]) - int(base["estimated_total_swaps"])
            r["delta_roi_de_vs_p0"] = round(float(r["roi_or_global_delta_e"]) - float(base["roi_or_global_delta_e"]), 4)
            r["delta_global_de_vs_p0"] = round(float(r["global_delta_e"]) - float(base["global_delta_e"]), 4)
            r["global_de_within_guard"] = bool(r["delta_global_de_vs_p0"] <= max_global_de_guard)
            if not r["global_de_within_guard"]:
                r["degradation_warning"] = "HIGH_BACKGROUND_DEGRADATION_OPT_IN"
            if r.get("slicer_offline", {}).get("ok") and base.get("slicer_offline", {}).get("ok"):
                r["slicer_delta_swaps_vs_p0"] = int(r["slicer_offline"]["tool_changes"]) - int(base["slicer_offline"]["tool_changes"])
                if r["slicer_offline"].get("time_seconds") and base["slicer_offline"].get("time_seconds"):
                    r["slicer_delta_time_s_vs_p0"] = int(r["slicer_offline"]["time_seconds"]) - int(base["slicer_offline"]["time_seconds"])

        guarded_smart = [
            r for r in est_pareto
            if r["name"] != "P0_BASELINE" and r["global_de_within_guard"] and r.get("is_validated_offline_pareto_nondominated")
        ]
        recommended = guarded_smart[-1]["name"] if guarded_smart else "SMART_QUALITY"

        out = {
            "demo_model": "examples/shell_with_clips_fixture.stl",
            "demo_artwork": "examples/demo_sunset_geometric_artwork.png",
            "layer_height_mm": 0.12,
            "nozzle_mm": 0.4,
            "calibration_source": "simulated_literature_prior_not_measured",
            "slicer_mode": "ESTIMATED_SLICER_OFFLINE (AnycubicSlicerNext.exe, zero machine dispatch, zero physical print)",
            "global_degradation_guard_delta_e": max_global_de_guard,
            "recommended_default_profile": recommended,
            "visual_comparison_sheet": "evidence/phase7_p1_smart_hybrid/06_visual_comparison_sheet.png",
            "candidates": est_pareto,
        }
        OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(json.dumps(out, indent=2))
    finally:
        shutil.rmtree(work_root, ignore_errors=True)


if __name__ == "__main__":
    main()
