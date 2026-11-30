"""Phase 7 P1 Benchmark: P0_BASELINE vs SMART_QUALITY / SMART_BALANCED / SMART_FAST on public demo assets.

Compares post-clamp optics (from final CAD solids), exact Z-plane cross-section swap/waste estimates
(Manifold.slice), and real offline AnycubicSlicerNext.exe G-code metrics on identical geometry, artwork,
palette, nozzle, layer height, orientation, and profiles.
"""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys
import tempfile

from PIL import Image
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


OUT_JSON = ROOT / "evidence" / "phase7_p1_smart_hybrid" / "p1_pareto_benchmark.json"


def _parse_duration_s(raw: object) -> int | None:
    import re
    if not raw:
        return None
    matches = re.findall(r"(\d+)\s*([dhms])", str(raw).lower())
    if not matches:
        return None
    mult = {"d": 86400, "h": 3600, "m": 60, "s": 1}
    return sum(int(v) * mult[u] for v, u in matches)


def main() -> None:
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    mesh = trimesh.load(ROOT / "examples" / "shell_with_clips_fixture.stl", force="mesh")
    img = Image.open(ROOT / "examples" / "demo_sunset_geometric_artwork.png").convert("RGB")
    fils = default_vice_city_8_palette()
    phys_slots = list(range(1, len(fils) + 1))
    roi = [ExplicitRoiRegion(name="CentralSubject", shape="rect", points=[[0.25, 0.25], [0.75, 0.75]])]
    pmask = PaintableSurfaceMask(mode="+Z", min_normal_cos=0.25)
    prot_mask = ProtectedGeometryMask(min_structural_wall_mm=1.60, protect_multi_hit_rear=True)

    slice_targets = {"P0_BASELINE", "SMART_BALANCED", "SMART_FAST"}
    rows = []
    work_root = Path(tempfile.mkdtemp(prefix="sf_p1_bench_"))
    try:
        for name in ("P0_BASELINE", "SMART_QUALITY", "SMART_BALANCED", "SMART_FAST"):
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
                "estimated_flush_waste_g": float(lc["estimated_flush_waste_g"]),
                "estimated_swap_time_s": float(lc["estimated_swap_time_s"]),
                "active_slots_model": list(lc["active_slots_overall"]),
                "solve_time_s": res.solve_time_s,
            }

            if name in slice_targets and res.gate_passed and ANYCUBIC_EXE is not None and Path(ANYCUBIC_EXE).is_file():
                exp_dir = work_root / f"export_{name}"
                split = split_nondestructive_assembly_to_bed(
                    res, fils, exp_dir, paint_axis="+Z", auto_split=True, physical_slots=phys_slots
                )
                mod = split["modules"][0]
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
                    work_dir=work_root / f"slice_{name}",
                )
                if ok and gcode is not None:
                    bd = analyze_gcode_breakdown(gcode)
                    vslot = verify_gcode_model_slots(bd, list(info.get("used_physical_slots") or []), phys_slots)
                    row["slicer_offline"] = {
                        "ok": True,
                        "time_normal": bd.get("time_normal"),
                        "time_seconds": _parse_duration_s(bd.get("time_normal")),
                        "total_slicer_filament_g": bd.get("total_slicer_filament_g"),
                        "tool_changes": bd.get("tool_changes"),
                        "waste_total_g": bd.get("waste_total_g"),
                        "actual_model_extruded_slots": vslot["actual_model_extruded_slots"],
                        "slot_verification_passed": vslot["passed"],
                        "dialect_status": bd.get("dialect_status"),
                    }
                else:
                    row["slicer_offline"] = {"ok": False, "info": info}
            rows.append(row)

        pareto = extract_pareto_nondominated(rows)
        base = next(r for r in pareto if r["name"] == "P0_BASELINE")
        for r in pareto:
            r["delta_swaps_est_vs_p0"] = int(r["estimated_total_swaps"]) - int(base["estimated_total_swaps"])
            r["delta_roi_de_vs_p0"] = round(float(r["roi_or_global_delta_e"]) - float(base["roi_or_global_delta_e"]), 4)
            if "slicer_offline" in r and "slicer_offline" in base and r["slicer_offline"].get("ok") and base["slicer_offline"].get("ok"):
                r["slicer_delta_swaps_vs_p0"] = int(r["slicer_offline"]["tool_changes"]) - int(base["slicer_offline"]["tool_changes"])
                if r["slicer_offline"].get("time_seconds") and base["slicer_offline"].get("time_seconds"):
                    r["slicer_delta_time_s_vs_p0"] = int(r["slicer_offline"]["time_seconds"]) - int(base["slicer_offline"]["time_seconds"])

        out = {
            "demo_model": "examples/shell_with_clips_fixture.stl",
            "demo_artwork": "examples/demo_sunset_geometric_artwork.png",
            "layer_height_mm": 0.12,
            "nozzle_mm": 0.4,
            "calibration_source": "simulated_literature_prior_not_measured",
            "slicer_mode": "ESTIMATED_SLICER_OFFLINE (AnycubicSlicerNext.exe, zero machine dispatch, zero physical print)",
            "candidates": pareto,
        }
        OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(json.dumps(out, indent=2))
    finally:
        shutil.rmtree(work_root, ignore_errors=True)


if __name__ == "__main__":
    main()
