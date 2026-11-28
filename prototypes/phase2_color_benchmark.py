"""Phase 2 Benchmark: Compare A (Direct), B (Dithering), C (Optical), D1 (Hybrid Beer-Lambert), D2 (Hybrid Kubelka-Munk),
run Slope Compensation Error Analysis, ACE Pro Orientation/Swap Optimization,
and verify SurfaceForge_coupon_v0.zip + Anycubic Slicer Next spatial G-code extrusion survival.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
import shutil
import sys
import tempfile
import time
import tracemalloc
import numpy as np
from PIL import Image
import trimesh

ROOT = Path(__file__).resolve().parent.parent
_MCP_DIR = ROOT / "research" / "repositories" / "anycubic-slicer-mcp"
if _MCP_DIR.is_dir() and str(_MCP_DIR) not in sys.path:
    sys.path.insert(0, str(_MCP_DIR))

try:
    from anycubic_mcp.presets import EXE, PresetStore
    from anycubic_mcp import slicer as ac_slicer
except ImportError:
    EXE = None
    PresetStore = None
    ac_slicer = None

from engine.export.threemf import MaterialSpec, export_multimaterial_3mf, validate_3mf_archive
from engine.geometry.conformal_layers import (
    ApproachResult,
    run_direct_color,
    run_hybrid_conformal,
    run_optical_conformal,
    run_spatial_dithering,
)
from engine.geometry.slope_analysis import analyze_slope_compensation_error
from engine.geometry.wavy_fixture import (
    WavySurfaceSpec,
    generate_calibration_grayscale_image,
    generate_wavy_panel_mesh,
)
from engine.materials.ace_optimizer import evaluate_orientation_swaps, optimize_layer_swap_budget
from engine.optics.beer_lambert import Filament
from engine.printability.checks import PrinterProfile, check_meshes_printability


EVIDENCE_DIR = ROOT / "evidence" / "prototype_02"
COUPON_V0_DIR = ROOT / "fixtures" / "coupon_v0" / "surfaceforge_coupon"
PRINTER = "Anycubic Kobra 3 0.4 nozzle"
PROCESS = "0.08mm Standard @Anycubic Kobra 3 0.4 nozzle"
FILAMENT = "Anycubic PLA @Anycubic Kobra 3 0.4 nozzle"
FILAMENT_G_PER_MM = math.pi * (1.75 / 2.0) ** 2 * 1.24 / 1000.0


def _fallback_gcode_stats(gcode_path: Path) -> dict[str, object]:
    """Pure-Python G-code header stats fallback when anycubic_mcp is absent (e.g. headless Linux CI)."""
    estimate_keys = {
        "filament used [g]": "filament_g",
        "total filament used [g]": "filament_g",
        "estimated printing time (normal mode)": "time_normal",
        "total layer number": "layers",
        "total layers count": "layers",
    }
    stats: dict[str, object] = {}
    with gcode_path.open(encoding="utf-8", errors="replace") as fh:
        for line in fh:
            s = line.strip()
            if s.startswith("; CONFIG_BLOCK_START"):
                break
            if not s.startswith(";"):
                continue
            body = s[1:].strip()
            sep = "=" if "=" in body else (":" if ":" in body else None)
            if not sep:
                continue
            key, value = (part.strip() for part in body.split(sep, 1))
            mapped = estimate_keys.get(key.lower())
            if mapped and mapped not in stats:
                stats[mapped] = value.strip()
    return stats


def verify_gcode_spatial(gcode_path: Path, x_bands_mm: list[tuple[float, float]] | None = None) -> dict[str, object]:
    """Verify actual XY model extrusions (excluding prime tower/flush/retractions) per extruder & optional X bands."""
    stats = ac_slicer.gcode_stats(gcode_path) if ac_slicer is not None else _fallback_gcode_stats(gcode_path)
    tool_changes = 0
    active_tool = None
    z_current = 0.0
    in_prime_tower = False
    in_flush = False
    in_model_feature = False

    prime_tower_mm = 0.0
    model_extrusion_mm: dict[int, float] = {}
    model_z_layers: dict[int, set[float]] = {}
    band_hits: dict[str, dict[str, int]] = {}
    if x_bands_mm:
        for idx in range(len(x_bands_mm)):
            band_hits[f"band_{idx + 1}"] = {"T0_moves": 0, "T1_moves": 0}

    with gcode_path.open(encoding="utf-8", errors="replace") as fh:
        for line in fh:
            s = line.strip()
            if s.startswith(";Z:") or s.startswith("; Z:"):
                try:
                    z_current = round(float(s.split(":", 1)[1].strip()), 3)
                except ValueError:
                    pass
            elif s.startswith(";FLUSH_START") or s.startswith("; FLUSH_START"):
                in_flush = True
            elif (
                s.startswith(";FLUSH_END")
                or s.startswith("; FLUSH_END")
                or s.startswith("; CP TOOLCHANGE END")
            ):
                in_flush = False
            elif s.startswith(";TYPE:"):
                tname = s.split(":", 1)[1].strip().upper()
                in_prime_tower = "PRIME TOWER" in tname
                excluded_type = any(
                    k in tname
                    for k in ("PRIME TOWER", "SUPPORT", "SKIRT", "BRIM", "WIPE", "FLUSH", "CUSTOM")
                )
                in_model_feature = (not excluded_type) and any(
                    k in tname for k in ("WALL", "INFILL", "SURFACE", "GAP FILL", "BRIDGE")
                )
                if "FLUSH" in tname:
                    in_flush = True
                continue

            m_t = re.match(r"^(T[0-7])(?:\s|;|$)", s)
            if m_t:
                t_idx = int(m_t.group(1)[1:])
                if active_tool is not None and t_idx != active_tool:
                    tool_changes += 1
                active_tool = t_idx
                continue

            if s.startswith("G1 ") and " E" in s and active_tool is not None:
                m_e = re.search(r"\bE([0-9.-]+)", s)
                if not m_e:
                    continue
                e_val = float(m_e.group(1))
                if e_val <= 0.0:
                    continue
                has_xy = (" X" in s) or (" Y" in s)
                if in_prime_tower and has_xy:
                    prime_tower_mm += e_val
                elif not in_flush and in_model_feature and has_xy:
                    model_extrusion_mm[active_tool] = model_extrusion_mm.get(active_tool, 0.0) + e_val
                    model_z_layers.setdefault(active_tool, set()).add(z_current)
                    if x_bands_mm and active_tool in (0, 1):
                        mx = re.search(r"\bX([0-9.-]+)", s)
                        if mx:
                            xv = float(mx.group(1))
                            for bidx, (bx0, bx1) in enumerate(x_bands_mm):
                                if bx0 <= xv <= bx1:
                                    band_hits[f"band_{bidx + 1}"][f"T{active_tool}_moves"] += 1
                                    break

    # Compute total filament from header vs prime tower vs flush estimate
    per_tool = {}
    for t_idx in sorted(model_extrusion_mm):
        zs = sorted(model_z_layers.get(t_idx, set()))
        per_tool[f"T{t_idx}"] = {
            "net_model_extrusion_mm": round(model_extrusion_mm[t_idx], 2),
            "net_model_extrusion_g": round(model_extrusion_mm[t_idx] * FILAMENT_G_PER_MM, 2),
            "active_layers": len(zs),
            "z_min_mm": zs[0] if zs else None,
            "z_max_mm": zs[-1] if zs else None,
        }

    # Parse slicer total filament_g header ("g0, g1")
    header_g_parts = [float(x.strip()) for x in str(stats.get("filament_g", "0")).split(",") if x.strip()]
    total_slicer_g = round(sum(header_g_parts), 2)
    prime_g = round(prime_tower_mm * FILAMENT_G_PER_MM, 2)
    flush_est_g = round(tool_changes * 280.0 * 1.24 / 1000.0, 2)

    out = {
        "stats": stats,
        "tool_changes": tool_changes,
        "total_slicer_filament_g": total_slicer_g,
        "prime_tower_g": prime_g,
        "firmware_flush_est_g": flush_est_g,
        "total_waste_est_g": round(prime_g + flush_est_g, 2),
        "per_extruder_model_net": per_tool,
    }
    if x_bands_mm:
        out["x_band_extrusion_hits"] = band_hits
    return out


def slice_file_anycubic(
    label: str,
    path: Path,
    x_bands_centered: list[tuple[float, float]] | None = None,
    enable_support: int = 0,
) -> dict[str, object]:
    """Slice a 3MF file offline with AnycubicSlicerNext and analyze its G-code."""
    store = PresetStore()
    work = Path(tempfile.mkdtemp(prefix=f"sf2_{label}_"))
    try:
        configs, fil_cfgs = ac_slicer.preset_configs(store, PRINTER, PROCESS, [FILAMENT, FILAMENT])
        ac_slicer.set_colours(fil_cfgs, ["#18181A", "#F2F0EA"])
        ac_slicer.apply_overrides(
            configs,
            {
                "enable_support": enable_support,
                "sparse_infill_density": "100%",
                "layer_height": 0.08,
                "initial_layer_print_height": 0.08,
                "wall_loops": 2,
                "top_shell_layers": 5,
                "bottom_shell_layers": 5,
            },
            fil_cfgs[1:],
        )
        settings = ac_slicer.write_settings(work, configs, fil_cfgs)
        shutil.copy2(path, work / path.name)
        (work / "out").mkdir()
        t0 = time.perf_counter()
        code, log = ac_slicer.run_cli(
            [
                "--slice", "0",
                "--outputdir", "out",
                *settings,
                "--arrange", "1",
                "--orient", "0",
                "--export-3mf", f"{label}.gcode.3mf",
                path.name,
            ],
            cwd=work,
            timeout=300,
        )
        slice_s = round(time.perf_counter() - t0, 2)
        gcodes = sorted((work / "out").glob("plate_*.gcode"))
        if code != 0 or not gcodes:
            return {"ok": False, "exit_code": code, "slice_s": slice_s, "log": log[-1200:]}

        # Check object bounding box in gcode header if x_bands requested
        return {"ok": True, "slice_time_s": slice_s, **verify_gcode_spatial(gcodes[0], x_bands_centered)}
    finally:
        shutil.rmtree(work, ignore_errors=True)


def check_mesh_quality(mesh: trimesh.Trimesh) -> dict[str, object]:
    areas = mesh.area_faces
    min_area = float(np.min(areas)) if len(areas) > 0 else 0.0
    degenerate = int(np.sum(areas <= 1e-10))
    return {
        "vertices": int(len(mesh.vertices)),
        "faces": int(len(mesh.faces)),
        "is_watertight": bool(mesh.is_watertight),
        "is_winding_consistent": bool(mesh.is_winding_consistent),
        "volume_mm3": round(float(mesh.volume), 4),
        "degenerate_triangles": degenerate,
        "min_triangle_area_mm2": min_area,
    }


def main() -> None:
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    spec = WavySurfaceSpec(
        width_mm=100.0,
        height_mm=100.0,
        base_thickness_mm=3.2,
        amp_x_mm=4.0,
        amp_y_mm=2.5,
        nx=128,
        ny=128,
    )
    panel = generate_wavy_panel_mesh(spec)
    cal_img = Image.open(ROOT / "fixtures" / "calibration_gray.png")

    base_black = Filament(name="PLA Matte Black", rgb=(24, 24, 26), td_mm=0.35)
    top_white = Filament(name="PLA Ivory White", rgb=(242, 240, 234), td_mm=2.20)
    printer = PrinterProfile()

    runners = [
        ("A_direct_color", None, lambda: run_direct_color(spec, cal_img, base_black, top_white)),
        ("B_dithering_fs", None, lambda: run_spatial_dithering(spec, cal_img, base_black, top_white, method="floyd_steinberg")),
        ("C_optical_conformal", None, lambda: run_optical_conformal(spec, cal_img, base_black, top_white)),
        ("D1_hybrid_beer_lambert", "hybrid_bl.3mf", lambda: run_hybrid_conformal(spec, cal_img, base_black, top_white, optical_model="beer_lambert")),
        ("D2_hybrid_kubelka_munk", "hybrid_km.3mf", lambda: run_hybrid_conformal(spec, cal_img, base_black, top_white, optical_model="kubelka_munk")),
    ]

    report: dict[str, object] = {"approaches": {}}
    hybrid_bl_res: ApproachResult | None = None

    for label, export_name, fn in runners:
        tracemalloc.start()
        t0 = time.perf_counter()
        res: ApproachResult = fn()
        elapsed = round(time.perf_counter() - t0, 4)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        if label == "D1_hybrid_beer_lambert":
            hybrid_bl_res = res

        # Save preview PNG
        u8 = np.round(np.flipud(np.clip(res.simulated_srgb, 0.0, 1.0)) * 255.0).astype(np.uint8)
        Image.fromarray(u8, mode="RGB").save(EVIDENCE_DIR / f"sim_{label}.png")

        mesh_stats = {mname: check_mesh_quality(m) for mname, m in res.meshes.items()}
        total_vol = sum(float(m.volume) for m in res.meshes.values())
        total_deg = sum(ms["degenerate_triangles"] for ms in mesh_stats.values())
        print_chk = check_meshes_printability(res.meshes, printer, res.thickness_map_mm)

        entry: dict[str, object] = {
            "runtime_s": elapsed,
            "peak_ram_mb": round(peak / (1024 * 1024), 2),
            "total_volume_mm3": round(total_vol, 3),
            "volume_diff_vs_panel_mm3": round(total_vol - float(panel.volume), 4),
            "max_outer_deviation_mm": round(res.max_outer_deviation_mm, 6),
            "total_degenerate_triangles": total_deg,
            "all_watertight": print_chk["all_watertight"],
            "metrics": {k: round(v, 4) for k, v in (res.metrics or {}).items()},
            "mesh_stats": mesh_stats,
        }

        if export_name:
            parts = []
            for mname, mesh in res.meshes.items():
                is_white = "White" in mname
                mat = MaterialSpec(
                    name=top_white.name if is_white else base_black.name,
                    rgb=top_white.rgb if is_white else base_black.rgb,
                    extruder=2 if is_white else 1,
                )
                parts.append((mname, mesh, mat))
            out_3mf = EVIDENCE_DIR / export_name
            export_multimaterial_3mf(parts, out_3mf)
            entry["threemf_validation"] = validate_3mf_archive(out_3mf)
            if EXE.is_file():
                entry["slicer_anycubic"] = slice_file_anycubic(label, out_3mf)

        report["approaches"][label] = entry

    # Slope compensation quantitative analysis
    report["slope_compensation_analysis"] = analyze_slope_compensation_error()

    # ACE Pro orientation & swap-budget optimization on D1 Hybrid
    if hybrid_bl_res is not None:
        report["ace_orientation_study"] = evaluate_orientation_swaps(spec, hybrid_bl_res.thickness_map_mm)
        x_grid, y_grid = spec.grid_xy()
        z_top = spec.eval_z_top(x_grid, y_grid)
        zt_c = 0.25 * (z_top[:-1, :-1] + z_top[:-1, 1:] + z_top[1:, :-1] + z_top[1:, 1:])
        sim_cell = hybrid_bl_res.simulated_srgb[:-1, :-1]
        tgt_cell = hybrid_bl_res.target_srgb[:-1, :-1]
        report["ace_swap_budget_frontier"] = optimize_layer_swap_budget(
            tgt_cell, sim_cell, base_black, zt_c, zt_c - hybrid_bl_res.thickness_map_mm
        )

    # Independent coupon_v0 audit + Anycubic slicing
    if COUPON_V0_DIR.is_dir():
        coupon_report = {}
        c3mf = COUPON_V0_DIR / "curved_coupon.3mf"
        coupon_report["black_base_stl"] = check_mesh_quality(trimesh.load(COUPON_V0_DIR / "black_base.stl"))
        coupon_report["white_skin_stl"] = check_mesh_quality(trimesh.load(COUPON_V0_DIR / "white_skin.stl"))
        coupon_report["threemf_reload"] = validate_3mf_archive(c3mf)

        # In Anycubic --arrange 1 on a 250x250 bed, a 48x20 coupon centers at X in [101, 149]
        # 8 bands of 6 mm each along X: [101+6k, 101+6(k+1)]
        bands = [(101.0 + 6.0 * k, 101.0 + 6.0 * (k + 1)) for k in range(8)]
        if EXE.is_file():
            coupon_report["slicer_direct_core_3mf"] = slice_file_anycubic("coupon_v0_core3mf", c3mf, bands)
            # Also export with SurfaceForge's ModelSettings (extruder 1 & 2) to verify multi-material behavior
            loaded_c = trimesh.load(c3mf, force="scene")
            c_parts = []
            for gname, gmesh in loaded_c.geometry.items():
                is_w = "white" in gname.lower() or "skin" in gname.lower()
                c_parts.append(
                    (
                        gname,
                        gmesh,
                        MaterialSpec("White skin" if is_w else "Black base", (245, 245, 245) if is_w else (16, 16, 16), 2 if is_w else 1),
                    )
                )
            sf_coupon = EVIDENCE_DIR / "coupon_v0_with_extruder_cfg.3mf"
            export_multimaterial_3mf(c_parts, sf_coupon)
            coupon_report["slicer_with_model_settings"] = slice_file_anycubic("coupon_v0_extruders", sf_coupon, bands)
        report["coupon_v0_independent_audit"] = coupon_report

    out_json = EVIDENCE_DIR / "benchmark_phase2.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {out_json}")


if __name__ == "__main__":
    main()
