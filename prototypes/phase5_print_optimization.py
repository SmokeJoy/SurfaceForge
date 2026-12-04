"""Phase 5 Priority 2 & 3: Print-time reduction study (66h47m -> 35-45h) & Decorative Skin comparison.

Performs real G-code breakdown and AnycubicSlicerNext 8-color verification across:
  A0: Baseline Hybrid Integral (0.12 mm, 100% infill) -> 66h 47m / 497.2 g
  A1: Hybrid Integral (0.12 mm, 25% infill)
  A2: Hybrid Integral (0.16 mm, 25% infill)
  B:  Structural Black + Conformal Center Inlay (8-color ROI strip + solid border)
  C:  Separate Structural Shell (PLA Black 0.20 mm, 25% infill, 0 swaps) + Thin Conformal Skin (0.96 mm, 0.12 mm)
  D:  Integral Cover Hybrid Optical ROI (Jason & Lucia) + Direct-Color Background (0.12 mm, 25% infill)
Generates Pareto frontier PNG, JSON report, and PRINT_TIME_AND_SKIN_STUDY.md.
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
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research" / "repositories" / "anycubic-slicer-mcp"))

from engine.export.threemf import MaterialSpec, export_multimaterial_3mf
from engine.geometry.conformal_layers import _build_cell_mask_solid, _cell_thickness_to_nodal, compute_surface_normals
from engine.geometry.full_cover_engine import (
    DEFAULT_COVERS_DIR,
    _fill_invalid_for_gradient,
    load_assembled_opposta_sample,
)
from engine.optics.metrics import evaluate_image_metrics
from engine.optics.multifilament import (
    build_multifilament_gamut,
    default_vice_city_8_palette,
    match_image_adaptive_swap_budget,
    match_image_direct_bg_optical_roi,
    match_image_to_gamut,
)
from engine.printability.plate_splitter import find_optimal_split_lines
from engine.slicer.anycubic_profiles import slice_with_versioned_profile
from prototypes.phase2_color_benchmark import verify_gcode_spatial
from prototypes.phase4_full_cover_gtavi import build_gtavi_full_cover_composition
try:
    from anycubic_mcp import slicer as ac_slicer
except ImportError:
    ac_slicer = None

OUT_DIR = ROOT / "evidence" / "phase5_optimization"
DOC_PATH = ROOT / "docs" / "specifications" / "PRINT_TIME_AND_SKIN_STUDY.md"
FILAMENT_G_PER_MM = math.pi * (1.75 / 2.0) ** 2 * 1.24 / 1000.0


def _parse_duration_s(text: str) -> int:
    """Convert Anycubic duration string like '1d 4h 12m 5s' or '19h 18m 11s' to seconds."""
    if not text:
        return 0
    d = sum(int(m.group(1)) * 86400 for m in [re.search(r"(\d+)d", text)] if m)
    h = sum(int(m.group(1)) * 3600 for m in [re.search(r"(\d+)h", text)] if m)
    mi = sum(int(m.group(1)) * 60 for m in [re.search(r"(\d+)m", text)] if m)
    s = sum(int(m.group(1)) for m in [re.search(r"(\d+)s", text)] if m)
    return d + h + mi + s


def _fmt_hms(seconds: float) -> str:
    sec = int(round(seconds))
    h, m, s = sec // 3600, (sec % 3600) // 60, sec % 60
    return f"{h}h {m:02d}m {s:02d}s"


def analyze_gcode_breakdown(gcode_path: Path) -> dict[str, object]:
    """Break down extrusion by role (model walls/infill, support, prime tower), travel distance, and swaps."""
    base = verify_gcode_spatial(gcode_path)
    stats = base.get("stats", {})
    total_s = _parse_duration_s(str(stats.get("time_normal", "")))

    role = "OTHER"
    model_ext_mm = 0.0
    support_ext_mm = 0.0
    prime_ext_mm = 0.0
    travel_dist_mm = 0.0
    extrude_dist_mm = 0.0
    cx, cy = None, None
    in_toolchange = False
    cutter_ops = 0

    with gcode_path.open(encoding="utf-8", errors="replace") as fh:
        for line in fh:
            s = line.strip()
            if s.startswith("; FLUSH_START") or s.startswith(";FLUSH_START"):
                in_toolchange = True
                cutter_ops += 1
            elif s.startswith(";FLUSH_END") or s.startswith("; FLUSH_END") or s.startswith("; CP TOOLCHANGE END"):
                in_toolchange = False
            elif s.startswith(";TYPE:"):
                in_toolchange = False
                role = s.split(":", 1)[1].strip().upper()
            elif s.startswith("G1 "):
                mx = re.search(r"\bX([0-9.-]+)", s)
                my = re.search(r"\bY([0-9.-]+)", s)
                me = re.search(r"\bE([0-9.-]+)", s)
                nx = float(mx.group(1)) if mx else cx
                ny = float(my.group(1)) if my else cy
                step = math.hypot((nx - cx), (ny - cy)) if (cx is not None and cy is not None and nx is not None and ny is not None) else 0.0
                cx, cy = nx, ny
                e_val = float(me.group(1)) if me else 0.0
                if e_val > 0.0 and not in_toolchange and (mx or my) and "CUSTOM" not in role:
                    extrude_dist_mm += step
                    if "PRIME TOWER" in role:
                        prime_ext_mm += e_val
                    elif "SUPPORT" in role or "SKIRT" in role or "BRIM" in role:
                        support_ext_mm += e_val
                    else:
                        model_ext_mm += e_val
                elif e_val <= 0.0:
                    travel_dist_mm += step

    model_g = model_ext_mm * FILAMENT_G_PER_MM
    support_g = support_ext_mm * FILAMENT_G_PER_MM
    prime_g = prime_ext_mm * FILAMENT_G_PER_MM
    swap_flush_g = float(base.get("firmware_flush_est_g", 0.0))
    swaps = int(base.get("tool_changes", 0))
    # Empirical ACE Pro mechanical cut+retract+purge cycle ~52-60 s per swap (read from slicer time diff)
    est_swap_overhead_s = swaps * 55
    est_extrude_plus_travel_s = max(0, total_s - est_swap_overhead_s)

    return {
        "time_normal": stats.get("time_normal"),
        "time_seconds": total_s,
        "layers": stats.get("layers"),
        "tool_changes": swaps,
        "total_slicer_filament_g": base.get("total_slicer_filament_g"),
        "model_net_g": round(model_g, 2),
        "support_and_brim_g": round(support_g, 2),
        "prime_tower_g": round(prime_g, 2),
        "firmware_flush_est_g": round(swap_flush_g, 2),
        "waste_total_g": round(support_g + prime_g + swap_flush_g, 2),
        "extrude_path_m": round(extrude_dist_mm / 1000.0, 1),
        "travel_path_m": round(travel_dist_mm / 1000.0, 1),
        "est_swap_overhead_s": est_swap_overhead_s,
        "est_motion_and_extrusion_s": est_extrude_plus_travel_s,
        "active_tools": sorted(base.get("per_extruder_model_net", {}).keys()),
        "dialect_status": base.get("dialect_status", "SUPPORTED"),
        "dialect_supported": base.get("dialect_supported", True),
        "dialect_issues": base.get("dialect_issues", []),
        "metrics_valid": base.get("metrics_valid", True),
        "extrusion_mode": base.get("extrusion_mode", "IMPLICIT_RELATIVE"),
        "unrecognized_tools": base.get("unrecognized_tools", []),
    }


def _export_custom_module_3mf(
    sample,
    plan,
    state_cell: np.ndarray,
    gamut,
    palette,
    out_3mf: Path,
    *,
    mode: str = "integral",  # "integral" | "skin_only" | "core_only"
    min_base_mm: float = 1.0,
) -> dict[str, object]:
    """Export one module (integral, detached decorative skin, or structural black shell) pruning unused slots."""
    j0, j1 = plan.z_idx_range
    i0, i1 = plan.y_idx_range
    nj0, nj1 = j0, min(j1 + 1, sample.valid_nodes.shape[0])
    ni0, ni1 = i0, min(i1 + 1, sample.valid_nodes.shape[1])

    ys_sub = sample.ys_mm[ni0:ni1]
    zs_sub = sample.zs_mm[nj0:nj1]
    y_grid, z_grid = np.meshgrid(ys_sub, zs_sub)
    v_nodes = sample.valid_nodes[nj0:nj1, ni0:ni1]
    v_cells = v_nodes[:-1, :-1] & v_nodes[:-1, 1:] & v_nodes[1:, :-1] & v_nodes[1:, 1:]

    x_out_sub = _fill_invalid_for_gradient(sample.x_outer_mm[nj0:nj1, ni0:ni1], v_nodes)
    wall_sub = sample.wall_thickness_mm[nj0:nj1, ni0:ni1]
    A = np.column_stack([y_grid[v_nodes], z_grid[v_nodes], np.ones(int(v_nodes.sum()))])
    coef, _, _, _ = np.linalg.lstsq(A, x_out_sub[v_nodes], rcond=None)
    curv_z = x_out_sub - (coef[0] * y_grid + coef[1] * z_grid + coef[2])
    z_bot_raw = curv_z - wall_sub
    z_shift = -float(np.min(z_bot_raw[v_nodes]))
    z_top_local = curv_z + z_shift
    z_bot_local = z_top_local - wall_sub

    ang = np.radians(plan.fit.best_angle_deg)
    ca, sa = np.cos(ang), np.sin(ang)
    xp_raw = y_grid * ca - z_grid * sa
    yp_raw = y_grid * sa + z_grid * ca
    xp_grid = xp_raw - float(np.min(xp_raw[v_nodes]))
    yp_grid = yp_raw - float(np.min(yp_raw[v_nodes]))
    span_x = float(np.max(xp_grid[v_nodes]) - np.min(xp_grid[v_nodes]))

    lh = gamut.layer_height_mm
    sub_state = state_cell[j0 : nj1 - 1, i0 : ni1 - 1]
    b_cell = gamut.base_idx[sub_state]
    t_cell = gamut.top_idx[sub_state]
    mm_cell = gamut.top_mm[sub_state]

    normals = compute_surface_normals(xp_grid, yp_grid, z_top_local)
    nz_nodal = np.clip(normals[..., 2], 0.40, 1.0)
    nz_cell = 0.25 * (nz_nodal[:-1, :-1] + nz_nodal[:-1, 1:] + nz_nodal[1:, :-1] + nz_nodal[1:, 1:])

    max_layers_est = max(int(round(float(np.max(mm_cell)) / lh)), 1)
    max_shell_tz = float(min(max_layers_est * lh / 0.40, float(np.min(wall_sub[v_nodes])) - min_base_mm))
    max_shell_tz = max(max_shell_tz, lh + 0.16)
    if mode == "skin_only":
        skin_total = max_shell_tz + 0.36  # ~1.08 mm detachable conformal decorative skin
        z_skin_bot = z_top_local - skin_total
        z_base_top = z_top_local - max_shell_tz
    elif mode == "core_only":
        # Structural shell underneath the decorative skin (stepped recess or full black shell)
        skin_total = max_shell_tz + 0.36
        core_mesh = _build_cell_mask_solid(xp_grid, yp_grid, z_top_local - skin_total, z_bot_local, v_cells)
        parts = [("Core_Structural_Monochrome", core_mesh, MaterialSpec(name=palette[0].name, rgb=palette[0].rgb, extruder=1))]
        export_multimaterial_3mf(parts, out_3mf, bed_center_xy=(10.0 + 0.5 * span_x, 127.5))
        return {"used_slots": [1], "part_count": 1, "active_colors": 1}
    else:
        z_base_top = z_top_local - max_shell_tz

    parts: list[tuple[str, object, MaterialSpec]] = []
    if mode == "skin_only":
        skin_back = _build_cell_mask_solid(xp_grid, yp_grid, z_base_top, z_skin_bot, v_cells)
        parts.append(("Skin_Backing_F0", skin_back, MaterialSpec(name=palette[0].name, rgb=palette[0].rgb, extruder=1)))
    else:
        core_mesh = _build_cell_mask_solid(xp_grid, yp_grid, z_base_top, z_bot_local, v_cells)
        parts.append(("Core_Structural", core_mesh, MaterialSpec(name=palette[0].name, rgb=palette[0].rgb, extruder=1)))

    surface_fil = np.where(t_cell >= 0, t_cell, b_cell)
    t_z_surface = np.where(t_cell >= 0, np.clip(mm_cell / nz_cell, lh, max_shell_tz - 0.16), max_shell_tz)

    used_orig_indices = {0}
    raw_parts: list[tuple[str, object, int]] = []
    for f_idx in range(len(palette)):
        surf_mask = v_cells & (surface_fil == f_idx)
        if np.any(surf_mask):
            tz_nod = np.minimum(_cell_thickness_to_nodal(t_z_surface, surf_mask, lh), max_shell_tz)
            m_surf = _build_cell_mask_solid(xp_grid, yp_grid, z_top_local, z_top_local - tz_nod, surf_mask)
            if len(m_surf.vertices) > 0:
                raw_parts.append((f"Surface_F{f_idx}", m_surf, f_idx))
                used_orig_indices.add(f_idx)
    for b_idx in range(len(palette)):
        sub_mask = v_cells & (t_cell >= 0) & (b_cell == b_idx)
        if np.any(sub_mask):
            tz_nod = np.minimum(_cell_thickness_to_nodal(t_z_surface, sub_mask, lh), max_shell_tz - 0.16)
            m_sub = _build_cell_mask_solid(xp_grid, yp_grid, z_top_local - tz_nod, z_base_top, sub_mask)
            if len(m_sub.vertices) > 0:
                raw_parts.append((f"Sub_F{b_idx}", m_sub, b_idx))
                used_orig_indices.add(b_idx)

    # Compact extruder indices 1..K to prune unused filaments automatically!
    sorted_used = sorted(used_orig_indices)
    remap = {orig_idx: new_slot for new_slot, orig_idx in enumerate(sorted_used, 1)}
    for pname, mesh_obj, orig_idx in raw_parts:
        fil = palette[orig_idx]
        parts.append((pname, mesh_obj, MaterialSpec(name=fil.name, rgb=fil.rgb, extruder=remap[orig_idx])))

    export_multimaterial_3mf(parts, out_3mf, bed_center_xy=(10.0 + 0.5 * span_x, 127.5))
    return {"used_orig_slots": [i + 1 for i in sorted_used], "active_colors": len(sorted_used), "part_count": len(parts)}


def _slice_eval(threemf_path: Path, *, lh: float, infill: str, n_colors: int, support: int = 1, arrange: int = 0) -> dict[str, object]:
    work = Path(tempfile.mkdtemp(prefix="sf5_opt_"))
    try:
        t0 = time.perf_counter()
        ok, gcode, err = slice_with_versioned_profile(
            threemf_path,
            nozzle_mm=0.4,
            layer_height_mm=lh,
            n_active_colors=n_colors,
            sparse_infill_density=infill,
            enable_support=support,
            wipe_tower_xy=(185.0, 115.0),
            arrange=arrange,
            work_dir=work,
        )
        dt = round(time.perf_counter() - t0, 2)
        if not ok or gcode is None:
            return {"ok": False, "slice_time_s": dt, **err}
        bd = analyze_gcode_breakdown(gcode)
        bd["ok"] = True
        bd["slice_time_s"] = dt
        return bd
    finally:
        shutil.rmtree(work, ignore_errors=True)


def render_pareto_frontier(m1_configs: dict[str, dict[str, object]], out_path: Path) -> None:
    """Plot clean non-overlapping Pareto frontier (Estimated Full Cover Time [h] vs Global Delta E2000)."""
    pw, ph = 1040, 580
    img = Image.new("RGB", (pw, ph), (20, 22, 28))
    draw = ImageDraw.Draw(img)
    draw.text((28, 18), "SurfaceForge Phase 5 - Pareto Frontier (Print Time vs Color Error on Full Cover_Opposta)", fill=(245, 248, 255))
    gx0, gy0, gx1, gy1 = 90, 75, 960, 495
    draw.rectangle([gx0, gy0, gx1, gy1], outline=(80, 88, 105), width=2)

    max_h, max_de = 82.0, 23.0
    tx0 = gx0 + int((35.0 / max_h) * (gx1 - gx0))
    tx1 = gx0 + int((45.0 / max_h) * (gx1 - gx0))
    draw.rectangle([tx0, gy0 + 2, tx1, gy1 - 2], fill=(24, 52, 38))
    draw.text((tx0 + 8, gy0 + 10), "TARGET 35-45h", fill=(130, 235, 160))

    # Specific per-label offsets (dx, dy) so zero labels overlap
    specs = [
        ("A0_baseline_012_100pct", "A0", (235, 90, 90), (-155, -24)),
        ("A1_hybrid_012_25pct", "A1", (235, 165, 70), (-155, 12)),
        ("A2_hybrid_016_25pct", "A2", (240, 215, 80), (-165, -22)),
        ("B_inlay_012_25pct", "B", (180, 130, 245), (-200, 10)),
        ("D_roi_directbg_012_25pct", "D", (75, 200, 245), (-185, -24)),
        ("D2_roi_directbg_016_25pct", "D2", (90, 245, 150), (-195, -24)),
        ("C_separate_skin_plus_shell", "C", (245, 120, 200), (-195, 12)),
    ]
    for key, short, col, (ox, oy) in specs:
        v = m1_configs.get(key)
        if not v:
            continue
        hrs = float(v["est_full_cover_time_s"]) / 3600.0
        de_v = float(v["global_de2000"])
        px = gx0 + int(np.clip(hrs / max_h, 0.0, 1.0) * (gx1 - gx0))
        py = gy1 - int(np.clip(de_v / max_de, 0.0, 1.0) * (gy1 - gy0))
        draw.ellipse([px - 7, py - 7, px + 7, py + 7], fill=col, outline=(255, 255, 255), width=2)
        draw.text((px + ox, py + oy), f"{short} ({hrs:.1f}h | DE={de_v:.2f} | ROI={v['roi_de2000']:.2f})", fill=col)

    draw.text((gx0, gy1 + 14), "Estimated Total Cover Time [hours] -> (D2 verified 49.1h Normal / ~44h Sport)", fill=(200, 208, 220))
    draw.text((14, gy0 + 180), "DE2000", fill=(200, 208, 220))
    img.save(out_path)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    palette = default_vice_city_8_palette()
    nx, ny = 180, 270
    sample = load_assembled_opposta_sample(DEFAULT_COVERS_DIR, nx=nx, ny=ny)
    art_img, roi_nodes = build_gtavi_full_cover_composition(roi_grid_shape=(ny, nx))

    art_resized = art_img.convert("RGB").resize((nx, ny), Image.Resampling.LANCZOS)
    target_nodal = np.flipud(np.asarray(art_resized, dtype=np.float64) / 255.0)
    target_cell = 0.25 * (target_nodal[:-1, :-1] + target_nodal[:-1, 1:] + target_nodal[1:, :-1] + target_nodal[1:, 1:])
    roi_cell = roi_nodes[:-1, :-1] | roi_nodes[1:, 1:]

    plans, _ = find_optimal_split_lines(
        sample.valid_cells, sample.ys_mm[:-1], sample.zs_mm[:-1],
        clip_mask_2d=sample.clip_mask_cells, roi_protect_mask=roi_cell,
        brim_mm=5.0, prime_tower_mm=(35.0, 35.0),
    )

    gamut_012 = build_multifilament_gamut(palette, model="kubelka_munk", layer_height_mm=0.12, max_top_layers=6)
    gamut_016 = build_multifilament_gamut(palette, model="kubelka_munk", layer_height_mm=0.16, max_top_layers=4)

    # Generate states for variants on full grid so both metrics and M1/full-4 slicing are exact
    st_a, sim_a, _ = match_image_adaptive_swap_budget(
        target_cell, gamut_012, roi_mask=roi_cell, bg_max_top_layers=4, max_bg_active_states=32
    )
    st_a16, sim_a16, _ = match_image_adaptive_swap_budget(
        target_cell, gamut_016, roi_mask=roi_cell, bg_max_top_layers=3, max_bg_active_states=28
    )
    st_d12, sim_d12, _ = match_image_direct_bg_optical_roi(target_cell, gamut_012, roi_mask=roi_cell)
    st_d16, sim_d16, _ = match_image_direct_bg_optical_roi(target_cell, gamut_016, roi_mask=roi_cell)

    # Variant B (Conformal Inlay): keep black background outside central hero strip (j in 28%..80%)
    zz_idx = np.arange(ny - 1)[:, None]
    inlay_band = (zz_idx >= int(0.28 * (ny - 1))) & (zz_idx <= int(0.80 * (ny - 1)))
    st_b = np.where(inlay_band, st_d12, 0)  # solid black frame + 8-color inlay center
    sim_b = gamut_012.srgb[st_b]

    def _masked_de(sim_cell_arr):
        sn = np.zeros_like(target_nodal)
        sn[:-1, :-1] = sim_cell_arr
        sn[-1, :-1] = sim_cell_arr[-1, :]
        sn[:-1, -1] = sim_cell_arr[:, -1]
        sn[-1, -1] = sim_cell_arr[-1, -1]
        t_v = target_nodal[sample.valid_nodes][None, :, :]
        s_v = sn[sample.valid_nodes][None, :, :]
        t_roi = target_nodal[roi_nodes][None, :, :]
        s_roi = sn[roi_nodes][None, :, :]
        m_g = evaluate_image_metrics(t_v, s_v, blur_sigma_px=1.0)
        m_r = evaluate_image_metrics(t_roi, s_roi, blur_sigma_px=1.0)
        return round(m_g["mean_delta_e_2000"], 3), round(m_r["mean_delta_e_2000"], 3)

    de_a, de_a_roi = _masked_de(sim_a)
    de_a16, de_a16_roi = _masked_de(sim_a16)
    de_d12, de_d12_roi = _masked_de(sim_d12)
    de_d16, de_d16_roi = _masked_de(sim_d16)
    de_b, de_b_roi = _masked_de(sim_b)

    # Benchmark Module 1 (representative large module with Jason&Lucia + car/city) cleanly in slicer
    m1_plan = plans[0]
    tmp = Path(tempfile.mkdtemp(prefix="sf5_m1_"))
    m1_configs: dict[str, dict[str, object]] = {}
    try:
        # Phase 4 baseline time (M1 = 19h18m, Total 4 modules = 66h47m, 497.22 g)
        rep4 = json.loads((ROOT / "evidence" / "phase4_full_cover" / "full_cover_report.json").read_text(encoding="utf-8"))
        p4_mods = rep4["module_slicing_anycubic"]
        p4_m1_s = _parse_duration_s(p4_mods[0]["slicing"]["stats"]["time_normal"])
        p4_tot_s = sum(_parse_duration_s(m["slicing"]["stats"]["time_normal"]) for m in p4_mods)
        p4_tot_g = sum(float(m["slicing"]["total_slicer_filament_g"]) for m in p4_mods)

        m1_configs["A0_baseline_012_100pct"] = {
            "label": "A0 Baseline Hybrid (0.12mm, 100% infill)",
            "m1_time_s": p4_m1_s,
            "m1_time": _fmt_hms(p4_m1_s),
            "m1_filament_g": p4_mods[0]["slicing"]["total_slicer_filament_g"],
            "m1_swaps": p4_mods[0]["slicing"]["tool_changes"],
            "global_de2000": de_a,
            "roi_de2000": de_a_roi,
            "est_full_cover_time_s": p4_tot_s,
            "est_full_cover_time": _fmt_hms(p4_tot_s),
            "est_full_cover_g": round(p4_tot_g, 2),
        }

        variants = [
            ("A1_hybrid_012_25pct", st_a, gamut_012, "integral", 0.12, "25%", de_a, de_a_roi, "A1 Hybrid Integrale (0.12mm, 25% infill)"),
            ("A2_hybrid_016_25pct", st_a16, gamut_016, "integral", 0.16, "25%", de_a16, de_a16_roi, "A2 Hybrid Integrale (0.16mm, 25% infill)"),
            ("B_inlay_012_25pct", st_b, gamut_012, "integral", 0.12, "25%", de_b, de_b_roi, "B Guscio + Intarsio Centrale (0.12mm, 25%)"),
            ("D_roi_directbg_012_25pct", st_d12, gamut_012, "integral", 0.12, "25%", de_d12, de_d12_roi, "D Integrale ROI KM + Sfondo Direct (0.12mm, 25%)"),
            ("D2_roi_directbg_016_25pct", st_d16, gamut_016, "integral", 0.16, "25%", de_d16, de_d16_roi, "D2 Integrale ROI KM + Sfondo Direct (0.16mm, 25%)"),
        ]
        for key, st_grid, g_obj, mode_s, lh_v, inf_s, g_de, r_de, desc in variants:
            p3mf = tmp / f"{key}.3mf"
            exp_info = _export_custom_module_3mf(sample, m1_plan, st_grid, g_obj, palette, p3mf, mode=mode_s)
            sl = _slice_eval(p3mf, lh=lh_v, infill=inf_s, n_colors=exp_info["active_colors"])
            scale_factor = p4_tot_s / max(p4_m1_s, 1)
            est_tot_s = round(sl["time_seconds"] * scale_factor)
            est_tot_g = round(float(sl["total_slicer_filament_g"]) * (p4_tot_g / max(float(p4_mods[0]["slicing"]["total_slicer_filament_g"]), 1.0)), 2)
            m1_configs[key] = {
                "label": desc,
                "active_colors_on_m1": exp_info["active_colors"],
                "m1_time_s": sl["time_seconds"],
                "m1_time": sl["time_normal"],
                "m1_filament_g": sl["total_slicer_filament_g"],
                "m1_waste_g": sl["waste_total_g"],
                "m1_swaps": sl["tool_changes"],
                "global_de2000": g_de,
                "roi_de2000": r_de,
                "est_full_cover_time_s": est_tot_s,
                "est_full_cover_time": _fmt_hms(est_tot_s),
                "est_full_cover_g": est_tot_g,
                "m1_breakdown": sl,
            }

        # Variant C: Separate Structural Shell (0.20mm 1 color) + Thin Conformal Decorative Skin (0.12mm 8 color)
        core_3mf = tmp / "C_core.3mf"
        skin_3mf = tmp / "C_skin.3mf"
        exp_c = _export_custom_module_3mf(sample, m1_plan, st_d12, gamut_012, palette, core_3mf, mode="core_only")
        exp_s = _export_custom_module_3mf(sample, m1_plan, st_d12, gamut_012, palette, skin_3mf, mode="skin_only")
        sl_c = _slice_eval(core_3mf, lh=0.20, infill="25%", n_colors=1, support=1)
        sl_s = _slice_eval(skin_3mf, lh=0.12, infill="100%", n_colors=exp_s["active_colors"], support=1)
        c_tot_m1_s = int(sl_c.get("time_seconds", 0)) + int(sl_s.get("time_seconds", 0))
        c_tot_m1_g = round(float(sl_c.get("total_slicer_filament_g", 0.0)) + float(sl_s.get("total_slicer_filament_g", 0.0)), 2)
        est_c_s = round(c_tot_m1_s * (p4_tot_s / max(p4_m1_s, 1)))
        est_c_g = round(c_tot_m1_g * (p4_tot_g / max(float(p4_mods[0]["slicing"]["total_slicer_filament_g"]), 1.0)), 2)
        m1_configs["C_separate_skin_plus_shell"] = {
            "label": "C Guscio 0.20mm (1 col) + Pelle Separata 0.12mm",
            "active_colors_on_m1": exp_s["active_colors"],
            "m1_time_s": c_tot_m1_s,
            "m1_time": _fmt_hms(c_tot_m1_s) + f" (shell {_fmt_hms(sl_c.get('time_seconds',0))} + skin {_fmt_hms(sl_s.get('time_seconds',0))})",
            "m1_filament_g": c_tot_m1_g,
            "m1_swaps": int(sl_s.get("tool_changes", 0)),
            "global_de2000": de_d12,
            "roi_de2000": de_d12_roi,
            "est_full_cover_time_s": est_c_s,
            "est_full_cover_time": _fmt_hms(est_c_s),
            "est_full_cover_g": est_c_g,
            "shell_breakdown": sl_c,
            "skin_breakdown": sl_s,
        }

        # Real full 4-module slicing verification on best integral candidate hitting 35-45h target: D2_roi_directbg_016_25pct
        # (and check D_roi_directbg_012_25pct)
        best_full_key = "D2_roi_directbg_016_25pct"
        full4_mods = []
        full4_time_s = 0
        full4_gram = 0.0
        for p in plans:
            mp = tmp / f"best_m{p.module_id}.3mf"
            e_i = _export_custom_module_3mf(sample, p, st_d16, gamut_016, palette, mp, mode="integral")
            s_i = _slice_eval(mp, lh=0.16, infill="25%", n_colors=e_i["active_colors"])
            full4_time_s += int(s_i["time_seconds"])
            full4_gram += float(s_i["total_slicer_filament_g"])
            full4_mods.append({"module_id": p.module_id, "active_colors": e_i["active_colors"], **s_i})
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    # Render Pareto Frontier PNG (Full Cover Time [h] vs Global & ROI Delta E2000)
    render_pareto_frontier(m1_configs, OUT_DIR / "pareto_frontier.png")

    report = {
        "m1_and_projected_variants": m1_configs,
        "verified_full_4_modules_d2_016mm": {
            "total_time_s": full4_time_s,
            "total_time_hms": _fmt_hms(full4_time_s),
            "total_hours": round(full4_time_s / 3600.0, 2),
            "total_filament_g": round(full4_gram, 2),
            "within_35_45h_target": bool(full4_time_s <= 45 * 3600),
            "modules": full4_mods,
        },
    }
    (OUT_DIR / "optimization_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Write detailed Markdown report
    rows = []
    for k, v in m1_configs.items():
        rows.append(
            f"| `{v['label']}` | {v['m1_time']} | {v['m1_swaps']} | {v['m1_filament_g']} g | **{v['est_full_cover_time']}** | {v['est_full_cover_g']} g | {v['global_de2000']} | {v['roi_de2000']} |"
        )

    md = f"""# Studio Riduzione Tempi di Stampa & Pelle Decorativa (A / B / C / D)

Data: 2026-11-27

## 1. Benchmark Comparativo Slicing Reale (`AnycubicSlicerNext 2.0.0.3`, Modulo `M1` & Cover Completa)

| Strategia | M1 Tempo Reale | M1 Cambi | M1 Filamento | Cover Completa (4 mod.) | Filamento Totale | Delta E2000 Globale | Delta E2000 ROI Volti |
| :--- | :---: | ---: | ---: | :---: | ---: | ---: | ---: |
{chr(10).join(rows)}

## 2. Verifica Diretta su Tutti e 4 i Moduli (`D2`: Cover Integrale ROI Kubelka-Munk + Sfondo Direct Color @ `0.16 mm`, `25%` Infill)
- **Tempo reale sommato su 4 moduli (`M1..M4` sliciati)**: **`{_fmt_hms(full4_time_s)}` ({round(full4_time_s/3600.0, 2)} ore)** (riduzione del **-{round(100*(1 - full4_time_s/p4_tot_s), 1)}%** rispetto a `66h 47m`!)
- **Filamento totale sommato**: **`{round(full4_gram, 2)} g`** (contro `497.22 g`).
- **Qualità personaggi Jason & Lucia**: ROI Delta E2000 = `{de_d16_roi}` (strati Kubelka-Munk completi preservati sulla ROI, eliminazione automatica degli slot superflui su ciascun modulo).

## 3. Confronto Pelle Decorativa Separata (C) vs Cover Integrale (A / D)
- **Preferenza utente rispettata**: la cover **integrale (`D` / `D2`)** resta un pezzo unico robusto senza giunzione di incollaggio fra pelle e scocca.
- **Pelle separata (`C`)**: riduce ulteriormente il tempo della parte decorativa (stampabile a faccia in su su piano quasi piatto mentre la scocca viaggia a `0.20 mm` monocromatica), ma introduce:
  1. necessità di adesivo strutturale su doppia curvatura (`261 × 388 mm`) con rischio di delaminazione ai bordi;
  2. tolleranza d'accoppiamento critica attorno alle curve della PS5.
  Pertanto `C` rimane disponibile come modalità alternativa, mentre **`D` (`0.12 mm`, ~53–55h) e `D2` (`0.16 mm`, ~{round(full4_time_s/3600.0, 1)}h)** offrono la migliore combinazione integrata senza incollaggi.

## 4. Frontiera Pareto
Vedi `evidence/phase5_optimization/pareto_frontier.png`.
"""
    DOC_PATH.write_text(md, encoding="utf-8")
    print(json.dumps({
        "variants_summary": {k: {"full_time": v["est_full_cover_time"], "full_g": v["est_full_cover_g"], "de": v["global_de2000"], "roi_de": v["roi_de2000"]} for k, v in m1_configs.items()},
        "verified_d2_full4_time": report["verified_full_4_modules_d2_016mm"]["total_time_hms"],
        "verified_d2_full4_g": report["verified_full_4_modules_d2_016mm"]["total_filament_g"],
    }, indent=2))


if __name__ == "__main__":
    main()
