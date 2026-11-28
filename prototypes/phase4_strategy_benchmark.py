"""Phase 4 Priority 6: 4-Strategy Optical/Geometric Benchmark + 0.2 mm Nozzle & Variable Layer Height Audit.

Compares on the same curved PS5 Cover_Opposta patch (Jason & Lucia + Vice City):
  A) Hybrid Beer-Lambert
  B) Hybrid Kubelka-Munk
  C) Hybrid Empirical LUT (using a controlled simulated measurement table to test end-to-end)
  D) Adaptive Hybrid (Swap-budget reduction outside facial ROI)
And evaluates Anycubic Kobra 3 0.2 mm nozzle (0.10 mm layer) vs 0.4 mm nozzle (0.08/0.12 mm)
plus variable/adaptive layer height CLI support.
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys
import tempfile
import time
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research" / "repositories" / "anycubic-slicer-mcp"))

from engine.export.threemf import MaterialSpec, export_multimaterial_3mf
from engine.geometry.ps5_patch import extract_ps5_cover_patch
from engine.optics.beer_lambert import linear_to_srgb
from engine.optics.kubelka_munk import KMFilament, predict_stack_km
from engine.optics.metrics import delta_e_2000, evaluate_image_metrics
from engine.optics.multifilament import (
    build_multifilament_gamut,
    default_vice_city_8_palette,
    match_image_adaptive_swap_budget,
    match_image_to_gamut,
)
from prototypes.phase3_multicolor_8slot_demo import JL_IMG, build_vice_city_composite
from prototypes.phase4_full_cover_gtavi import slice_module_anycubic
from prototypes.phase2_color_benchmark import verify_gcode_spatial
from anycubic_mcp.presets import EXE as ANYCUBIC_EXE, PresetStore
from anycubic_mcp import slicer as ac_slicer

OUT_DIR = ROOT / "evidence" / "phase4_strategies"


def _build_simulated_empirical_lut(palette, layer_height_mm: float = 0.12, max_layers: int = 6) -> dict[tuple[int, int, int], tuple[float, float, float]]:
    """Build a synthetic empirical LUT (marked simulated) with realistic +8% opacity shift."""
    km_fils = [KMFilament.from_filament(f) for f in palette]
    t_levels = np.arange(1, max_layers + 1, dtype=np.float64) * (layer_height_mm * 1.08)
    lut: dict[tuple[int, int, int], tuple[float, float, float]] = {}
    for b_i, km_b in enumerate(km_fils):
        for t_i, km_t in enumerate(km_fils):
            if b_i == t_i:
                continue
            srgb = linear_to_srgb(predict_stack_km([(km_t, t_levels)], km_b))
            for k_idx, rgb in enumerate(srgb, 1):
                lut[(b_i, t_i, k_idx)] = (float(rgb[0]), float(rgb[1]), float(rgb[2]))
    return lut


def _slice_with_profile(
    threemf_path: Path,
    printer: str,
    process: str,
    filament: str,
    layer_height: float,
    nozzle_mm: float,
    n_fil: int = 8,
    extra_overrides: dict[str, object] | None = None,
) -> dict[str, object]:
    if not ANYCUBIC_EXE.is_file():
        return {"ok": False, "error": "AnycubicSlicerNext missing"}
    store = PresetStore()
    palette = default_vice_city_8_palette()
    work = Path(tempfile.mkdtemp(prefix=f"sf4_noz_{nozzle_mm}_"))
    try:
        configs, fil_cfgs = ac_slicer.preset_configs(store, printer, process, [filament] * n_fil)
        hex_cols = [f"#{f.rgb[0]:02X}{f.rgb[1]:02X}{f.rgb[2]:02X}" for f in palette[:n_fil]]
        ac_slicer.set_colours(fil_cfgs, hex_cols)
        configs["machine"]["extruder_colour"] = hex_cols
        configs["machine"]["extruder_offset"] = ["0x0"] * n_fil
        configs["machine"]["nozzle_diameter"] = [str(nozzle_mm)] * n_fil
        configs["machine"]["retract_length"] = ["1"] * n_fil
        configs["machine"]["retraction_distances_when_cut"] = ["0"] * n_fil
        configs["process"]["flush_volumes_matrix"] = ["280"] * (n_fil * n_fil)
        configs["process"]["flush_volumes_vector"] = ["140"] * (2 * n_fil)

        ov: dict[str, object] = {
            "enable_support": 1,
            "enable_prime_tower": 1,
            "sparse_infill_density": "100%",
            "layer_height": layer_height,
            "initial_layer_print_height": layer_height,
            "wipe_tower_x": 125.0,
            "wipe_tower_y": 208.0,
            "prime_tower_width": 25.0,
        }
        if extra_overrides:
            ov.update(extra_overrides)
        ac_slicer.apply_overrides(configs, ov, fil_cfgs[1:])
        settings = ac_slicer.write_settings(work, configs, fil_cfgs)
        shutil.copy2(threemf_path, work / threemf_path.name)
        (work / "out").mkdir()

        t0 = time.perf_counter()
        code, log = ac_slicer.run_cli(
            ["--slice", "0", "--outputdir", "out", *settings, "--arrange", "1", "--orient", "0", threemf_path.name],
            cwd=work,
            timeout=300,
        )
        dt = round(time.perf_counter() - t0, 2)
        gcodes = sorted((work / "out").glob("plate_*.gcode"))
        if code != 0 or not gcodes:
            return {"ok": False, "exit_code": int(code), "slice_time_s": dt, "log_tail": log[-600:]}
        info = verify_gcode_spatial(gcodes[0])
        info["ok"] = True
        info["slice_time_s"] = dt
        return info
    finally:
        shutil.rmtree(work, ignore_errors=True)


def run_benchmark() -> dict[str, object]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    palette = default_vice_city_8_palette()
    target_img = build_vice_city_composite(size=120)
    target_arr = np.flipud(np.asarray(target_img, dtype=np.float64) / 255.0)

    # Compute exact foreground ROI mask of Jason & Lucia (right-center character region)
    yy, xx = np.mgrid[0:120, 0:120].astype(np.float64)
    u = xx / 119.0
    if JL_IMG.is_file():
        jl = Image.open(JL_IMG).convert("RGBA").resize((120, 120), Image.Resampling.LANCZOS)
        jl_arr = np.asarray(jl, dtype=np.float64) / 255.0
        gray = 0.299 * jl_arr[..., 0] + 0.587 * jl_arr[..., 1] + 0.114 * jl_arr[..., 2]
        roi_mask = np.flipud((jl_arr[..., 3] > 0.5) & ((gray < 0.92) | (u > 0.38)))
    else:
        roi_mask = u > 0.35

    emp_lut = _build_simulated_empirical_lut(palette, layer_height_mm=0.12, max_layers=6)
    strategies = {}

    for label, mode in [
        ("A_hybrid_beer_lambert", "beer_lambert"),
        ("B_hybrid_kubelka_munk", "kubelka_munk"),
        ("C_hybrid_empirical_lut_simulated", "empirical_lut"),
    ]:
        t0 = time.perf_counter()
        gamut = build_multifilament_gamut(
            palette,
            model=mode,
            layer_height_mm=0.12,
            max_top_layers=6,
            empirical_lut=emp_lut if mode == "empirical_lut" else None,
        )
        states, sim = match_image_to_gamut(target_arr, gamut, top_k_ciede2000=8, selective_dither_de_threshold=4.0)
        dt = round(time.perf_counter() - t0, 4)

        m_all = evaluate_image_metrics(target_arr, sim, blur_sigma_px=1.5)
        m_roi = evaluate_image_metrics(target_arr[roi_mask][None, :, :], sim[roi_mask][None, :, :], blur_sigma_px=1.0)
        strategies[label] = {
            "source_tag": "simulated",
            "solve_time_s": dt,
            "unique_states_used": int(len(np.unique(states))),
            "unique_states_roi": int(len(np.unique(states[roi_mask]))),
            "unique_states_bg": int(len(np.unique(states[~roi_mask]))),
            "global_metrics": {k: round(v, 4) for k, v in m_all.items()},
            "facial_roi_metrics": {k: round(v, 4) for k, v in m_roi.items()},
        }

    # Strategy D: Adaptive Hybrid swap-budget with ROI protection
    t0 = time.perf_counter()
    gamut_km = build_multifilament_gamut(palette, model="kubelka_munk", layer_height_mm=0.12, max_top_layers=6)
    states_d, sim_d, d_stats = match_image_adaptive_swap_budget(
        target_arr,
        gamut_km,
        roi_mask=roi_mask,
        roi_dither_de_threshold=4.0,
        bg_max_top_layers=3,
        bg_swap_budget_penalty=2.0,
        max_bg_active_states=20,
    )
    dt_d = round(time.perf_counter() - t0, 4)
    m_all_d = evaluate_image_metrics(target_arr, sim_d, blur_sigma_px=1.5)
    m_roi_d = evaluate_image_metrics(target_arr[roi_mask][None, :, :], sim_d[roi_mask][None, :, :], blur_sigma_px=1.0)
    strategies["D_adaptive_hybrid_roi_swap_budget"] = {
        "source_tag": "simulated",
        "solve_time_s": dt_d,
        "unique_states_used": int(len(np.unique(states_d))),
        "unique_states_roi": int(len(np.unique(states_d[roi_mask]))),
        "unique_states_bg": int(len(np.unique(states_d[~roi_mask]))),
        "adaptive_details": d_stats,
        "global_metrics": {k: round(v, 4) for k, v in m_all_d.items()},
        "facial_roi_metrics": {k: round(v, 4) for k, v in m_roi_d.items()},
    }

    # Nozzle 0.4 mm (0.12, 0.08) vs Nozzle 0.2 mm (0.10 mm) & Variable Layer Height test on Vice City 8-color patch
    vc_3mf = ROOT / "evidence" / "phase3_multicolor" / "vice_city_8color.3mf"
    nozzle_study = {}
    if vc_3mf.is_file() and ANYCUBIC_EXE.is_file():
        nozzle_study["nozzle_04_lh_012"] = _slice_with_profile(
            vc_3mf,
            "Anycubic Kobra 3 0.4 nozzle",
            "0.12mm Standard @Anycubic Kobra 3 0.4 nozzle",
            "Anycubic PLA @Anycubic Kobra 3 0.4 nozzle",
            layer_height=0.12,
            nozzle_mm=0.4,
        )
        nozzle_study["nozzle_04_lh_008"] = _slice_with_profile(
            vc_3mf,
            "Anycubic Kobra 3 0.4 nozzle",
            "0.08mm Standard @Anycubic Kobra 3 0.4 nozzle",
            "Anycubic PLA @Anycubic Kobra 3 0.4 nozzle",
            layer_height=0.08,
            nozzle_mm=0.4,
        )
        nozzle_study["nozzle_02_lh_010"] = _slice_with_profile(
            vc_3mf,
            "Anycubic Kobra 3 0.2 nozzle",
            "0.10mm Standard @Anycubic Kobra 3 0.2 nozzle",
            "Anycubic PLA @Anycubic Kobra 3 0.2 nozzle",
            layer_height=0.10,
            nozzle_mm=0.2,
        )
        nozzle_study["variable_layer_height_cli_support"] = {
            "slicer_knows_adaptive_layer_height": bool(ac_slicer.slicer_knows("adaptive_layer_height")),
            "slicer_knows_layer_height_table": bool(ac_slicer.slicer_knows("layer_height_table")),
            "note": "AnycubicSlicerNext / OrcaSlicer CLI does not expose interactive GUI variable-layer-height spline editing cleanly via JSON flags; fixed 0.08/0.10/0.12 mm presets ensure deterministic optical thickness mapping.",
        }

    out = {
        "strategies_comparison": strategies,
        "nozzle_and_layer_study": nozzle_study,
    }
    (OUT_DIR / "strategy_benchmark.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    res = run_benchmark()
    print(json.dumps({
        k: {
            "mean_de2000": v["global_metrics"]["mean_delta_e_2000"],
            "roi_de2000": v["facial_roi_metrics"]["mean_delta_e_2000"],
            "ssim": v["global_metrics"]["ssim"],
            "unique_states_bg": v["unique_states_bg"],
        }
        for k, v in res["strategies_comparison"].items()
    }, indent=2))
