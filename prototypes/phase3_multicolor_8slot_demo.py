"""Priority 3 & 4 Demo: 8-filament Vice City + Jason & Lucia on real PS5 patch geometry.

Benchmarks Beer-Lambert LUT vs Kubelka-Munk LUT vs Direct 8-color on the 8-filament
experimental palette (Black, White, Purple, Fuchsia, Pink, Orange, Yellow, Turquoise),
exports an 8-slot multi-material 3MF, and runs real AnycubicSlicerNext 8-filament slicing.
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

from engine.export.threemf import MaterialSpec, export_multimaterial_3mf, validate_3mf_archive
from engine.geometry.ps5_patch import extract_ps5_cover_patch
from engine.optics.multifilament import (
    default_vice_city_8_palette,
    run_multicolor_hybrid_conformal,
)
from prototypes.phase2_color_benchmark import EXE, check_mesh_quality, verify_gcode_spatial

sys.path.insert(0, str(ROOT / "research" / "repositories" / "anycubic-slicer-mcp"))
from anycubic_mcp.presets import PresetStore
from anycubic_mcp import slicer as ac_slicer


OUT_DIR = ROOT / "evidence" / "phase3_multicolor"
JL_IMG = ROOT / "fixtures" / "SurfaceForge_Jason_Lucia_test.png"
PRINTER = "Anycubic Kobra 3 0.4 nozzle"
PROCESS = "0.12mm Standard @Anycubic Kobra 3 0.4 nozzle"
FILAMENT = "Anycubic PLA @Anycubic Kobra 3 0.4 nozzle"


def build_vice_city_composite(size: int = 160) -> Image.Image:
    """Compose tropical Vice City sunset/palms/turquoise backdrop with real Jason & Lucia foreground."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64)
    u = xx / (size - 1)
    v = yy / (size - 1)

    # Tropical sunset gradient (top turquoise -> purple -> fuchsia -> pink -> orange/yellow horizon)
    bg = np.zeros((size, size, 3), dtype=np.float64)
    c_turq = np.array([0, 172, 193], dtype=np.float64) / 255.0
    c_purp = np.array([91, 44, 142], dtype=np.float64) / 255.0
    c_fuch = np.array([216, 27, 122], dtype=np.float64) / 255.0
    c_oran = np.array([245, 124, 0], dtype=np.float64) / 255.0
    c_yell = np.array([253, 216, 53], dtype=np.float64) / 255.0

    for row in range(size):
        t = v[row, 0]
        if t < 0.25:
            a = t / 0.25
            col = (1 - a) * c_turq + a * c_purp
        elif t < 0.55:
            a = (t - 0.25) / 0.30
            col = (1 - a) * c_purp + a * c_fuch
        elif t < 0.80:
            a = (t - 0.55) / 0.25
            col = (1 - a) * c_fuch + a * c_oran
        else:
            a = (t - 0.80) / 0.20
            col = (1 - a) * c_oran + a * c_yell
        bg[row, :, :] = col

    # Sun disc
    sun = ((u - 0.22) ** 2 + (v - 0.52) ** 2) < 0.015
    bg = np.where(sun[..., None], c_yell, bg)

    # Composite Jason & Lucia on right 65% where subject is darker/foreground
    if JL_IMG.is_file():
        jl = Image.open(JL_IMG).convert("RGBA").resize((size, size), Image.Resampling.LANCZOS)
        jl_arr = np.asarray(jl, dtype=np.float64) / 255.0
        # Mask out bright white background of the cutout around the characters
        gray = 0.299 * jl_arr[..., 0] + 0.587 * jl_arr[..., 1] + 0.114 * jl_arr[..., 2]
        fg_mask = (jl_arr[..., 3] > 0.5) & ((gray < 0.92) | (u > 0.38))
        bg = np.where(fg_mask[..., None], jl_arr[..., :3], bg)

    return Image.fromarray(np.round(np.clip(bg, 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGB")


def _arr_to_img(arr: np.ndarray) -> Image.Image:
    u8 = np.round(np.flipud(np.clip(arr, 0.0, 1.0)) * 255.0).astype(np.uint8)
    return Image.fromarray(u8, mode="RGB")


def slice_8color_anycubic(threemf_path: Path, palette) -> dict[str, object]:
    """Slice 8-filament 3MF in AnycubicSlicerNext (0.12 mm) and verify multi-extruder usage."""
    store = PresetStore()
    work = Path(tempfile.mkdtemp(prefix="sf3_8col_"))
    try:
        configs, fil_cfgs = ac_slicer.preset_configs(store, PRINTER, PROCESS, [FILAMENT] * len(palette))
        hex_cols = [f"#{f.rgb[0]:02X}{f.rgb[1]:02X}{f.rgb[2]:02X}" for f in palette]
        ac_slicer.set_colours(fil_cfgs, hex_cols)
        ac_slicer.apply_overrides(
            configs,
            {
                "enable_support": 1,
                "sparse_infill_density": "100%",
                "layer_height": 0.12,
                "initial_layer_print_height": 0.12,
                "wall_loops": 2,
                "wipe_tower_x": 125.0,
                "wipe_tower_y": 210.0,
                "prime_tower_width": 25.0,
            },
            fil_cfgs[1:],
        )
        settings = ac_slicer.write_settings(work, configs, fil_cfgs)
        shutil.copy2(threemf_path, work / threemf_path.name)
        (work / "out").mkdir()
        t0 = time.perf_counter()
        code, log = ac_slicer.run_cli(
            [
                "--slice", "0",
                "--outputdir", "out",
                *settings,
                "--arrange", "1",
                "--orient", "0",
                "--export-3mf", "vice_city_8col.gcode.3mf",
                threemf_path.name,
            ],
            cwd=work,
            timeout=300,
        )
        slice_s = round(time.perf_counter() - t0, 2)
        gcodes = sorted((work / "out").glob("plate_*.gcode"))
        if code != 0 or not gcodes:
            return {"ok": False, "exit_code": code, "slice_s": slice_s, "log": log[-1200:]}
        return {"ok": True, "slice_time_s": slice_s, **verify_gcode_spatial(gcodes[0])}
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    palette = default_vice_city_8_palette()
    target_img = build_vice_city_composite(size=160)
    target_img.save(OUT_DIR / "vice_city_target.png")

    spec, _ = extract_ps5_cover_patch(
        y_range_mm=(-45.0, 45.0),
        z_range_mm=(250.0, 340.0),
        nx=120,  # 0.75 mm/cell for rapid 8-color trial
        ny=120,
        flatten_bottom_for_support_free=False,
    )

    # Compare Direct 8-color (max_top_layers=0) vs Hybrid 8-color Beer-Lambert vs Kubelka-Munk
    res_dir = run_multicolor_hybrid_conformal(spec, target_img, palette, model="beer_lambert", max_top_layers=0, selective_dither_de=0.0)
    res_bl = run_multicolor_hybrid_conformal(spec, target_img, palette, model="beer_lambert", layer_height_mm=0.12, max_top_layers=6, selective_dither_de=4.0)
    res_km = run_multicolor_hybrid_conformal(spec, target_img, palette, model="kubelka_munk", layer_height_mm=0.12, max_top_layers=6, selective_dither_de=4.0)

    _arr_to_img(res_dir.simulated_srgb).save(OUT_DIR / "vice_city_direct8.png")
    _arr_to_img(res_bl.simulated_srgb).save(OUT_DIR / "vice_city_hybrid8_bl.png")
    _arr_to_img(res_km.simulated_srgb).save(OUT_DIR / "vice_city_hybrid8_km.png")

    parts = []
    for mname, (mesh, f_idx) in res_bl.meshes.items():
        fil = palette[f_idx]
        parts.append((mname, mesh, MaterialSpec(name=fil.name, rgb=fil.rgb, extruder=f_idx + 1)))

    out_3mf = OUT_DIR / "vice_city_8color.3mf"
    export_multimaterial_3mf(parts, out_3mf)

    report = {
        "palette": [{"slot": i + 1, "name": f.name, "rgb": list(f.rgb), "td_mm": f.td_mm} for i, f in enumerate(palette)],
        "direct_8color": {
            "solve_time_s": res_dir.solve_time_s,
            "used_slots": [i + 1 for i in res_dir.used_filament_indices],
            "metrics": res_dir.metrics,
            "part_count": len(res_dir.meshes),
        },
        "hybrid_8color_beer_lambert": {
            "solve_time_s": res_bl.solve_time_s,
            "used_slots": [i + 1 for i in res_bl.used_filament_indices],
            "metrics": res_bl.metrics,
            "max_outer_deviation_mm": res_bl.max_outer_deviation_mm,
            "part_count": len(res_bl.meshes),
            "all_watertight": all(check_mesh_quality(m)["is_watertight"] for m, _ in res_bl.meshes.values()),
            "total_degenerate_triangles": sum(check_mesh_quality(m)["degenerate_triangles"] for m, _ in res_bl.meshes.values()),
        },
        "hybrid_8color_kubelka_munk": {
            "solve_time_s": res_km.solve_time_s,
            "used_slots": [i + 1 for i in res_km.used_filament_indices],
            "metrics": res_km.metrics,
            "max_outer_deviation_mm": res_km.max_outer_deviation_mm,
            "part_count": len(res_km.meshes),
        },
        "threemf_validation": validate_3mf_archive(out_3mf),
    }
    if EXE.is_file():
        report["slicer_anycubic_8slot"] = slice_8color_anycubic(out_3mf, palette)

    (OUT_DIR / "multicolor_8slot_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"8-slot multicolor demo saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
