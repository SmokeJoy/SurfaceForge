"""Priority 1 & 2 Trial: Apply real Jason & Lucia PNG onto real PS5 Cover_Opposta_Superiore patch.

Generates comparative previews (Original, Direct Color, Hybrid Beer-Lambert, Hybrid Kubelka-Munk,
Nozzle 0.4mm effective low-pass + layer-discretized theoretical simulation), exports 3MF at
0.08 mm and 0.12 mm layer heights, and validates both via AnycubicSlicerNext CLI.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine.export.threemf import MaterialSpec, export_multimaterial_3mf, validate_3mf_archive
from engine.geometry.conformal_layers import run_direct_color, run_hybrid_conformal
from engine.geometry.ps5_patch import extract_ps5_cover_patch
from engine.optics.beer_lambert import Filament, linear_to_srgb, srgb_to_linear
from engine.optics.metrics import evaluate_image_metrics
from prototypes.phase2_color_benchmark import EXE, check_mesh_quality, verify_gcode_spatial

sys.path.insert(0, str(ROOT / "research" / "repositories" / "anycubic-slicer-mcp"))
from anycubic_mcp.presets import PresetStore
from anycubic_mcp import slicer as ac_slicer
import shutil
import tempfile
import time


OUT_DIR = ROOT / "evidence" / "phase3_ps5_jason_lucia"
IMG_PATH = ROOT / "fixtures" / "SurfaceForge_Jason_Lucia_test.png"
PRINTER = "Anycubic Kobra 3 0.4 nozzle"
FILAMENT = "Anycubic PLA @Anycubic Kobra 3 0.4 nozzle"
PROCESS_BY_LH = {
    0.08: "0.08mm Standard @Anycubic Kobra 3 0.4 nozzle",
    0.12: "0.12mm Standard @Anycubic Kobra 3 0.4 nozzle",
}


def _arr_to_img(arr: np.ndarray) -> Image.Image:
    u8 = np.round(np.flipud(np.clip(arr, 0.0, 1.0)) * 255.0).astype(np.uint8)
    return Image.fromarray(u8, mode="RGB")


def _slice_ps5_patch(label: str, threemf_path: Path, lh: float, enable_support: int = 1) -> dict[str, object]:
    store = PresetStore()
    work = Path(tempfile.mkdtemp(prefix=f"sf3_{label}_"))
    try:
        configs, fil_cfgs = ac_slicer.preset_configs(store, PRINTER, PROCESS_BY_LH[lh], [FILAMENT, FILAMENT])
        ac_slicer.set_colours(fil_cfgs, ["#18181A", "#F2F0EA"])
        ac_slicer.apply_overrides(
            configs,
            {
                "enable_support": enable_support,
                "sparse_infill_density": "100%",
                "layer_height": lh,
                "initial_layer_print_height": lh,
                "wall_loops": 2,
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
                "--export-3mf", f"{label}.gcode.3mf",
                threemf_path.name,
            ],
            cwd=work,
            timeout=240,
        )
        slice_s = round(time.perf_counter() - t0, 2)
        gcodes = sorted((work / "out").glob("plate_*.gcode"))
        if code != 0 or not gcodes:
            return {"ok": False, "exit_code": code, "slice_s": slice_s, "log": log[-1000:]}
        return {"ok": True, "layer_height_mm": lh, "slice_time_s": slice_s, **verify_gcode_spatial(gcodes[0])}
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not IMG_PATH.is_file():
        raise FileNotFoundError(f"Missing Jason & Lucia test image: {IMG_PATH}")

    # 1. Extract real PS5 Cover_Opposta_Superiore 90x90 mm patch (read-only)
    spec, patch_stats = extract_ps5_cover_patch(
        y_range_mm=(-45.0, 45.0),
        z_range_mm=(250.0, 340.0),
        nx=180,  # 0.5 mm/cell (nozzle 0.4 mm printable)
        ny=180,
        flatten_bottom_for_support_free=False,
    )

    raw = Image.open(IMG_PATH).convert("L")
    # Fit centered square or letterbox-pad to 180x180
    img = raw.resize((180, 180), Image.Resampling.LANCZOS)
    img.save(OUT_DIR / "01_original.png")

    base_black = Filament(name="PLA Matte Black", rgb=(24, 24, 26), td_mm=0.35)
    top_white = Filament(name="PLA Ivory White", rgb=(242, 240, 234), td_mm=2.20)

    res_dir = run_direct_color(spec, img, base_black, top_white)
    res_bl_008 = run_hybrid_conformal(spec, img, base_black, top_white, layer_height_mm=0.08, optical_model="beer_lambert")
    res_km_008 = run_hybrid_conformal(spec, img, base_black, top_white, layer_height_mm=0.08, optical_model="kubelka_munk")
    res_bl_012 = run_hybrid_conformal(spec, img, base_black, top_white, layer_height_mm=0.12, optical_model="beer_lambert")

    im_dir = _arr_to_img(res_dir.simulated_srgb)
    im_bl = _arr_to_img(res_bl_008.simulated_srgb)
    im_km = _arr_to_img(res_km_008.simulated_srgb)

    # Simulate effective 0.4 mm nozzle physical lateral blur + subsurface diffusion (sigma=0.45 mm -> 0.9 px at 0.5 mm/px)
    eff_lin = gaussian_filter(srgb_to_linear(res_bl_008.simulated_srgb), sigma=(0.9, 0.9, 0.0), mode="nearest")
    eff_srgb = linear_to_srgb(eff_lin)
    im_eff = _arr_to_img(eff_srgb)
    eff_metrics = evaluate_image_metrics(res_bl_008.target_srgb, eff_srgb)

    im_dir.save(OUT_DIR / "02_direct_color.png")
    im_bl.save(OUT_DIR / "03_hybrid_beer_lambert.png")
    im_km.save(OUT_DIR / "04_hybrid_kubelka_munk.png")
    im_eff.save(OUT_DIR / "05_nozzle_04mm_effective.png")

    # Comparison sheet (2x2)
    w, h = im_bl.size
    sheet = Image.new("RGB", (w * 2 + 18, h * 2 + 48), (22, 22, 26))
    draw = ImageDraw.Draw(sheet)
    tiles = [
        ("Original", img.convert("RGB")),
        ("Direct Color", im_dir),
        ("Hybrid BL (0.08mm)", im_bl),
        ("Nozzle 0.4mm Effective", im_eff),
    ]
    for idx, (lbl, tile) in enumerate(tiles):
        r, c = divmod(idx, 2)
        x0 = 6 + c * (w + 6)
        y0 = 20 + r * (h + 22)
        sheet.paste(tile, (x0, y0))
        draw.text((x0 + 4, y0 - 16), lbl, fill=(240, 240, 240))
    sheet.save(OUT_DIR / "06_comparison_sheet.png")

    # Export 0.08 mm and 0.12 mm 3MFs
    def export_res(res, path: Path):
        parts = [
            (
                mname,
                mesh,
                MaterialSpec(
                    name=top_white.name if "White" in mname else base_black.name,
                    rgb=top_white.rgb if "White" in mname else base_black.rgb,
                    extruder=2 if "White" in mname else 1,
                ),
            )
            for mname, mesh in res.meshes.items()
        ]
        export_multimaterial_3mf(parts, path)
        return validate_3mf_archive(path)

    p_008 = OUT_DIR / "ps5_patch_jason_lucia_008mm.3mf"
    p_012 = OUT_DIR / "ps5_patch_jason_lucia_012mm.3mf"
    val_008 = export_res(res_bl_008, p_008)
    val_012 = export_res(res_bl_012, p_012)

    report = {
        "ps5_patch_stats": patch_stats,
        "patch_dimensions_mm": [spec.width_mm, spec.height_mm, round(spec.base_thickness_mm, 3)],
        "grid_resolution": [spec.ny, spec.nx, round(spec.width_mm / spec.nx, 3)],
        "metrics_theoretical_discretized": {
            "direct_color": {k: round(v, 4) for k, v in (res_dir.metrics or {}).items()},
            "hybrid_bl_008mm": {k: round(v, 4) for k, v in (res_bl_008.metrics or {}).items()},
            "hybrid_km_008mm": {k: round(v, 4) for k, v in (res_km_008.metrics or {}).items()},
            "hybrid_bl_012mm": {k: round(v, 4) for k, v in (res_bl_012.metrics or {}).items()},
            "nozzle_04mm_effective_sim": {k: round(v, 4) for k, v in eff_metrics.items()},
        },
        "mesh_quality_008mm": {k: check_mesh_quality(m) for k, m in res_bl_008.meshes.items()},
        "max_outer_deviation_008mm": round(res_bl_008.max_outer_deviation_mm, 6),
        "threemf_validation_008mm": val_008,
        "threemf_validation_012mm": val_012,
    }
    if EXE.is_file():
        report["slicer_008mm"] = _slice_ps5_patch("ps5_jl_008", p_008, 0.08, enable_support=1)
        report["slicer_012mm"] = _slice_ps5_patch("ps5_jl_012", p_012, 0.12, enable_support=1)

    (OUT_DIR / "ps5_jason_lucia_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"PS5 Jason & Lucia trial complete in {OUT_DIR}")


if __name__ == "__main__":
    main()
