"""Prototype 01 Benchmark: Compare Direct Color, Spatial Dithering, and Conformal Optical Stratification.

Generates synthetic wavy panel + calibration grayscale image, executes all three
approaches on identical inputs, exports multi-material 3MF files, validates
printability & 3MF reload, and records metrics + preview PNGs.
"""

from __future__ import annotations

import json
from pathlib import Path
import time
import tracemalloc
import numpy as np
from PIL import Image

from engine.export.threemf import MaterialSpec, export_multimaterial_3mf, validate_3mf_archive
from engine.geometry.conformal_layers import (
    ApproachResult,
    run_direct_color,
    run_optical_conformal,
    run_spatial_dithering,
)
from engine.geometry.wavy_fixture import (
    WavySurfaceSpec,
    generate_calibration_grayscale_image,
    generate_wavy_panel_mesh,
)
from engine.optics.beer_lambert import Filament
from engine.printability.checks import PrinterProfile, check_meshes_printability


ROOT = Path(__file__).resolve().parent.parent
FIXTURES_DIR = ROOT / "fixtures"
EVIDENCE_DIR = ROOT / "evidence" / "prototype_01"


def _save_preview_png(arr_srgb: np.ndarray, path: Path) -> None:
    """Save normalized float RGB/gray array (ny, nx, 3) oriented top-up as PNG."""
    clipped = np.clip(arr_srgb, 0.0, 1.0)
    u8 = np.round(np.flipud(clipped) * 255.0).astype(np.uint8)
    Image.fromarray(u8, mode="RGB").save(path)


def _save_error_heatmap(target_srgb: np.ndarray, sim_srgb: np.ndarray, path: Path) -> None:
    """Save absolute sRGB error heatmap (amplified x3 for visual clarity)."""
    err = np.mean(np.abs(target_srgb - sim_srgb), axis=-1)
    vis = np.clip(err * 3.0, 0.0, 1.0)
    rgb = np.stack([vis, np.zeros_like(vis), 1.0 - vis], axis=-1) * vis[..., None]
    _save_preview_png(rgb, path)


def run_benchmark() -> dict[str, object]:
    FIXTURES_DIR.mkdir(parents=True, exist_ok=True)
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
    panel_mesh = generate_wavy_panel_mesh(spec)
    panel_stl_path = FIXTURES_DIR / "wavy_panel.stl"
    panel_mesh.export(panel_stl_path)

    cal_img = generate_calibration_grayscale_image(size=256)
    cal_img_path = FIXTURES_DIR / "calibration_gray.png"
    cal_img.save(cal_img_path)

    base_black = Filament(name="PLA Matte Black", rgb=(24, 24, 26), td_mm=0.35)
    top_white = Filament(
        name="PLA Ivory White",
        rgb=(242, 240, 234),
        td_mm=2.20,
        min_thickness_mm=0.08,
        max_thickness_mm=1.60,
    )
    printer = PrinterProfile()

    runners = [
        ("A_direct_color", "direct_color.3mf", lambda: run_direct_color(spec, cal_img, base_black, top_white)),
        ("B_dithering_fs", "dithering.3mf", lambda: run_spatial_dithering(spec, cal_img, base_black, top_white, method="floyd_steinberg")),
        ("C_optical_conformal", "optical_conformal.3mf", lambda: run_optical_conformal(spec, cal_img, base_black, top_white)),
    ]

    results: dict[str, object] = {
        "fixture": {
            "wavy_panel_stl": str(panel_stl_path),
            "calibration_gray_png": str(cal_img_path),
            "panel_dimensions_mm": [spec.width_mm, spec.height_mm, spec.base_thickness_mm],
            "grid_resolution": [spec.ny, spec.nx],
            "panel_is_watertight": bool(panel_mesh.is_watertight),
            "panel_volume_mm3": float(panel_mesh.volume),
        },
        "filaments": {
            "base": {"name": base_black.name, "rgb": list(base_black.rgb), "td_mm": base_black.td_mm},
            "top": {"name": top_white.name, "rgb": list(top_white.rgb), "td_mm": top_white.td_mm},
        },
        "approaches": {},
    }

    saved_target = False
    for label, out_name, fn in runners:
        tracemalloc.start()
        t0 = time.perf_counter()
        res: ApproachResult = fn()
        elapsed_s = time.perf_counter() - t0
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        if not saved_target:
            _save_preview_png(res.target_srgb, EVIDENCE_DIR / "target_sampled.png")
            saved_target = True
        _save_preview_png(res.simulated_srgb, EVIDENCE_DIR / f"sim_{label}.png")
        _save_error_heatmap(res.target_srgb, res.simulated_srgb, EVIDENCE_DIR / f"err_{label}.png")

        parts = []
        for idx, (mname, mesh) in enumerate(res.meshes.items()):
            is_white = "White" in mname
            mat = MaterialSpec(
                name=top_white.name if is_white else base_black.name,
                rgb=top_white.rgb if is_white else base_black.rgb,
                extruder=2 if is_white else 1,
            )
            parts.append((mname, mesh, mat))

        out_3mf = EVIDENCE_DIR / out_name
        export_multimaterial_3mf(parts, out_3mf)
        val_3mf = validate_3mf_archive(out_3mf)
        print_chk = check_meshes_printability(
            res.meshes,
            profile=printer,
            min_thickness_map_mm=res.thickness_map_mm,
        )

        total_faces = sum(len(m.faces) for m in res.meshes.values())
        total_vol = sum(float(m.volume) for m in res.meshes.values())
        results["approaches"][label] = {
            "runtime_s": round(elapsed_s, 4),
            "peak_ram_mb": round(peak_bytes / (1024 * 1024), 2),
            "total_triangles": int(total_faces),
            "total_volume_mm3": round(total_vol, 3),
            "volume_diff_vs_panel_mm3": round(total_vol - float(panel_mesh.volume), 4),
            "max_outer_deviation_mm": round(res.max_outer_deviation_mm, 6),
            "mean_delta_e_76": round(res.mean_delta_e, 3),
            "p95_delta_e_76": round(res.p95_delta_e, 3),
            "blurred_mean_delta_e_76": round(res.blurred_mean_delta_e, 3),
            "rmse_luminance": round(res.rmse_luminance, 4),
            "threemf_file": str(out_3mf),
            "threemf_size_kb": round(out_3mf.stat().st_size / 1024.0, 1),
            "threemf_validation": val_3mf,
            "printability": print_chk,
        }

    report_path = EVIDENCE_DIR / "benchmark_results.json"
    report_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


if __name__ == "__main__":
    summary = run_benchmark()
    print(json.dumps(summary, indent=2))
