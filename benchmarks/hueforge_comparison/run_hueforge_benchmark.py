"""Reproducible monochrome benchmark runner (SurfaceForge vs optional legitimate HueForge output)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from engine.geometry.conformal_layers import run_hybrid_conformal
from engine.geometry.wavy_fixture import WavySurfaceSpec
from engine.optics.beer_lambert import Filament
from engine.optics.metrics import evaluate_image_metrics

OUT_DIR = Path(__file__).resolve().parent
DEFAULT_IMAGE = ROOT / "fixtures" / "SurfaceForge_Jason_Lucia_test.png"


def run_benchmark(
    hueforge_image: Path | None = None,
    hueforge_3mf: Path | None = None,
) -> dict[str, object]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    img = Image.open(DEFAULT_IMAGE).convert("RGB")
    spec = WavySurfaceSpec(width_mm=90.0, height_mm=90.0, base_thickness_mm=2.4, amp_x_mm=0.0, amp_y_mm=0.0, nx=180, ny=180)

    black = Filament("PLA Black", (24, 24, 26), td_mm=0.35)
    white = Filament("PLA White", (242, 240, 234), td_mm=2.20)

    res_bl = run_hybrid_conformal(spec, img, black, white, layer_height_mm=0.08, max_top_mm=0.96, optical_model="beer_lambert")
    res_km = run_hybrid_conformal(spec, img, black, white, layer_height_mm=0.08, max_top_mm=0.96, optical_model="kubelka_munk")

    # Save SurfaceForge deterministic preview for side-by-side inspection
    u8_km = np.round(np.flipud(np.clip(res_km.simulated_srgb, 0.0, 1.0)) * 255.0).astype(np.uint8)
    sf_preview = OUT_DIR / "surfaceforge_monochrome_008mm_preview.png"
    Image.fromarray(u8_km, mode="RGB").save(sf_preview)

    target_rgb = res_km.target_srgb
    report: dict[str, object] = {
        "protocol": {
            "image": str(DEFAULT_IMAGE.relative_to(ROOT)),
            "dimensions_mm": [90.0, 90.0],
            "nozzle_mm": 0.4,
            "layer_height_mm": 0.08,
            "filaments": ["PLA Black (#18181A)", "PLA White (#F2F0EA)"],
            "optical_params_source": "simulated (uncalibrated literature priors)",
        },
        "surfaceforge_beer_lambert": {
            "metrics": {k: round(v, 4) for k, v in (res_bl.metrics or {}).items()},
            "min_thickness_mm": round(float(np.min(res_bl.thickness_map_mm[res_bl.thickness_map_mm > 0])), 3),
            "max_thickness_mm": round(float(np.max(res_bl.thickness_map_mm)), 3),
        },
        "surfaceforge_kubelka_munk": {
            "metrics": {k: round(v, 4) for k, v in (res_km.metrics or {}).items()},
            "min_thickness_mm": round(float(np.min(res_km.thickness_map_mm[res_km.thickness_map_mm > 0])), 3),
            "max_thickness_mm": round(float(np.max(res_km.thickness_map_mm)), 3),
            "preview_path": str(sf_preview),
        },
        "hueforge_comparison": {
            "status": "NOT_RUN_NO_HUEFORGE_ARTIFACT",
            "note": "No legitimate HueForge reference output provided yet; cannot claim superiority or parity vs HueForge.",
        },
    }

    if hueforge_image is not None and hueforge_image.is_file():
        hf_pil = Image.open(hueforge_image).convert("RGB").resize((spec.nx, spec.ny), Image.Resampling.BILINEAR)
        hf_arr = np.flipud(np.asarray(hf_pil, dtype=np.float64) / 255.0)
        hf_metrics = evaluate_image_metrics(target_rgb, hf_arr, blur_sigma_px=1.5)
        report["hueforge_comparison"] = {
            "status": "COMPARED_IMAGE",
            "hueforge_image": str(hueforge_image),
            "metrics": {k: round(v, 4) for k, v in hf_metrics.items()},
        }
    if hueforge_3mf is not None and hueforge_3mf.is_file():
        import trimesh
        sc = trimesh.load(hueforge_3mf, force="scene")
        geoms = sc.geometry if isinstance(sc, trimesh.Scene) else {"default": sc}
        report["hueforge_3mf_summary"] = {
            "file": str(hueforge_3mf),
            "mesh_count": len(geoms),
            "total_volume_cm3": round(sum(float(m.volume) for m in geoms.values()) / 1000.0, 2),
        }

    (OUT_DIR / "surfaceforge_baseline_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Run SurfaceForge vs HueForge reproducible monochrome benchmark.")
    ap.add_argument("--hueforge-image", type=Path, default=None)
    ap.add_argument("--hueforge-3mf", type=Path, default=None)
    args = ap.parse_args()
    print(json.dumps(run_benchmark(args.hueforge_image, args.hueforge_3mf), indent=2))
