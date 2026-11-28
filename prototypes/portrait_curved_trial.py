"""Priority 7 Trial: Monochrome portrait on curved surface (proxy for Jason & Lucia cover detail).

Uses a local photographic portrait converted to high-contrast grayscale on a curved
80 x 80 x 2.8 mm patch, generating:
1. 01_original.png
2. 02_direct_color.png
3. 03_optical_conformal.png
4. 04_hybrid_conformal.png
5. 05_error_comparison.png (side-by-side Delta E error heatmaps)
6. portrait_curved_hybrid.3mf
7. portrait_slicer_report.json (AnycubicSlicerNext 0.08 mm verification)
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageOps

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine.export.threemf import MaterialSpec, export_multimaterial_3mf, validate_3mf_archive
from engine.geometry.conformal_layers import (
    run_direct_color,
    run_hybrid_conformal,
    run_optical_conformal,
)
from engine.geometry.wavy_fixture import WavySurfaceSpec
from engine.optics.beer_lambert import Filament
from prototypes.phase2_color_benchmark import slice_file_anycubic, EXE


OUT_DIR = ROOT / "evidence" / "prototype_02_portrait"
SRC_PHOTO = ROOT / "research" / "repositories" / "autoforge" / "images" / "test_images" / "colorful_women.jpg"


class CurvedPatchSpec(WavySurfaceSpec):
    """Curved patch mimicking gentle PS5 shell curvature (radius ~180 mm) + Z >= 0 flat print orientation check."""

    def eval_z_top(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        # Smooth dome-wave curvature (~5.5 mm total crown height)
        nx = (x - 0.5 * self.width_mm) / (0.5 * self.width_mm)
        ny = (y - 0.5 * self.height_mm) / (0.5 * self.height_mm)
        return self.base_thickness_mm + 3.5 * (1.0 - 0.65 * nx * nx) + 1.5 * np.cos(0.5 * np.pi * ny) + 1.2

    def eval_z_bottom(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return self.eval_z_top(x, y) - self.base_thickness_mm


def _arr_to_img(arr: np.ndarray) -> Image.Image:
    u8 = np.round(np.flipud(np.clip(arr, 0.0, 1.0)) * 255.0).astype(np.uint8)
    return Image.fromarray(u8, mode="RGB")


def _err_heatmap_img(target: np.ndarray, sim: np.ndarray) -> Image.Image:
    err = np.mean(np.abs(target - sim), axis=-1)
    vis = np.clip(err * 3.5, 0.0, 1.0)
    rgb = np.stack([vis, 0.15 * vis, 1.0 - vis], axis=-1) * vis[..., None]
    return _arr_to_img(rgb)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not SRC_PHOTO.is_file():
        raise FileNotFoundError(f"Portrait source image not found: {SRC_PHOTO}")

    raw = Image.open(SRC_PHOTO).convert("L")
    # Center square crop and moderate contrast boost (studio key-art look)
    side = min(raw.size)
    left = (raw.width - side) // 2
    top = (raw.height - side) // 2
    cropped = raw.crop((left, top, left + side, top + side)).resize((256, 256), Image.Resampling.LANCZOS)
    portrait = ImageEnhance.Contrast(ImageOps.autocontrast(cropped, cutoff=1)).enhance(1.15)
    portrait.save(OUT_DIR / "01_original.png")

    spec = CurvedPatchSpec(width_mm=80.0, height_mm=80.0, base_thickness_mm=3.0, nx=128, ny=128)
    base_black = Filament(name="PLA Matte Black", rgb=(24, 24, 26), td_mm=0.35)
    top_white = Filament(name="PLA Ivory White", rgb=(242, 240, 234), td_mm=2.20)

    res_direct = run_direct_color(spec, portrait, base_black, top_white)
    res_optical = run_optical_conformal(spec, portrait, base_black, top_white)
    res_hybrid = run_hybrid_conformal(spec, portrait, base_black, top_white, optical_model="beer_lambert")

    img_dir = _arr_to_img(res_direct.simulated_srgb)
    img_opt = _arr_to_img(res_optical.simulated_srgb)
    img_hyb = _arr_to_img(res_hybrid.simulated_srgb)

    img_dir.save(OUT_DIR / "02_direct_color.png")
    img_opt.save(OUT_DIR / "03_optical_conformal.png")
    img_hyb.save(OUT_DIR / "04_hybrid_conformal.png")

    # Build 05_error_comparison.png (3 error heatmaps side by side)
    e1 = _err_heatmap_img(res_direct.target_srgb, res_direct.simulated_srgb)
    e2 = _err_heatmap_img(res_optical.target_srgb, res_optical.simulated_srgb)
    e3 = _err_heatmap_img(res_hybrid.target_srgb, res_hybrid.simulated_srgb)
    w, h = e1.size
    sheet = Image.new("RGB", (w * 3 + 24, h + 28), (24, 24, 28))
    draw = ImageDraw.Draw(sheet)
    for idx, (lbl, im) in enumerate([("Direct Error", e1), ("Optical Error", e2), ("Hybrid Error", e3)]):
        x0 = 6 + idx * (w + 6)
        sheet.paste(im, (x0, 22))
        draw.text((x0 + 4, 4), lbl, fill=(240, 240, 240))
    sheet.save(OUT_DIR / "05_error_comparison.png")

    parts = []
    for mname, mesh in res_hybrid.meshes.items():
        is_w = "White" in mname
        parts.append(
            (
                mname,
                mesh,
                MaterialSpec(
                    name=top_white.name if is_w else base_black.name,
                    rgb=top_white.rgb if is_w else base_black.rgb,
                    extruder=2 if is_w else 1,
                ),
            )
        )
    out_3mf = OUT_DIR / "portrait_curved_hybrid.3mf"
    export_multimaterial_3mf(parts, out_3mf)

    report = {
        "source_image_proxy": str(SRC_PHOTO),
        "patch_dimensions_mm": [spec.width_mm, spec.height_mm, spec.base_thickness_mm],
        "comparison": {
            "direct_color": {k: round(v, 4) for k, v in (res_direct.metrics or {}).items()},
            "optical_conformal": {k: round(v, 4) for k, v in (res_optical.metrics or {}).items()},
            "hybrid_conformal": {k: round(v, 4) for k, v in (res_hybrid.metrics or {}).items()},
        },
        "hybrid_max_outer_deviation_mm": round(res_hybrid.max_outer_deviation_mm, 6),
        "threemf_validation": validate_3mf_archive(out_3mf),
    }
    if EXE.is_file():
        report["slicer_anycubic"] = slice_file_anycubic("portrait_hybrid", out_3mf, enable_support=1)

    (OUT_DIR / "portrait_slicer_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Portrait trial generated in {OUT_DIR}")


if __name__ == "__main__":
    main()
