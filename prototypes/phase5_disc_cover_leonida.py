"""Phase 5 Priority 4: Second PS5 Cover (Cover_Disc) + Provisional Stylized Leonida Map.

Explicitly marks the provisional stylized Leonida Map as spoiler-free non-official placeholder
artwork (overridable with --image <path>), preserves the disc drive slot lip and rear hooks,
exports all 4 Kobra 3 modules (.3mf), generates 6 previews + 3D render, and verifies
real 8-color AnycubicSlicerNext slicing using the isolated v1 Dual-ACE profiles.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
import tempfile
import time
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine.geometry.disc_cover_engine import run_disc_cover_pipeline
from engine.optics.multifilament import default_vice_city_8_palette
from engine.slicer.anycubic_profiles import slice_with_versioned_profile
from prototypes.phase2_color_benchmark import verify_gcode_spatial
from prototypes.phase4_full_cover_gtavi import _draw_palm_silhouette

OUT_DIR = ROOT / "evidence" / "phase5_disc_cover"


def build_provisional_leonida_map(
    width_px: int = 840,
    height_px: int = 1248,
    roi_grid_shape: tuple[int, int] = (270, 180),
) -> tuple[Image.Image, np.ndarray]:
    """Generate a spoiler-free provisional stylized Leonida Map + Vice City sunset/skyline/palms."""
    yy, xx = np.mgrid[0:height_px, 0:width_px].astype(np.float64)
    u = xx / (width_px - 1)
    v = yy / (height_px - 1)  # 0 top (+Z), 1 bottom (Z=0)

    c_turq = np.array([0, 172, 193], dtype=np.float64) / 255.0
    c_deep_sea = np.array([15, 78, 125], dtype=np.float64) / 255.0
    c_purp = np.array([91, 44, 142], dtype=np.float64) / 255.0
    c_fuch = np.array([216, 27, 122], dtype=np.float64) / 255.0
    c_pink = np.array([244, 143, 177], dtype=np.float64) / 255.0
    c_oran = np.array([245, 124, 0], dtype=np.float64) / 255.0
    c_yell = np.array([253, 216, 53], dtype=np.float64) / 255.0
    c_sand = np.array([242, 232, 206], dtype=np.float64) / 255.0

    # Top 32%: Vice City tropical sunset sky over Vice skyline
    sky = np.zeros((height_px, width_px, 3), dtype=np.float64)
    sky_stops = [(0.0, c_purp), (0.12, c_fuch), (0.22, c_pink), (0.29, c_oran), (0.34, c_yell)]
    for k in range(len(sky_stops) - 1):
        t0, col0 = sky_stops[k]
        t1, col1 = sky_stops[k + 1]
        sel = (v >= t0) & (v <= t1)
        a = np.clip((v - t0) / max(t1 - t0, 1e-6), 0.0, 1.0)
        sky = np.where(sel[..., None], (1.0 - a[..., None]) * col0 + a[..., None] * col1, sky)

    sun_d = np.sqrt((u - 0.50) ** 2 + ((v - 0.19) * (height_px / width_px)) ** 2)
    sky = np.where((sun_d < 0.16)[..., None], c_yell, sky)

    # Bottom 68%: Stylized Leonida peninsula & Keys archipelago surrounded by Atlantic/Gulf waters
    coast_u = 0.28 + 0.11 * np.sin(v * 9.5) + 0.06 * np.cos(v * 18.0) - 0.10 * np.exp(-((v - 0.58) ** 2) / 0.025)
    land = (v >= 0.34) & (u >= coast_u) & (v <= 0.87)
    # Stylized southern Keys island arc (spoiler-free generic coastal islets)
    keys = np.zeros_like(land)
    for k_i in range(6):
        ku = 0.42 + k_i * 0.075
        kv = 0.89 + 0.015 * np.sin(k_i * 0.9)
        keys |= ((u - ku) ** 2 + ((v - kv) * 1.6) ** 2) < 0.0012
    land_all = land | keys
    shallow = (~land_all) & (v >= 0.34) & (np.abs(u - coast_u) < 0.045)

    map_layer = np.where(land_all[..., None], c_sand, np.where(shallow[..., None], c_turq, c_deep_sea))
    # Subtle urban zone tint around mid-east bay (no spoilers)
    metro = land & (((u - 0.72) ** 2 + ((v - 0.56) * 1.4) ** 2) < 0.014)
    map_layer = np.where(metro[..., None], c_pink, map_layer)

    canvas = np.where((v < 0.34)[..., None], sky, map_layer)
    img = Image.fromarray(np.round(np.clip(canvas, 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(img)

    # Skyline + palms along horizon v = 0.34
    hor_y = int(0.34 * height_px)
    rng = np.random.default_rng(108)
    bx = 35
    while bx < width_px - 35:
        bw = int(rng.integers(20, 48))
        bh = int(rng.integers(32, 125))
        if abs((bx + bw * 0.5) - width_px * 0.5) > 70:
            draw.rectangle([bx, hor_y - bh, bx + bw, hor_y], fill=(24, 24, 28))
        bx += bw + int(rng.integers(5, 14))
    _draw_palm_silhouette(draw, (int(0.11 * width_px), hor_y), height=height_px * 0.24, bend=55.0, flip=1.0)
    _draw_palm_silhouette(draw, (int(0.89 * width_px), hor_y), height=height_px * 0.25, bend=60.0, flip=-1.0)
    draw.rectangle([0, hor_y - 3, width_px, hor_y + 3], fill=(245, 124, 0))
    draw.rectangle([0, hor_y + 3, width_px, hor_y + 8], fill=(0, 172, 193))

    # Draw crisp stylized road network & coastal highway on land (tracked in ROI for sharp lines)
    roi_canvas = np.zeros((height_px, width_px), dtype=bool)
    road_pts_ns = [(int((0.60 + 0.06 * np.sin(t * 7.0)) * width_px), int((0.36 + 0.50 * t) * height_px)) for t in np.linspace(0, 1, 50)]
    road_pts_ew = [(int((0.30 + 0.65 * t) * width_px), int((0.56 + 0.04 * np.cos(t * 6.0)) * height_px)) for t in np.linspace(0, 1, 50)]
    road_pts_loop = [(int((0.72 + 0.11 * np.cos(t)) * width_px), int((0.56 + 0.075 * np.sin(t)) * height_px)) for t in np.linspace(0, 2 * np.pi, 40)]
    for pts, width_r in [(road_pts_ns, 6), (road_pts_ew, 5), (road_pts_loop, 5)]:
        draw.line(pts, fill=(24, 24, 28), width=width_r)
    draw.line(road_pts_ns, fill=(245, 124, 0), width=2)

    # Mark skyline + highway interchange + label as high-detail ROI
    try:
        font_title = ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", 44)
        font_sub = ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", 22)
    except OSError:
        font_title = ImageFont.load_default()
        font_sub = ImageFont.load_default()
    draw.text((int(0.55 * width_px), int(0.42 * height_px)), "LEONIDA", font=font_title, fill=(24, 24, 28), stroke_width=2, stroke_fill=(242, 240, 234))
    draw.text((40, int(0.93 * height_px)), "CONCEPT PROVVISORIO SENZA SPOILER", font=font_sub, fill=(242, 240, 234), stroke_width=2, stroke_fill=(24, 24, 28))

    # Protect sky horizon + urban/road zone in ROI
    roi_canvas[int(0.05 * height_px) : int(0.72 * height_px), :] = True
    roi_pil = Image.fromarray((roi_canvas.astype(np.uint8) * 255), mode="L").resize((roi_grid_shape[1], roi_grid_shape[0]), Image.Resampling.NEAREST)
    roi_nodes = np.flipud(np.asarray(roi_pil) > 127)
    return img, roi_nodes


def main() -> None:
    ap = argparse.ArgumentParser(description="SurfaceForge Phase 5 Cover_Disc + Leonida Map Pipeline")
    ap.add_argument("--image", type=Path, default=None, help="Optional user artwork overriding provisional Leonida map")
    ap.add_argument("--nx", type=int, default=180)
    ap.add_argument("--ny", type=int, default=270)
    ap.add_argument("--slice-modules", action="store_true", help="Slice all 4 Cover_Disc modules via Anycubic dual-ACE v1 profile")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    palette = default_vice_city_8_palette()
    if args.image is not None:
        artwork = Image.open(args.image).convert("RGB")
        roi_nodes = None
        art_label = f"User custom artwork: {args.image}"
    else:
        artwork, roi_nodes = build_provisional_leonida_map(roi_grid_shape=(args.ny, args.nx))
        art_label = "Grafica provvisoria stilizzata Leonida (senza spoiler; distinta da mappe ufficiali o ricostruzioni community)"

    report = run_disc_cover_pipeline(
        artwork,
        palette,
        OUT_DIR,
        nx=args.nx,
        ny=args.ny,
        layer_height_mm=0.12,
        max_top_layers=6,
        roi_protect_mask=roi_nodes,
        export_modules=True,
    )
    report["artwork_classification"] = art_label

    if args.slice_modules and report["modules"]:
        slicing_res = []
        for m in report["modules"]:
            work = Path(tempfile.mkdtemp(prefix=f"sf5_disc_m{m['module_id']}_"))
            try:
                t0 = time.perf_counter()
                ok, gcode, err = slice_with_versioned_profile(
                    Path(m["threemf_path"]),
                    nozzle_mm=0.4,
                    layer_height_mm=0.12,
                    n_active_colors=8,
                    sparse_infill_density="25%",
                    enable_support=1,
                    wipe_tower_xy=(185.0, 115.0),
                    arrange=0,
                    work_dir=work,
                )
                dt = round(time.perf_counter() - t0, 2)
                if ok and gcode is not None:
                    s_info = verify_gcode_spatial(gcode)
                    s_info["ok"] = True
                    s_info["slice_time_s"] = dt
                else:
                    s_info = {"ok": False, "slice_time_s": dt, **err}
                slicing_res.append({"module_id": m["module_id"], "slicing": s_info})
            finally:
                shutil.rmtree(work, ignore_errors=True)
        report["module_slicing_anycubic"] = slicing_res

    (OUT_DIR / "disc_cover_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "cover_extents_mm": report["cover_extents_mm"],
        "multi_hit_pct": report["multi_hit_pct"],
        "protected_slot_lip_cells": report["protected_slot_lip_cells"],
        "split_summary": report["split_summary"],
        "metrics_direct": report["metrics_direct_8color"]["mean_delta_e_2000"],
        "metrics_hybrid": report["metrics_surfaceforge_hybrid"]["mean_delta_e_2000"],
        "modules_exported": len(report["modules"]),
    }, indent=2))


if __name__ == "__main__":
    main()
