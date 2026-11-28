"""Phase 4 Priority 1 & 2: Full PS5 Cover_Opposta (Inferiore + Superiore) GTA VI Generator.

Composes a clean, aspect-ratio-preserved GTA VI / Vice City 8-filament provisional artwork
(with optional --image override for user-supplied artwork), runs the full PS5 contoured
conformal optical/geometry engine, splits into Kobra 3 modules, saves the 6 requested previews,
exports module .3mf files, and verifies slicing via AnycubicSlicerNext / OrcaSlicer.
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
_MCP_DIR = ROOT / "research" / "repositories" / "anycubic-slicer-mcp"
if _MCP_DIR.is_dir() and str(_MCP_DIR) not in sys.path:
    sys.path.insert(0, str(_MCP_DIR))

from engine.geometry.full_cover_engine import run_full_cover_pipeline
from engine.optics.multifilament import default_vice_city_8_palette
from prototypes.phase2_color_benchmark import verify_gcode_spatial
try:
    from anycubic_mcp.presets import EXE as ANYCUBIC_EXE, PresetStore
    from anycubic_mcp import slicer as ac_slicer
except ImportError:
    ANYCUBIC_EXE = None
    PresetStore = None
    ac_slicer = None

OUT_DIR = ROOT / "evidence" / "phase4_full_cover"
JL_IMG = ROOT / "fixtures" / "SurfaceForge_Jason_Lucia_test.png"


def _draw_palm_silhouette(draw: ImageDraw.ImageDraw, base_xy: tuple[float, float], height: float, bend: float, flip: float = 1.0) -> None:
    """Draw clean tropical palm tree silhouette."""
    bx, by = base_xy
    pts = []
    for t in np.linspace(0.0, 1.0, 16):
        px = bx + flip * bend * (t ** 1.7)
        py = by - height * t
        pts.append((px, py))
    # Trunk tapered polygon
    left_pts = [(px - max(3.0, 11.0 * (1 - 0.7 * i / 15)), py) for i, (px, py) in enumerate(pts)]
    right_pts = [(px + max(3.0, 11.0 * (1 - 0.7 * i / 15)), py) for i, (px, py) in enumerate(pts)]
    draw.polygon(left_pts + right_pts[::-1], fill=(20, 20, 24))

    tx, ty = pts[-1]
    angles = [-155, -125, -80, -35, 10, 45, 145]
    for ang in angles:
        rad = np.radians(ang if flip > 0 else 180 - ang)
        frond_len = height * 0.44
        steps = 12
        spine = []
        for k in range(steps):
            s = k / (steps - 1)
            fx = tx + np.cos(rad) * frond_len * s
            fy = ty + np.sin(rad) * frond_len * s + (s ** 2) * height * 0.14
            spine.append((fx, fy))
        draw.line(spine, fill=(20, 20, 24), width=5)
        for k in range(2, steps - 1):
            fx, fy = spine[k]
            leaf_dx = np.cos(rad + 1.25) * (height * 0.08 * (1 - 0.4 * k / steps))
            leaf_dy = np.sin(rad + 1.25) * (height * 0.08) + 10.0
            draw.polygon([(fx - 3, fy), (fx + 3, fy), (fx + leaf_dx, fy + leaf_dy)], fill=(20, 20, 24))


def _draw_monochrome_car(draw: ImageDraw.ImageDraw, cx: int, cy: int, w: int, h: int) -> None:
    """Draw stylized monochrome 80s Vice City coupe silhouette with crisp B/W highlights."""
    x0, y0 = cx - w // 2, cy - h // 2
    # Main body dark shell
    body = [
        (x0 + 0.05 * w, y0 + 0.68 * h),
        (x0 + 0.10 * w, y0 + 0.42 * h),
        (x0 + 0.28 * w, y0 + 0.34 * h),
        (x0 + 0.42 * w, y0 + 0.12 * h),
        (x0 + 0.70 * w, y0 + 0.12 * h),
        (x0 + 0.84 * w, y0 + 0.36 * h),
        (x0 + 0.96 * w, y0 + 0.46 * h),
        (x0 + 0.95 * w, y0 + 0.72 * h),
        (x0 + 0.04 * w, y0 + 0.72 * h),
    ]
    draw.polygon(body, fill=(26, 26, 30), outline=(230, 230, 235))
    # Windshield & side glass (bright grayscale specular)
    glass = [
        (x0 + 0.32 * w, y0 + 0.33 * h),
        (x0 + 0.44 * w, y0 + 0.16 * h),
        (x0 + 0.68 * w, y0 + 0.16 * h),
        (x0 + 0.78 * w, y0 + 0.35 * h),
    ]
    draw.polygon(glass, fill=(195, 195, 205), outline=(30, 30, 35))
    # Hood reflection strip
    draw.polygon([
        (x0 + 0.16 * w, y0 + 0.44 * h),
        (x0 + 0.80 * w, y0 + 0.44 * h),
        (x0 + 0.76 * w, y0 + 0.50 * h),
        (x0 + 0.12 * w, y0 + 0.50 * h),
    ], fill=(150, 150, 158))
    # Side crease highlight
    draw.line([(x0 + 0.09 * w, y0 + 0.57 * h), (x0 + 0.93 * w, y0 + 0.57 * h)], fill=(235, 235, 240), width=4)
    # Headlights
    draw.rectangle([x0 + 0.07 * w, y0 + 0.48 * h, x0 + 0.16 * w, y0 + 0.56 * h], fill=(242, 240, 234))
    draw.rectangle([x0 + 0.83 * w, y0 + 0.49 * h, x0 + 0.92 * w, y0 + 0.57 * h], fill=(242, 240, 234))
    # Wheels
    for wx in (x0 + 0.24 * w, x0 + 0.74 * w):
        wy = y0 + 0.72 * h
        r = 0.13 * w * 0.52
        draw.ellipse([wx - r, wy - r, wx + r, wy + r], fill=(18, 18, 22), outline=(220, 220, 225), width=4)
        r_in = r * 0.52
        draw.ellipse([wx - r_in, wy - r_in, wx + r_in, wy + r_in], fill=(175, 175, 182))


def build_gtavi_full_cover_composition(
    width_px: int = 840,
    height_px: int = 1248,
    roi_grid_shape: tuple[int, int] = (300, 200),
) -> tuple[Image.Image, np.ndarray]:
    """Generate provisional modular 8-color GTA VI composition with undeformed Jason & Lucia cutout.

    Returns ``(artwork_rgb_pil, roi_mask_nodes (ny, nx) bool)`` where True marks the
    Jason & Lucia subject region to protect at maximum optical fidelity.
    """
    yy, xx = np.mgrid[0:height_px, 0:width_px].astype(np.float64)
    u = xx / (width_px - 1)
    v = yy / (height_px - 1)  # 0 at top (+Z cover), 1 at bottom (Z=0 cover)

    c_turq = np.array([0, 172, 193], dtype=np.float64) / 255.0
    c_purp = np.array([91, 44, 142], dtype=np.float64) / 255.0
    c_fuch = np.array([216, 27, 122], dtype=np.float64) / 255.0
    c_pink = np.array([244, 143, 177], dtype=np.float64) / 255.0
    c_oran = np.array([245, 124, 0], dtype=np.float64) / 255.0
    c_yell = np.array([253, 216, 53], dtype=np.float64) / 255.0
    c_dark = np.array([24, 24, 28], dtype=np.float64) / 255.0

    # Vice City sky (top 65%) + Ocean/Boulevard reflection (bottom 35%)
    bg = np.zeros((height_px, width_px, 3), dtype=np.float64)
    stops = [
        (0.00, c_turq),
        (0.18, c_purp),
        (0.36, c_fuch),
        (0.50, c_pink),
        (0.62, c_oran),
        (0.68, c_yell),
        (0.70, c_purp),
        (0.84, c_fuch),
        (1.00, c_dark),
    ]
    for k in range(len(stops) - 1):
        t0, col0 = stops[k]
        t1, col1 = stops[k + 1]
        sel = (v >= t0) & (v <= t1)
        alpha = np.clip((v - t0) / max(t1 - t0, 1e-6), 0.0, 1.0)
        bg = np.where(sel[..., None], (1.0 - alpha[..., None]) * col0 + alpha[..., None] * col1, bg)

    # Large striped Vice City Sunset disc behind Jason & Lucia
    sun_cx, sun_cy, sun_r = 0.50, 0.39, 0.25
    aspect = height_px / width_px
    dist_sun = np.sqrt((u - sun_cx) ** 2 + ((v - sun_cy) * aspect) ** 2)
    in_sun = (dist_sun < sun_r) & (v < 0.67)
    sun_t = np.clip((v - 0.20) / 0.45, 0.0, 1.0)
    sun_col = (1.0 - sun_t[..., None]) * c_yell + sun_t[..., None] * c_oran
    stripe = ((v * 52.0) % 1.0) > 0.22
    bg = np.where((in_sun & (stripe | (v < 0.42)))[..., None], sun_col, bg)

    # Draw skyline & palms with PIL
    img = Image.fromarray(np.round(np.clip(bg, 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(img)

    # Miami/Vice City skyline along horizon (v ~ 0.60..0.69)
    hor_y = int(0.68 * height_px)
    rng = np.random.default_rng(42)
    bx = 30
    while bx < width_px - 40:
        bw = int(rng.integers(24, 54))
        bh = int(rng.integers(45, 165))
        if abs((bx + bw * 0.5) - width_px * 0.5) > 95:  # leave center open for sunset glow
            draw.rectangle([bx, hor_y - bh, bx + bw, hor_y], fill=(24, 24, 30))
        bx += bw + int(rng.integers(4, 14))

    # Palms on left and right edges framing the composition
    _draw_palm_silhouette(draw, (int(0.11 * width_px), hor_y), height=height_px * 0.38, bend=75.0, flip=1.0)
    _draw_palm_silhouette(draw, (int(0.89 * width_px), hor_y), height=height_px * 0.40, bend=82.0, flip=-1.0)

    # Neon water reflection horizon line
    draw.rectangle([0, hor_y - 4, width_px, hor_y + 4], fill=(253, 216, 53))
    draw.rectangle([0, hor_y + 4, width_px, hor_y + 9], fill=(0, 172, 193))

    # Composite Jason & Lucia cutout preserving EXACT original aspect ratio (no stretching!)
    roi_mask_canvas = np.zeros((height_px, width_px), dtype=bool)
    if JL_IMG.is_file():
        jl = Image.open(JL_IMG).convert("RGBA")
        orig_w, orig_h = jl.size
        target_w = int(0.66 * width_px)
        target_h = int(round(target_w * (orig_h / orig_w)))  # strict aspect ratio lock!
        jl_scaled = jl.resize((target_w, target_h), Image.Resampling.LANCZOS)
        jl_arr = np.asarray(jl_scaled, dtype=np.float64) / 255.0

        # Clean exterior white background removal via flood-fill from image border (preserves Jason's white tank top!)
        gray = 0.299 * jl_arr[..., 0] + 0.587 * jl_arr[..., 1] + 0.114 * jl_arr[..., 2]
        from scipy.ndimage import label, binary_fill_holes
        bright = (gray >= 0.90) | (jl_arr[..., 3] < 0.5)
        lbl, _ = label(bright)
        # Floodfill exterior white background ONLY from top/left/right borders (Jason's white tank top touches bottom edge)
        border_labels = set(np.unique(lbl[0, :]).tolist() + np.unique(lbl[:-30, 0]).tolist() + np.unique(lbl[:-30, -1]).tolist()) - {0}
        ext_bg = np.isin(lbl, list(border_labels))
        # Also remove bottom corner dark palm silhouette fragments outside characters if disconnected, keep enclosed white
        fg_mask = binary_fill_holes((~ext_bg) & (jl_arr[..., 3] > 0.5))

        px0 = (width_px - target_w) // 2
        py0 = int(0.20 * height_px)
        py1 = min(height_px, py0 + target_h)
        px1 = min(width_px, px0 + target_w)
        sh = py1 - py0
        sw = px1 - px0

        base_arr = np.asarray(img, dtype=np.float64) / 255.0
        patch = base_arr[py0:py1, px0:px1]
        jl_crop = jl_arr[:sh, :sw, :3]
        # Monochrome neutral grayscale mapping for optical Black->White fidelity
        jl_gray = np.repeat((0.299 * jl_crop[..., 0] + 0.587 * jl_crop[..., 1] + 0.114 * jl_crop[..., 2])[..., None], 3, axis=-1)
        m = fg_mask[:sh, :sw][..., None]
        base_arr[py0:py1, px0:px1] = np.where(m, jl_gray, patch)
        roi_mask_canvas[py0:py1, px0:px1] = fg_mask[:sh, :sw]
        img = Image.fromarray(np.round(np.clip(base_arr, 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGB")
        draw = ImageDraw.Draw(img)

    # Monochrome 80s Coupe Car in lower-middle boulevard
    _draw_monochrome_car(draw, int(0.50 * width_px), int(0.76 * height_px), int(0.56 * width_px), int(0.15 * height_px))

    # Stylized "GTA VI" Vice City badge near bottom center (clear of corners/taper)
    badge_cx, badge_cy = width_px // 2, int(0.90 * height_px)
    try:
        font_big = ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", 78)
        font_sm = ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", 28)
    except OSError:
        font_big = ImageFont.load_default()
        font_sm = ImageFont.load_default()
    draw.text((badge_cx - 62, badge_cy - 52), "VI", font=font_big, fill=(244, 143, 177), stroke_width=4, stroke_fill=(24, 24, 26))
    draw.text((badge_cx - 108, badge_cy + 34), "VICE CITY", font=font_sm, fill=(0, 172, 193), stroke_width=2, stroke_fill=(24, 24, 26))

    # Downsample ROI mask onto cover nodal grid (flipud so top is +Z)
    roi_pil = Image.fromarray((roi_mask_canvas.astype(np.uint8) * 255), mode="L").resize(
        (roi_grid_shape[1], roi_grid_shape[0]), Image.Resampling.NEAREST
    )
    roi_nodes = np.flipud(np.asarray(roi_pil) > 127)
    return img, roi_nodes


def slice_module_anycubic(
    threemf_path: Path,
    palette,
    wipe_tower_xy: tuple[float, float] = (185.0, 115.0),
    arrange: int = 0,
) -> dict[str, object]:
    """Slice an 8-color PS5 cover module using the fixed AnycubicSlicerNext 2.0.0.3 array config."""
    if not ANYCUBIC_EXE.is_file():
        return {"ok": False, "error": "AnycubicSlicerNext.exe missing"}
    store = PresetStore()
    work = Path(tempfile.mkdtemp(prefix="sf4_mod_slice_"))
    try:
        n_fil = len(palette)
        configs, fil_cfgs = ac_slicer.preset_configs(
            store,
            "Anycubic Kobra 3 0.4 nozzle",
            "0.12mm Standard @Anycubic Kobra 3 0.4 nozzle",
            ["Anycubic PLA @Anycubic Kobra 3 0.4 nozzle"] * n_fil,
        )
        hex_cols = [f"#{f.rgb[0]:02X}{f.rgb[1]:02X}{f.rgb[2]:02X}" for f in palette]
        ac_slicer.set_colours(fil_cfgs, hex_cols)

        # Phase 4 root-cause fix: resize machine & process extruder arrays to N=8 slots
        configs["machine"]["extruder_colour"] = hex_cols
        configs["machine"]["extruder_offset"] = ["0x0"] * n_fil
        configs["machine"]["nozzle_diameter"] = ["0.4"] * n_fil
        configs["machine"]["retract_length"] = ["1"] * n_fil
        configs["machine"]["retraction_distances_when_cut"] = ["0"] * n_fil
        configs["process"]["flush_volumes_matrix"] = ["280"] * (n_fil * n_fil)
        configs["process"]["flush_volumes_vector"] = ["140"] * (2 * n_fil)

        ac_slicer.apply_overrides(
            configs,
            {
                "enable_support": 1,
                "enable_prime_tower": 1,
                "sparse_infill_density": "100%",
                "layer_height": 0.12,
                "initial_layer_print_height": 0.12,
                "wall_loops": 2,
                "wipe_tower_x": float(wipe_tower_xy[0]),
                "wipe_tower_y": float(wipe_tower_xy[1]),
                "prime_tower_width": 25.0,
            },
            fil_cfgs[1:],
        )
        settings = ac_slicer.write_settings(work, configs, fil_cfgs)
        shutil.copy2(threemf_path, work / threemf_path.name)
        (work / "out").mkdir()

        t0 = time.perf_counter()
        code, log = ac_slicer.run_cli(
            ["--slice", "0", "--outputdir", "out", *settings, "--arrange", str(arrange), "--orient", "0", threemf_path.name],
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


def main() -> None:
    ap = argparse.ArgumentParser(description="SurfaceForge Phase 4 Full PS5 Cover_Opposta Pipeline")
    ap.add_argument("--image", type=Path, default=None, help="Optional custom artwork path overriding provisional GTA VI")
    ap.add_argument("--nx", type=int, default=180, help="Grid columns along Y cover")
    ap.add_argument("--ny", type=int, default=270, help="Grid rows along Z cover")
    ap.add_argument("--slice-modules", action="store_true", help="Run AnycubicSlicerNext 8-color verification on module 1")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    palette = default_vice_city_8_palette()

    if args.image is not None:
        artwork = Image.open(args.image).convert("RGB")
        roi_nodes = None
        artwork_source = str(args.image)
    else:
        artwork, roi_nodes = build_gtavi_full_cover_composition(roi_grid_shape=(args.ny, args.nx))
        artwork_source = "Provisional modular GTA VI Cover A (Jason & Lucia undeformed + Vice City + coupe + VI badge)"

    report = run_full_cover_pipeline(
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
    report["artwork_source"] = artwork_source

    if args.slice_modules and report["modules"]:
        rep_slicing = []
        for m in report["modules"]:
            m_3mf = Path(m["threemf_path"])
            sres = slice_module_anycubic(m_3mf, palette, wipe_tower_xy=(185.0, 115.0), arrange=0)
            rep_slicing.append({"module_id": m["module_id"], "slicing": sres})
        report["module_slicing_anycubic"] = rep_slicing

    (OUT_DIR / "full_cover_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "cover_extents_mm": report["cover_extents_mm"],
        "split_summary": report["split_summary"],
        "assembly_continuity": report["assembly_continuity"],
        "metrics_direct_8color": report["metrics_direct_8color"],
        "metrics_surfaceforge_hybrid": report["metrics_surfaceforge_hybrid"],
        "modules_exported": len(report["modules"]),
    }, indent=2))


if __name__ == "__main__":
    main()
