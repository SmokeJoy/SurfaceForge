"""Generate SurfaceForge Calibration Coupon V1 (80 x 50 x 2.4 mm) & test 0.08/0.12/0.16 mm slicing.

Includes on a single compact print:
- Pure black exposed patch (t = 0.0 mm)
- Discrete white optical thickness steps: 0.08, 0.16, 0.24, 0.32, 0.48, 0.64, 0.96, 1.28 mm
- Pure white maximum thickness patch
- Continuous discretized gradient strip
- Flat region, curved sinusoidal region, and tilted ramp zones (0..40 deg)
- Fine resolution bars (0.4, 0.8, 1.2 mm) and a mini monochrome portrait patch
"""

from __future__ import annotations

import csv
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
from engine.geometry.conformal_layers import run_hybrid_conformal
from engine.geometry.wavy_fixture import WavySurfaceSpec
from engine.optics.beer_lambert import Filament
from engine.printability.checks import PrinterProfile, check_meshes_printability
from prototypes.phase2_color_benchmark import verify_gcode_spatial


OUT_DIR = ROOT / "calibration" / "coupon_v1"
PRINTER = "Anycubic Kobra 3 0.4 nozzle"
PROCESS_BY_LH = {
    0.08: "0.08mm Standard @Anycubic Kobra 3 0.4 nozzle",
    0.12: "0.12mm Standard @Anycubic Kobra 3 0.4 nozzle",
    0.16: "0.16mm Standard @Anycubic Kobra 3 0.4 nozzle",
}
FILAMENT = "Anycubic PLA @Anycubic Kobra 3 0.4 nozzle"


class CouponV1Spec(WavySurfaceSpec):
    """80 x 50 mm coupon combining flat, curved wave, and tilted ramp zones."""

    def eval_z_top(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        # Left half (x < 40): flat plateau at z = 3.0 mm
        # Right half (x >= 40): smooth sinusoidal wave + ramp up to ~6.0 mm
        u = np.clip((x - 40.0) / 40.0, 0.0, 1.0)
        wave = 1.6 * np.sin(np.pi * u) + 0.6 * np.sin(2.0 * np.pi * y / self.height_mm) * u
        return self.base_thickness_mm + wave + 1.0

    def eval_z_bottom(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        # Flat bed contact bottom at Z = 0.0 for fast, support-free physical printing!
        return np.zeros_like(x)


def build_coupon_v1_image(nx: int = 200, ny: int = 125) -> Image.Image:
    """Create 200x125 (0.4 mm/px on 80x50 mm) calibration chart with steps, gradient, fine lines & portrait."""
    yy, xx = np.mgrid[0:ny, 0:nx].astype(np.float64)
    u = xx / (nx - 1)
    v = yy / (ny - 1)

    # Default neutral mid-dark background
    img = np.full((ny, nx), 0.15, dtype=np.float64)

    # Zone 1 (top 28%, v < 0.28): 10 discrete reflectance calibration patches (from pure black to pure white)
    top_zone = v < 0.28
    patch_idx = np.clip(np.floor(u * 10.0), 0, 9)
    # 0 -> 0.0 (pure black), 1..8 -> progressive luminance, 9 -> 1.0 (pure white)
    patch_vals = patch_idx / 9.0
    img = np.where(top_zone, patch_vals, img)

    # Zone 2 (v in [0.30, 0.50]): continuous horizontal gradient across both flat and curved half
    grad_zone = (v >= 0.30) & (v < 0.50)
    img = np.where(grad_zone, u, img)

    # Zone 3 (bottom-left, v >= 0.54, u < 0.48): fine line pairs (resolution test)
    fine_zone = (v >= 0.54) & (u < 0.48)
    # Alternating stripes of decreasing period along X
    freq = 6.0 + 18.0 * (u / 0.48)
    stripes = 0.5 + 0.5 * np.sign(np.sin(2.0 * np.pi * u * freq))
    img = np.where(fine_zone, stripes, img)

    # Zone 4 (bottom-right, v >= 0.54, u >= 0.52): mini shaded portrait/sphere + facial contrast features
    port_zone = (v >= 0.54) & (u >= 0.52)
    pu = (u - 0.76) / 0.22
    pv = (v - 0.77) / 0.21
    pr = np.hypot(pu, pv)
    pz = np.sqrt(np.clip(1.0 - pr * pr, 0.0, 1.0))
    face_shade = np.clip(0.18 + 0.80 * (-0.35 * pu - 0.40 * pv + 0.85 * pz), 0.0, 1.0)
    # Eye/brow high-contrast features
    left_eye = ((pu + 0.32) ** 2 + (pv + 0.15) ** 2) < 0.012
    right_eye = ((pu - 0.32) ** 2 + (pv + 0.15) ** 2) < 0.012
    mouth = (np.abs(pv - 0.30) < 0.04) & (np.abs(pu) < 0.28)
    face_shade = np.where(left_eye | right_eye | mouth, 0.04, face_shade)
    img = np.where(port_zone & (pr < 0.92), face_shade, img)

    u8 = np.round(np.clip(img, 0.0, 1.0) * 255.0).astype(np.uint8)
    return Image.fromarray(u8, mode="L")


def slice_at_layer_height(threemf_path: Path, lh: float) -> dict[str, object]:
    """Slice Coupon V1 at a specific layer height (0.08, 0.12, 0.16 mm) in AnycubicSlicerNext."""
    store = PresetStore()
    proc = PROCESS_BY_LH[lh]
    work = Path(tempfile.mkdtemp(prefix=f"sf_cv1_{lh}_"))
    try:
        configs, fil_cfgs = ac_slicer.preset_configs(store, PRINTER, proc, [FILAMENT, FILAMENT])
        ac_slicer.set_colours(fil_cfgs, ["#18181A", "#F2F0EA"])
        ac_slicer.apply_overrides(
            configs,
            {
                "enable_support": 0,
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
                "--export-3mf", f"coupon_v1_{lh}.gcode.3mf",
                threemf_path.name,
            ],
            cwd=work,
            timeout=240,
        )
        slice_s = round(time.perf_counter() - t0, 2)
        gcodes = sorted((work / "out").glob("plate_*.gcode"))
        if code != 0 or not gcodes:
            return {"ok": False, "layer_height_mm": lh, "exit_code": code, "log": log[-1000:]}
        return {"ok": True, "layer_height_mm": lh, "slice_time_s": slice_s, **verify_gcode_spatial(gcodes[0])}
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    spec = CouponV1Spec(
        width_mm=80.0,
        height_mm=50.0,
        base_thickness_mm=2.4,
        nx=160,  # 0.5 mm/cell (printable with 0.4 mm nozzle)
        ny=100,
    )
    img = build_coupon_v1_image(nx=160, ny=100)
    img.save(OUT_DIR / "coupon_v1_target.png")

    base_black = Filament(name="PLA Matte Black", rgb=(24, 24, 26), td_mm=0.35)
    top_white = Filament(name="PLA Ivory White", rgb=(242, 240, 234), td_mm=2.20)

    res = run_hybrid_conformal(
        spec=spec,
        image=img,
        base_black=base_black,
        top_white=top_white,
        layer_height_mm=0.08,
        min_top_mm=0.08,
        max_top_mm=1.28,
        min_base_mm=0.80,
        slope_compensate=True,
        optical_model="beer_lambert",
    )

    u8 = np.round(np.flipud(np.clip(res.simulated_srgb, 0.0, 1.0)) * 255.0).astype(np.uint8)
    Image.fromarray(u8, mode="RGB").save(OUT_DIR / "coupon_v1_preview.png")

    # Export separate Black combined STL and White STL for manual/fallback import
    import trimesh

    black_parts = [m for k, m in res.meshes.items() if "White" not in k]
    trimesh.util.concatenate(black_parts).export(OUT_DIR / "coupon_v1_black.stl")
    res.meshes["White_Translucent"].export(OUT_DIR / "coupon_v1_white.stl")

    parts = []
    for mname, mesh in res.meshes.items():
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
    out_3mf = OUT_DIR / "coupon_v1.3mf"
    export_multimaterial_3mf(parts, out_3mf)

    val = validate_3mf_archive(out_3mf)
    pchk = check_meshes_printability(res.meshes, PrinterProfile(), res.thickness_map_mm)

    slicer_comp = {}
    if EXE.is_file():
        for lh in (0.08, 0.12, 0.16):
            slicer_comp[f"lh_{lh}"] = slice_at_layer_height(out_3mf, lh)

    # Write calibration measurement CSV template (10 step patches)
    with (OUT_DIR / "measurement_template.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["patch_id", "x_range_mm", "target_srgb_gray", "modeled_white_mm", "measured_L_star", "measured_a_star", "measured_b_star", "measured_hex", "notes"])
        for idx in range(10):
            x0, x1 = idx * 8.0, (idx + 1) * 8.0
            t_gray = round(idx / 9.0, 3)
            # Sample center of top zone row in thickness_map_mm (flipped vertically in grid)
            col_c = min(res.thickness_map_mm.shape[1] - 1, int((idx + 0.5) / 10.0 * res.thickness_map_mm.shape[1]))
            row_c = int(0.86 * res.thickness_map_mm.shape[0])  # top band in flipped Y
            t_val = round(float(res.thickness_map_mm[row_c, col_c]), 3)
            w.writerow([f"P{idx}", f"{x0:.1f}-{x1:.1f}", t_gray, t_val, "", "", "", "", ""])

    (OUT_DIR / "CALIBRATION_PROCEDURE.md").write_text(
        """# Procedura di Calibrazione Fisica — Coupon V1 (`80 × 50 mm`)

1. **Caricamento in Anycubic Slicer Next**:
   - Aprire `coupon_v1.3mf` (oppure importare insieme `coupon_v1_black.stl` + `coupon_v1_white.stl` come parti dello stesso oggetto).
   - Assegnare Slot 1 = **PLA Nero opaco** (`#18181A`), Slot 2 = **PLA Bianco traslucido** (`#F2F0EA`).
2. **Parametri di stampa consigliati**:
   - Nozzle: `0.4 mm`, Infill: `100%` (solido, per evitare pattern di riempimento visibili attraverso la pelle bianca).
   - Layer height consigliato: `0.08 mm` (confrontare con `0.12 mm` in `slicer_comparison.json`). Supporti: **OFF** (fondo piatto `Z=0`).
3. **Stampa (solo previa approvazione utente)**.
4. **Misurazione ottica**:
   - Fotografare il coupon in luce diffusa frontale a 45° insieme a un cartoncino neutro (o misurare le 10 patch `P0..P9` nella fascia superiore con colorimetro/spettrofotometro).
   - Compilare `measurement_template.csv` con i valori `L*, a*, b*` o `measured_hex` per ciascuna patch `P0..P9`.
5. **Fitting Kubelka-Munk / Beer-Lambert**:
   - I valori registrati verranno usati nella Fase 2b per calibrare `(K, S)` e `TD` reali dei filamenti usati sulla Kobra 3.
""",
        encoding="utf-8",
    )

    summary = {
        "metrics": {k: round(v, 4) for k, v in (res.metrics or {}).items()},
        "max_outer_deviation_mm": round(res.max_outer_deviation_mm, 6),
        "threemf_validation": val,
        "printability": pchk,
        "slicer_comparison": slicer_comp,
    }
    (OUT_DIR / "slicer_comparison.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Generated Coupon V1 in {OUT_DIR}")


if __name__ == "__main__":
    main()
