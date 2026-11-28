"""Priority 6: Print time, support, infill, and layer-height optimization study on real PS5 patch."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys
import tempfile
import time
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine.export.threemf import MaterialSpec, export_multimaterial_3mf
from engine.geometry.conformal_layers import run_hybrid_conformal
from engine.geometry.ps5_patch import extract_ps5_cover_patch
from engine.optics.beer_lambert import Filament
from prototypes.phase2_color_benchmark import EXE, verify_gcode_spatial

sys.path.insert(0, str(ROOT / "research" / "repositories" / "anycubic-slicer-mcp"))
from anycubic_mcp.presets import PresetStore
from anycubic_mcp import slicer as ac_slicer


OUT_DIR = ROOT / "evidence" / "phase3_print_time"
IMG_PATH = ROOT / "fixtures" / "SurfaceForge_Jason_Lucia_test.png"
PRINTER = "Anycubic Kobra 3 0.4 nozzle"
FILAMENT = "Anycubic PLA @Anycubic Kobra 3 0.4 nozzle"
PROCESS_BY_LH = {
    0.08: "0.08mm Standard @Anycubic Kobra 3 0.4 nozzle",
    0.12: "0.12mm Standard @Anycubic Kobra 3 0.4 nozzle",
    0.16: "0.16mm Standard @Anycubic Kobra 3 0.4 nozzle",
}


def _slice_cfg(name: str, threemf_path: Path, lh: float, infill: str, support: int) -> dict[str, object]:
    store = PresetStore()
    work = Path(tempfile.mkdtemp(prefix=f"sf3_pts_{name}_"))
    try:
        configs, fil_cfgs = ac_slicer.preset_configs(store, PRINTER, PROCESS_BY_LH[lh], [FILAMENT, FILAMENT])
        ac_slicer.set_colours(fil_cfgs, ["#18181A", "#F2F0EA"])
        ac_slicer.apply_overrides(
            configs,
            {
                "enable_support": support,
                "sparse_infill_density": infill,
                "layer_height": lh,
                "initial_layer_print_height": lh,
                "wall_loops": 2,
                "top_shell_layers": 6 if lh == 0.08 else 4,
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
                "--export-3mf", f"{name}.gcode.3mf",
                threemf_path.name,
            ],
            cwd=work,
            timeout=240,
        )
        slice_s = round(time.perf_counter() - t0, 2)
        gcodes = sorted((work / "out").glob("plate_*.gcode"))
        if code != 0 or not gcodes:
            return {"ok": False, "config": name, "exit_code": code, "log": log[-800:]}
        return {"ok": True, "config": name, "layer_height_mm": lh, "infill": infill, "support": support, "slice_time_s": slice_s, **verify_gcode_spatial(gcodes[0])}
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    img = Image.open(IMG_PATH).convert("L").resize((150, 150), Image.Resampling.LANCZOS)
    base_black = Filament(name="PLA Matte Black", rgb=(24, 24, 26), td_mm=0.35)
    top_white = Filament(name="PLA Ivory White", rgb=(242, 240, 234), td_mm=2.20)

    # 1. Curved shell PS5 patch (exact inner+outer curvature, needs support=1)
    spec_curved, _ = extract_ps5_cover_patch(nx=150, ny=150, flatten_bottom_for_support_free=False)
    # 2. Same outer PS5 curvature with temporary flat sacrificial bottom (support-free!)
    spec_flatbed, _ = extract_ps5_cover_patch(nx=150, ny=150, flatten_bottom_for_support_free=True)

    def build_3mf(spec, lh: float, fname: str) -> Path:
        res = run_hybrid_conformal(spec, img, base_black, top_white, layer_height_mm=lh)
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
        p = OUT_DIR / fname
        export_multimaterial_3mf(parts, p)
        return p

    p_c_008 = build_3mf(spec_curved, 0.08, "ps5_curved_008.3mf")
    p_c_012 = build_3mf(spec_curved, 0.12, "ps5_curved_012.3mf")
    p_c_016 = build_3mf(spec_curved, 0.16, "ps5_curved_016.3mf")
    p_f_012 = build_3mf(spec_flatbed, 0.12, "ps5_flatbed_012.3mf")

    study = []
    if EXE.is_file():
        study.append(_slice_cfg("curved_008_100pct_supp", p_c_008, 0.08, "100%", 1))
        study.append(_slice_cfg("curved_012_100pct_supp", p_c_012, 0.12, "100%", 1))
        study.append(_slice_cfg("curved_012_25pct_supp", p_c_012, 0.12, "25%", 1))
        study.append(_slice_cfg("curved_016_25pct_supp", p_c_016, 0.16, "25%", 1))
        study.append(_slice_cfg("flatbed_012_25pct_nosupp", p_f_012, 0.12, "25%", 0))

    (OUT_DIR / "print_time_study.json").write_text(json.dumps({"configs": study}, indent=2), encoding="utf-8")
    print(f"Print time study saved to {OUT_DIR / 'print_time_study.json'}")


if __name__ == "__main__":
    main()
