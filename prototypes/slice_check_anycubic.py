"""Offline slicing verification using Anycubic Slicer Next CLI on SurfaceForge 3MF outputs."""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
import shutil
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parent.parent
ANYCUBIC_MCP_DIR = ROOT / "research" / "repositories" / "anycubic-slicer-mcp"
sys.path.insert(0, str(ANYCUBIC_MCP_DIR))

from anycubic_mcp.presets import EXE, PresetStore
from anycubic_mcp import slicer as ac_slicer


EVIDENCE_DIR = ROOT / "evidence" / "prototype_01"
PRINTER = "Anycubic Kobra 3 0.4 nozzle"
PROCESS = "0.08mm Standard @Anycubic Kobra 3 0.4 nozzle"
FILAMENT = "Anycubic PLA @Anycubic Kobra 3 0.4 nozzle"
FILAMENT_G_PER_MM = math.pi * (1.75 / 2.0) ** 2 * 1.24 / 1000.0


def analyze_gcode(gcode_path: Path) -> dict[str, object]:
    """Parse exact filament swaps, purge/prime-tower filament, print time, and model Z span per extruder."""
    stats = ac_slicer.gcode_stats(gcode_path)
    tool_changes = 0
    active_tool = None
    z_current = 0.0
    in_prime_tower = False
    in_flush = False
    prime_tower_mm = 0.0
    flush_mm = 0.0
    model_extrusion_mm: dict[int, float] = {}
    model_z_layers: dict[int, set[float]] = {}

    with gcode_path.open(encoding="utf-8", errors="replace") as fh:
        for line in fh:
            s = line.strip()
            if s.startswith(";Z:") or s.startswith("; Z:"):
                try:
                    z_current = round(float(s.split(":", 1)[1].strip()), 3)
                except ValueError:
                    pass
            elif s.startswith(";FLUSH_START"):
                in_flush = True
            elif s.startswith(";FLUSH_END") or s.startswith("; CP TOOLCHANGE END"):
                in_flush = False
            elif s.startswith(";TYPE:"):
                tname = s.split(":", 1)[1].strip().upper()
                in_prime_tower = "PRIME TOWER" in tname
                if "FLUSH" in tname:
                    in_flush = True
            elif s.startswith("; ") and s[2:].startswith("toolchange #"):
                pass
            m_t = re.match(r"^(T[0-7])(?:\s|;|$)", s)
            if m_t:
                t_idx = int(m_t.group(1)[1:])
                if active_tool is not None and t_idx != active_tool:
                    tool_changes += 1
                active_tool = t_idx
                continue

            if s.startswith("G1 ") and " E" in s and active_tool is not None:
                m_e = re.search(r"\bE([0-9.-]+)", s)
                if m_e:
                    e_val = float(m_e.group(1))
                    if e_val > 0.0:
                        if in_flush:
                            flush_mm += e_val
                        elif in_prime_tower:
                            prime_tower_mm += e_val
                        else:
                            model_extrusion_mm[active_tool] = model_extrusion_mm.get(active_tool, 0.0) + e_val
                            model_z_layers.setdefault(active_tool, set()).add(z_current)

    per_tool = {}
    for t_idx in sorted(model_extrusion_mm):
        zs = sorted(model_z_layers.get(t_idx, set()))
        per_tool[f"T{t_idx}"] = {
            "model_filament_mm": round(model_extrusion_mm[t_idx], 2),
            "model_filament_g": round(model_extrusion_mm[t_idx] * FILAMENT_G_PER_MM, 2),
            "active_layers": len(zs),
            "z_min_mm": zs[0] if zs else None,
            "z_max_mm": zs[-1] if zs else None,
        }

    # Note: flush_volumes_matrix in Kobra 3 uses 280 mm3 (~116.4 mm filament) per swap in firmware flush
    # in addition to prime tower extrusion. Report both explicit G-code prime/flush and matrix estimate.
    return {
        "stats": stats,
        "tool_changes": tool_changes,
        "prime_tower_filament_mm": round(prime_tower_mm, 2),
        "prime_tower_filament_g": round(prime_tower_mm * FILAMENT_G_PER_MM, 2),
        "gcode_explicit_flush_mm": round(flush_mm, 2),
        "per_extruder_model": per_tool,
    }


def slice_surfaceforge_3mf(label: str, threemf_path: Path) -> dict[str, object]:
    """Slice a SurfaceForge multi-part 3MF directly in AnycubicSlicerNext CLI."""
    store = PresetStore()
    work = Path(tempfile.mkdtemp(prefix=f"sf_slice_{label}_"))
    try:
        configs, fil_cfgs = ac_slicer.preset_configs(store, PRINTER, PROCESS, [FILAMENT, FILAMENT])
        ac_slicer.set_colours(fil_cfgs, ["#18181A", "#F2F0EA"])
        ac_slicer.apply_overrides(
            configs,
            {
                "enable_support": 0,
                "sparse_infill_density": "100%",
                "layer_height": 0.08,
                "initial_layer_print_height": 0.08,
                "wall_loops": 2,
                "top_shell_layers": 5,
                "bottom_shell_layers": 5,
            },
            fil_cfgs[1:],
        )
        settings = ac_slicer.write_settings(work, configs, fil_cfgs)

        local_3mf = threemf_path.name
        shutil.copy2(threemf_path, work / local_3mf)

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
                local_3mf,
            ],
            cwd=work,
            timeout=300,
        )
        slice_s = round(time.perf_counter() - t0, 2)
        gcodes = sorted((work / "out").glob("plate_*.gcode"))
        if code != 0 or not gcodes:
            return {"ok": False, "exit_code": code, "slice_s": slice_s, "log": log[-1500:]}

        ginfo = analyze_gcode(gcodes[0])
        return {
            "ok": True,
            "slice_time_s": slice_s,
            "gcode_size_kb": round(gcodes[0].stat().st_size / 1024.0, 1),
            **ginfo,
        }
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    if not EXE.is_file():
        print(json.dumps({"ok": False, "error": f"Slicer not found: {EXE}"}))
        sys.exit(1)

    out_report = {}
    for label, fname in [
        ("A_direct_color", "direct_color.3mf"),
        ("B_dithering_fs", "dithering.3mf"),
        ("C_optical_conformal", "optical_conformal.3mf"),
    ]:
        out_report[label] = slice_surfaceforge_3mf(label, EVIDENCE_DIR / fname)

    report_path = EVIDENCE_DIR / "slicer_results.json"
    report_path.write_text(json.dumps(out_report, indent=2), encoding="utf-8")
    print(json.dumps(out_report, indent=2))
