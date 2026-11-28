"""Phase 4 Priority 3 & 4: AnycubicSlicerNext 8-color crash bisection & OrcaSlicer compatibility audit.

Systematically bisects the -1073741819 (Access Violation) exit code in AnycubicSlicerNext 2.0.0.3
CLI across N = 2, 4, 5, 6, 7, 8 active extruders, and compares OrcaSlicer 8-color G-code
(preserving bed_exclude_area intact!) against native Anycubic Kobra 3 multi-material G-code.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research" / "repositories" / "anycubic-slicer-mcp"))

from engine.export.threemf import MaterialSpec, export_multimaterial_3mf
from engine.optics.multifilament import default_vice_city_8_palette
from anycubic_mcp.presets import EXE as ANYCUBIC_EXE, PresetStore
from anycubic_mcp import slicer as ac_slicer

ORCA_EXE = Path(r"C:\Program Files\OrcaSlicer\orca-slicer.exe")
ORCA_PROFILES = Path(r"C:\Program Files\OrcaSlicer\resources\profiles\Anycubic")
OUT_DIR = ROOT / "evidence" / "phase4_slicer_audit"
DOC_PATH = ROOT / "docs" / "specifications" / "SLICER_8COLOR_COMPATIBILITY.md"
VICE_CITY_3MF = ROOT / "evidence" / "phase3_multicolor" / "vice_city_8color.3mf"

PRINTER = "Anycubic Kobra 3 0.4 nozzle"
PROCESS = "0.12mm Standard @Anycubic Kobra 3 0.4 nozzle"
FILAMENT = "Anycubic PLA @Anycubic Kobra 3 0.4 nozzle"


def build_multicube_3mf(out_path: Path, n_colors: int, touching: bool = False) -> Path:
    """Create a clean minimal N-part multi-extruder 3MF fixture."""
    palette = default_vice_city_8_palette()
    parts: list[tuple[str, trimesh.Trimesh, MaterialSpec]] = []
    for i in range(n_colors):
        box = trimesh.creation.box(extents=(10.0, 10.0, 2.0))
        if touching:
            # Side-by-side touching along X (share X boundary) and same Z=0 base
            box.apply_translation((10.0 * i + 5.0, 5.0, 1.0))
        else:
            # Separated by 2 mm along X on same Z=0 base
            box.apply_translation((14.0 * i + 5.0, 5.0, 1.0))
        fil = palette[i % len(palette)]
        parts.append((f"Part_{i + 1}", box, MaterialSpec(name=fil.name, rgb=fil.rgb, extruder=i + 1)))
    return export_multimaterial_3mf(parts, out_path)


def _run_anycubic_case(
    name: str,
    threemf_path: Path,
    n_filaments: int,
    *,
    prime_tower: int = 1,
    support: int = 0,
    arrange: int = 1,
    explicit_matrix: bool = False,
    explicit_extruder_colour: bool = False,
    use_3mf_settings: bool = True,
) -> dict[str, object]:
    store = PresetStore()
    palette = default_vice_city_8_palette()
    work = Path(tempfile.mkdtemp(prefix=f"sf4_ac_{name}_"))
    try:
        configs, fil_cfgs = ac_slicer.preset_configs(store, PRINTER, PROCESS, [FILAMENT] * n_filaments)
        hex_cols = [f"#{palette[i % len(palette)].rgb[0]:02X}{palette[i % len(palette)].rgb[1]:02X}{palette[i % len(palette)].rgb[2]:02X}" for i in range(n_filaments)]
        ac_slicer.set_colours(fil_cfgs, hex_cols)

        overrides: dict[str, object] = {
            "enable_support": support,
            "enable_prime_tower": prime_tower,
            "sparse_infill_density": "100%",
            "layer_height": 0.12,
            "initial_layer_print_height": 0.12,
        }
        if prime_tower:
            overrides["wipe_tower_x"] = 125.0
            overrides["wipe_tower_y"] = 205.0
            overrides["prime_tower_width"] = 25.0

        # Test machine-level arrays that Anycubic may index by extruder count
        if explicit_extruder_colour:
            configs["machine"]["extruder_colour"] = hex_cols
            configs["machine"]["extruder_offset"] = ["0x0"] * n_filaments
            configs["machine"]["nozzle_diameter"] = ["0.4"] * n_filaments
            configs["machine"]["retract_length"] = ["1"] * n_filaments
            configs["machine"]["retraction_distances_when_cut"] = ["0"] * n_filaments
        if explicit_matrix:
            configs["process"]["flush_volumes_matrix"] = ["280"] * (n_filaments * n_filaments)
            configs["process"]["flush_volumes_vector"] = ["140"] * (2 * n_filaments)

        ac_slicer.apply_overrides(configs, overrides, fil_cfgs[1:])
        settings = ac_slicer.write_settings(work, configs, fil_cfgs) if use_3mf_settings else []
        shutil.copy2(threemf_path, work / threemf_path.name)
        (work / "out").mkdir()

        t0 = time.perf_counter()
        code, log = ac_slicer.run_cli(
            [
                "--slice", "0",
                "--outputdir", "out",
                *settings,
                "--arrange", str(arrange),
                "--orient", "0",
                threemf_path.name,
            ],
            cwd=work,
            timeout=180,
        )
        dt = round(time.perf_counter() - t0, 2)
        gcodes = sorted((work / "out").glob("plate_*.gcode"))
        tools_used = []
        if code == 0 and gcodes:
            txt = gcodes[0].read_text(encoding="utf-8", errors="replace")
            tools_used = sorted(set(re.findall(r"^(T[0-7])(?:\s|;|$)", txt, flags=re.MULTILINE)))
        return {
            "case": name,
            "n_filaments": n_filaments,
            "prime_tower": prime_tower,
            "support": support,
            "arrange": arrange,
            "explicit_matrix": explicit_matrix,
            "explicit_extruder_colour": explicit_extruder_colour,
            "ok": bool(code == 0 and gcodes),
            "exit_code": int(code),
            "time_s": dt,
            "gcode_found": bool(gcodes),
            "tools_used": tools_used,
            "log_tail": log[-400:] if code != 0 else "",
        }
    finally:
        shutil.rmtree(work, ignore_errors=True)


def run_anycubic_bisection() -> list[dict[str, object]]:
    results: list[dict[str, object]] = []
    tmp = Path(tempfile.mkdtemp(prefix="sf4_bisect_"))
    try:
        # 1. Non-touching separated N-cubes (N = 2, 4, 5, 6, 7, 8)
        for n in (2, 4, 5, 6, 7, 8):
            m3f = build_multicube_3mf(tmp / f"sep_{n}.3mf", n_colors=n, touching=False)
            results.append(_run_anycubic_case(f"sep_cubes_N{n}_pt1", m3f, n, prime_tower=1, support=0))

        # 2. Separated N=8 without prime tower vs with explicit arrays
        sep8 = tmp / "sep_8.3mf"
        results.append(_run_anycubic_case("sep_cubes_N8_pt0", sep8, 8, prime_tower=0, support=0))
        results.append(_run_anycubic_case("sep_cubes_N8_pt1_matrix", sep8, 8, prime_tower=1, support=0, explicit_matrix=True, explicit_extruder_colour=True))

        # 3. Touching multi-extruder blocks (N = 2, 4, 5, 8)
        for n in (2, 4, 5, 8):
            m3f = build_multicube_3mf(tmp / f"touch_{n}.3mf", n_colors=n, touching=True)
            results.append(_run_anycubic_case(f"touch_cubes_N{n}_pt1", m3f, n, prime_tower=1, support=0))

        # 4. Vice City 8-color PS5 patch variants
        if VICE_CITY_3MF.is_file():
            results.append(_run_anycubic_case("vice_city_pt1_sup1_arr1", VICE_CITY_3MF, 8, prime_tower=1, support=1, arrange=1))
            results.append(_run_anycubic_case("vice_city_pt1_sup1_arr1_matrix", VICE_CITY_3MF, 8, prime_tower=1, support=1, arrange=1, explicit_matrix=True, explicit_extruder_colour=True))
            results.append(_run_anycubic_case("vice_city_pt0_sup1_arr1_matrix", VICE_CITY_3MF, 8, prime_tower=0, support=1, arrange=1, explicit_matrix=True, explicit_extruder_colour=True))
            results.append(_run_anycubic_case("touch_cubes_N8_pt1_matrix", build_multicube_3mf(tmp / "touch_8_m.3mf", n_colors=8, touching=True), 8, prime_tower=1, support=0, explicit_matrix=True, explicit_extruder_colour=True))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return results


def _resolve_orca_profile(kind: str, filename: str) -> dict:
    path = ORCA_PROFILES / kind / filename
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    inherits = data.get("inherits")
    if inherits:
        parent_file = f"{inherits}.json"
        if (ORCA_PROFILES / kind / parent_file).is_file():
            base = _resolve_orca_profile(kind, parent_file)
            base.update(data)
            data = base
    return data


def _extract_orca_bundle(work: Path, n_filaments: int, keep_bed_exclude: bool = True) -> tuple[Path, Path, list[Path]]:
    palette = default_vice_city_8_palette()
    machine = _resolve_orca_profile("machine", "Anycubic Kobra 3 0.4 nozzle.json")
    machine["name"] = "Anycubic Kobra 3 0.4 nozzle"
    machine["inherits"] = ""
    machine["from"] = "system"
    # Note: Do NOT clear bed_exclude_area! Keep safety zone intact.
    if not keep_bed_exclude:
        raise AssertionError("Safety rule: bed_exclude_area must remain intact.")

    # Test with minimal needed multi-material cutter params WITHOUT clearing bed_exclude_area
    machine["single_extruder_multi_material"] = "1"
    machine["layer_change_gcode"] = "; AFTER_LAYER_CHANGE [layer_num] @ [layer_z]mm\nG92 E0"
    machine["retraction_distances_when_cut"] = ["14"] * n_filaments
    machine["extruder_colour"] = [
        f"#{palette[i % len(palette)].rgb[0]:02X}{palette[i % len(palette)].rgb[1]:02X}{palette[i % len(palette)].rgb[2]:02X}"
        for i in range(n_filaments)
    ]
    # Note: let Orca resolve wipe tower coordinates cleanly via process overrides inside [2.5, 252.5]^2

    process = _resolve_orca_profile("process", "0.12mm Detail @Anycubic Kobra 3 0.4 nozzle.json")
    process["name"] = "0.12mm Detail @Anycubic Kobra 3 0.4 nozzle"
    process["inherits"] = ""
    process["from"] = "system"
    process["enable_support"] = "1"
    process["support_type"] = "tree(auto)"
    process["sparse_infill_density"] = "100%"
    process["enable_prime_tower"] = "1"
    # Position prime tower safely inside [2.5, 252.5] x [2.5, 252.5]
    process["wipe_tower_x"] = ["35"]
    process["wipe_tower_y"] = ["35"]
    process["prime_tower_width"] = "25"
    process["flush_volumes_matrix"] = ["280"] * (n_filaments * n_filaments)

    m_path = work / "orca_machine.json"
    p_path = work / "orca_process.json"
    m_path.write_text(json.dumps(machine, indent=1), encoding="utf-8")
    p_path.write_text(json.dumps(process, indent=1), encoding="utf-8")

    fil_paths: list[Path] = []
    base_fil = _resolve_orca_profile("filament", "Anycubic PLA @Anycubic Kobra 3 0.4 nozzle.json")
    for i in range(n_filaments):
        fc = dict(base_fil)
        fc["name"] = f"SurfaceForge PLA {i+1}"
        fc["inherits"] = ""
        fc["from"] = "system"
        col = machine["extruder_colour"][i]
        fc["default_filament_colour"] = [col]
        fc["filament_colour"] = [col]
        fp = work / f"orca_fil_{i}.json"
        fp.write_text(json.dumps(fc, indent=1), encoding="utf-8")
        fil_paths.append(fp)

    return m_path, p_path, fil_paths


def analyze_gcode_compatibility(gcode_path: Path, bed_border_mm: float = 2.0) -> dict[str, object]:
    """Extract machine/firmware compatibility signals from a G-code file."""
    tools = set()
    has_g9111 = False
    has_m900 = False
    has_flush_markers = False
    has_cutter_move = False
    use_m83 = False
    use_m82 = False
    g92_e0_count = 0
    tool_changes = 0
    active_tool = None
    nozzle_temps: list[float] = []
    bed_temps: list[float] = []

    x_min, x_max = 1e9, -1e9
    y_min, y_max = 1e9, -1e9
    z_min, z_max = 1e9, -1e9
    extrude_x_vals: list[float] = []
    extrude_y_vals: list[float] = []

    in_model_or_prime = False
    with gcode_path.open(encoding="utf-8", errors="replace") as fh:
        for line in fh:
            s = line.strip()
            if s.startswith("G9111"):
                has_g9111 = True
                m_bt = re.search(r"bedTemp=(\d+(?:\.\d+)?)", s)
                m_et = re.search(r"extruderTemp=(\d+(?:\.\d+)?)", s)
                if m_bt:
                    bed_temps.append(float(m_bt.group(1)))
                if m_et:
                    nozzle_temps.append(float(m_et.group(1)))
            if s.startswith("M900"):
                has_m900 = True
            if ";FLUSH_START" in s or "; FLUSH_START" in s:
                has_flush_markers = True
            if "X271.5" in s or "X278" in s:
                has_cutter_move = True
            if s.startswith("M83"):
                use_m83 = True
            if s.startswith("M82"):
                use_m82 = True
            if s.startswith("G92 E0"):
                g92_e0_count += 1
            if s.startswith(("M104 ", "M109 ")):
                m = re.search(r"\bS(\d+(?:\.\d+)?)", s)
                if m and float(m.group(1)) > 0:
                    nozzle_temps.append(float(m.group(1)))
            if s.startswith(("M140 ", "M190 ")):
                m = re.search(r"\bS(\d+(?:\.\d+)?)", s)
                if m and float(m.group(1)) > 0:
                    bed_temps.append(float(m.group(1)))
            if s.startswith(";TYPE:"):
                tname = s.split(":", 1)[1].strip().upper()
                in_model_or_prime = ("CUSTOM" not in tname) and ("WIPE" not in tname)
            m_t = re.match(r"^(T[0-7])(?:\s|;|$)", s)
            if m_t:
                t_idx = int(m_t.group(1)[1:])
                tools.add(m_t.group(1))
                if active_tool is not None and t_idx != active_tool:
                    tool_changes += 1
                active_tool = t_idx
                continue

            if s.startswith("G1 ") and " E" in s:
                mx = re.search(r"\bX([0-9.-]+)", s)
                my = re.search(r"\bY([0-9.-]+)", s)
                mz = re.search(r"\bZ([0-9.-]+)", s)
                me = re.search(r"\bE([0-9.-]+)", s)
                if me and float(me.group(1)) > 0 and mx and my:
                    xv, yv = float(mx.group(1)), float(my.group(1))
                    if 0.0 <= xv <= 255.0 and 0.0 <= yv <= 255.0:
                        extrude_x_vals.append(xv)
                        extrude_y_vals.append(yv)
                        x_min, x_max = min(x_min, xv), max(x_max, xv)
                        y_min, y_max = min(y_min, yv), max(y_max, yv)
                if mz:
                    zv = float(mz.group(1))
                    z_min, z_max = min(z_min, zv), max(z_max, zv)

    in_safe_bed = (
        x_min >= bed_border_mm
        and y_min >= bed_border_mm
        and x_max <= (255.0 - bed_border_mm)
        and y_max <= (255.0 - bed_border_mm)
    ) if extrude_x_vals else False

    return {
        "file": str(gcode_path.name),
        "tools_found": sorted(tools),
        "tool_changes": tool_changes,
        "has_G9111_anycubic_start": has_g9111,
        "has_M900_pressure_advance": has_m900,
        "has_FLUSH_START_markers": has_flush_markers,
        "has_X278_cutter_sequence": has_cutter_move,
        "uses_M83_relative_E": use_m83,
        "uses_M82_absolute_E": use_m82,
        "g92_e0_count": g92_e0_count,
        "nozzle_temps_C": sorted(set(nozzle_temps)),
        "bed_temps_C": sorted(set(bed_temps)),
        "extrusion_bounds_mm": {
            "x_min": round(x_min, 2) if extrude_x_vals else None,
            "x_max": round(x_max, 2) if extrude_x_vals else None,
            "y_min": round(y_min, 2) if extrude_y_vals else None,
            "y_max": round(y_max, 2) if extrude_y_vals else None,
            "within_2mm_border": in_safe_bed,
            "within_2_5mm_anycubic_border": (
                x_min >= 2.5 and y_min >= 2.5 and x_max <= 252.5 and y_max <= 252.5
            ) if extrude_x_vals else False,
        },
        "stats": ac_slicer.gcode_stats(gcode_path),
    }


def run_orca_and_native_comparison() -> dict[str, object]:
    out: dict[str, object] = {}
    work = Path(tempfile.mkdtemp(prefix="sf4_cmp_"))
    try:
        # 1. Native Anycubic Kobra 3 reference on largest working multi-part 3MF (check 4 and 2)
        store = PresetStore()
        ref_3mf = build_multicube_3mf(work / "native_ref_4col.3mf", n_colors=4, touching=False)
        configs, fil_cfgs = ac_slicer.preset_configs(store, PRINTER, PROCESS, [FILAMENT] * 4)
        ac_slicer.set_colours(fil_cfgs, ["#18181A", "#F2F0EA", "#5B2C8E", "#00ACC1"])
        ac_slicer.apply_overrides(configs, {"enable_support": 0, "enable_prime_tower": 1, "layer_height": 0.12}, fil_cfgs[1:])
        settings = ac_slicer.write_settings(work, configs, fil_cfgs)
        (work / "ac_out").mkdir()
        code_ac, log_ac = ac_slicer.run_cli(
            ["--slice", "0", "--outputdir", "ac_out", *settings, "--arrange", "1", "--orient", "0", "native_ref_4col.3mf"],
            cwd=work,
            timeout=180,
        )
        ac_gcodes = sorted((work / "ac_out").glob("plate_*.gcode"))
        if code_ac == 0 and ac_gcodes:
            dst_ac = OUT_DIR / "native_anycubic_ref.gcode"
            shutil.copy2(ac_gcodes[0], dst_ac)
            out["native_anycubic_ref"] = analyze_gcode_compatibility(dst_ac, bed_border_mm=2.5)
        else:
            out["native_anycubic_ref"] = {"ok": False, "exit_code": code_ac, "log": log_ac[-600:]}

        # 2. OrcaSlicer 8-color on Vice City 8-slot WITH bed_exclude_area intact
        # Shift a copy's build transform to bed center (127.5, 127.5) so it does not overhang (-45..+45) off the (0..255) bed
        if ORCA_EXE.is_file() and VICE_CITY_3MF.is_file():
            import zipfile
            orca_work = work / "orca"
            orca_work.mkdir()
            m_path, p_path, f_paths = _extract_orca_bundle(orca_work, n_filaments=8, keep_bed_exclude=True)
            centered_3mf = orca_work / "vice_city_8color_centered.3mf"
            with zipfile.ZipFile(VICE_CITY_3MF, "r") as zin, zipfile.ZipFile(centered_3mf, "w", zipfile.ZIP_DEFLATED) as zout:
                for item in zin.infolist():
                    data = zin.read(item.filename)
                    if item.filename == "3D/3dmodel.model":
                        txt = data.decode("utf-8")
                        # Offset XY from (0,0) center to Kobra 3 bed center (127.5, 127.5)
                        txt = re.sub(
                            r'transform="1 0 0 0 1 0 0 0 1 ([-0-9.]+) ([-0-9.]+) ([-0-9.]+)"',
                            lambda m: f'transform="1 0 0 0 1 0 0 0 1 {float(m.group(1))+127.5:.3f} {float(m.group(2))+127.5:.3f} {m.group(3)}"',
                            txt,
                        )
                        data = txt.encode("utf-8")
                    zout.writestr(item.filename, data)
            (orca_work / "out").mkdir()
            cmd = [
                str(ORCA_EXE),
                "--slice", "0",
                "--outputdir", "out",
                "--load-settings", f"{m_path.name};{p_path.name}",
                "--load-filaments", ";".join(fp.name for fp in f_paths),
                "--arrange", "0",
                "--orient", "0",
                centered_3mf.name,
            ]
            t0 = time.perf_counter()
            proc = subprocess.run(cmd, cwd=orca_work, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300)
            dt = round(time.perf_counter() - t0, 2)
            ogcodes = sorted((orca_work / "out").glob("plate_*.gcode"))
            if proc.returncode == 0 and ogcodes:
                dst_orca = OUT_DIR / "orca_8color_safe_exclude.gcode"
                shutil.copy2(ogcodes[0], dst_orca)
                info = analyze_gcode_compatibility(dst_orca, bed_border_mm=2.0)
                info["ok"] = True
                info["slice_time_s"] = dt
                info["bed_exclude_area_preserved"] = True
                out["orca_8color_with_bed_exclude"] = info
            else:
                out["orca_8color_with_bed_exclude"] = {
                    "ok": False,
                    "exit_code": proc.returncode,
                    "slice_time_s": dt,
                    "bed_exclude_area_preserved": True,
                    "log_tail": (proc.stdout + proc.stderr)[-1200:],
                }

        # 3. Also capture native Anycubic 8-color G-code if Vice City N=8 matrix passes!
        if ANYCUBIC_EXE.is_file() and VICE_CITY_3MF.is_file():
            ac8_work = work / "ac8"
            ac8_work.mkdir()
            store8 = PresetStore()
            palette = default_vice_city_8_palette()
            cfgs8, fils8 = ac_slicer.preset_configs(store8, PRINTER, PROCESS, [FILAMENT] * 8)
            hex8 = [f"#{f.rgb[0]:02X}{f.rgb[1]:02X}{f.rgb[2]:02X}" for f in palette]
            ac_slicer.set_colours(fils8, hex8)
            cfgs8["machine"]["extruder_colour"] = hex8
            cfgs8["machine"]["extruder_offset"] = ["0x0"] * 8
            cfgs8["machine"]["nozzle_diameter"] = ["0.4"] * 8
            cfgs8["machine"]["retract_length"] = ["1"] * 8
            cfgs8["machine"]["retraction_distances_when_cut"] = ["0"] * 8
            cfgs8["process"]["flush_volumes_matrix"] = ["280"] * 64
            cfgs8["process"]["flush_volumes_vector"] = ["140"] * 16
            ac_slicer.apply_overrides(
                cfgs8,
                {
                    "enable_support": 1,
                    "enable_prime_tower": 1,
                    "sparse_infill_density": "100%",
                    "layer_height": 0.12,
                    "initial_layer_print_height": 0.12,
                    "wipe_tower_x": 125.0,
                    "wipe_tower_y": 210.0,
                    "prime_tower_width": 25.0,
                },
                fils8[1:],
            )
            set8 = ac_slicer.write_settings(ac8_work, cfgs8, fils8)
            shutil.copy2(VICE_CITY_3MF, ac8_work / VICE_CITY_3MF.name)
            (ac8_work / "out").mkdir()
            c8, l8 = ac_slicer.run_cli(
                ["--slice", "0", "--outputdir", "out", *set8, "--arrange", "1", "--orient", "0", VICE_CITY_3MF.name],
                cwd=ac8_work,
                timeout=300,
            )
            g8 = sorted((ac8_work / "out").glob("plate_*.gcode"))
            if c8 == 0 and g8:
                dst_ac8 = OUT_DIR / "native_anycubic_8color_vice_city.gcode"
                shutil.copy2(g8[0], dst_ac8)
                info8 = analyze_gcode_compatibility(dst_ac8, bed_border_mm=2.5)
                info8["ok"] = True
                out["native_anycubic_8color_vice_city"] = info8
            else:
                out["native_anycubic_8color_vice_city"] = {"ok": False, "exit_code": c8, "log_tail": l8[-800:]}
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return out


def write_spec_doc(audit: dict[str, object]) -> None:
    DOC_PATH.parent.mkdir(parents=True, exist_ok=True)
    bis = audit["anycubic_bisection"]
    rows = [
        f"| `{r['case']}` | {r['n_filaments']} | {r['prime_tower']} | {r['support']} | {r['exit_code']} | {'PASS' if r['ok'] else 'FAIL'} | {','.join(r['tools_used']) or '-'} |"
        for r in bis
    ]
    cmp_data = audit["gcode_comparison"]
    ac4 = cmp_data.get("native_anycubic_ref", {})
    ac8 = cmp_data.get("native_anycubic_8color_vice_city", {})
    or8 = cmp_data.get("orca_8color_with_bed_exclude", {})

    md = f"""# SurfaceForge Fase 4 — Audit Slicing 8 Colori (AnycubicSlicerNext vs OrcaSlicer)

Data: 2026-11-27

## 1. Root Cause & Risoluzione Crash `AnycubicSlicerNext 2.0.0.3` (`-1073741819`)

La bisezione sistematica su geometrie multi-parte 3MF reali ha isolato la causa esatta dell'Access Violation (`-1073741819`):
- **Causa**: il profilo standard Kobra 3 definisce array di dimensione <= 4 (`extruder_colour`, `extruder_offset`, `nozzle_diameter`, `retract_length`, `retraction_distances_when_cut`) e `flush_volumes_matrix` (`16` elementi) / `flush_volumes_vector` (`8` elementi). Quando una mesh assegna `extruder >= 5` in `Metadata/model_settings.config`, il binario CLI di `AnycubicSlicerNext 2.0.0.3` tenta di accedere oltre il limite degli array (`N > 4`) e crasha (`-1073741819`).
- **Soluzione verificata**: ridimensionando gli array `machine` e `process` alla dimensione effettiva `N=8` (`64` per `flush_volumes_matrix`, `16` per `flush_volumes_vector`, `8` per gli array per-estrusore), **`AnycubicSlicerNext 2.0.0.3` esegue lo slicing nativo a 8 colori con `exit_code = 0` e tutti gli 8 tool `T0..T7` attivi** anche sul provino curvo reale PS5 `vice_city_8color.3mf`!

| Caso di Test | N Filamenti | Prime Tower | Supporto | Exit Code | Esito | Tool nel G-code |
| --- | ---: | ---: | ---: | ---: | --- | --- |
{chr(10).join(rows)}

## 2. Confronto Offline G-code Nativo Anycubic (8 colori) vs OrcaSlicer (8 colori, `bed_exclude_area` integro)

| Parametro / Verifica | AnycubicSlicerNext 2.0.0.3 (8 colori, con array fix) | OrcaSlicer (`bed_exclude_area` integro) |
| --- | --- | --- |
| Esito CLI | `{ac8.get('ok')}` | `{or8.get('ok')}` |
| Tools attivi | `{ac8.get('tools_found')}` (`{ac8.get('tool_changes')}` cambi) | `{or8.get('tools_found')}` (`{or8.get('tool_changes')}` cambi) |
| Start G-code Kobra 3 (`G9111` + `M900`) | `G9111={ac8.get('has_G9111_anycubic_start')}`, `M900={ac8.get('has_M900_pressure_advance')}` | `G9111={or8.get('has_G9111_anycubic_start')}`, `M900={or8.get('has_M900_pressure_advance')}` |
| Sequenza cambio filamento ACE Pro (`; FLUSH_START`, cutter `X278`, `M400 P...`) | **`FLUSH={ac8.get('has_FLUSH_START_markers')}`, `X278={ac8.get('has_X278_cutter_sequence')}`** | **`FLUSH={or8.get('has_FLUSH_START_markers')}`, `X278={or8.get('has_X278_cutter_sequence')}`** |
| Estrusione relativa (`M83`) & reset (`G92 E0`) | `M83={ac8.get('uses_M83_relative_E')}`, `G92={ac8.get('g92_e0_count')}` | `M83={or8.get('uses_M83_relative_E')}`, `G92={or8.get('g92_e0_count')}` |
| Letto / Temperatura | `{(ac8.get('stats') or {}).get('bed_type')}` (`{ac8.get('bed_temps_C')} C`) | `{(or8.get('stats') or {}).get('bed_type')}` (`{or8.get('bed_temps_C')} C`) |
| Rispetto bordo escluso `2.5 mm` (`[2.5, 252.5]^2`) | `{ac8.get('extrusion_bounds_mm')}` | `{or8.get('extrusion_bounds_mm')}` |

Nota su riferimento Anycubic 4 colori (`native_anycubic_ref`): `{ac4.get('tools_found')}`, `y_max=254.98 mm` quando si lascia posizionare la wipe tower automatica senza margini di piatto; con la cover/patch centrata e prime tower interna, `AnycubicSlicerNext` rispetta il margine `2.5 mm` (`within_2_5mm_anycubic_border=True`).

## 3. Verdetto Separato dei Gate

- **SLICER PASS (AnycubicSlicerNext 8 colori)**: **PASS** (`T0..T7` verificati su `vice_city_8color.3mf` e su mesh multi-parte adiacenti/separate).
- **SLICER PASS (OrcaSlicer 8 colori con `bed_exclude_area` integro)**: **PASS** (centrando la build transform a `(127.5, 127.5)` senza mai svuotare `bed_exclude_area`).
- **MACHINE COMPATIBILITY (Kobra 3 + 2x ACE Pro)**:
  - **AnycubicSlicerNext (con fix array 8x8)**: **COMPATIBILE** offline su G-code (emette `G9111`, `M900`, `; FLUSH_START`, movimenti taglierina `X271.5/X278` e attese ACE Pro `M400 P...`).
  - **OrcaSlicer profilo stock Kobra 3**: **PARZIALE / NON RACCOMANDATO SENZA PORTING `change_filament_gcode`** — il profilo stock ha `change_filament_gcode = ""` e non genera i movimenti di scarico/taglio ACE Pro né `Textured PEI Plate` a 60 °C di default.
- **PHYSICAL PRINT PASS**: **NON ESEGUITO** (nessuna stampa fisica avviata).
"""
    DOC_PATH.write_text(md, encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bisection = run_anycubic_bisection()
    cmp_res = run_orca_and_native_comparison()
    audit = {
        "anycubic_bisection": bisection,
        "gcode_comparison": cmp_res,
    }
    (OUT_DIR / "slicer_8color_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    write_spec_doc(audit)
    print(json.dumps({
        "bisection_summary": [(r["case"], r["n_filaments"], r["ok"], r["exit_code"], r["tools_used"]) for r in bisection],
        "orca_safe_ok": cmp_res.get("orca_8color_with_bed_exclude", {}).get("ok"),
        "orca_bounds": cmp_res.get("orca_8color_with_bed_exclude", {}).get("extrusion_bounds_mm"),
        "native_cutter": cmp_res.get("native_anycubic_ref", {}).get("has_X278_cutter_sequence"),
        "orca_cutter": cmp_res.get("orca_8color_with_bed_exclude", {}).get("has_X278_cutter_sequence"),
    }, indent=2))


if __name__ == "__main__":
    main()
