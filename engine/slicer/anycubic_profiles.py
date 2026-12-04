"""Isolated, versioned Anycubic Kobra 3 Dual-ACE Pro (8-slot) derived slicer profiles.

Reads vendor system presets in READ-ONLY mode via PresetStore, NEVER modifies global
AnycubicSlicerNext presets on disk, and writes isolated profiles into:
  profiles/anycubic_kobra3_dual_ace_v1/
Fixing the N>4 array-bounds crash (-1073741819) and keeping bed_exclude_area intact.
"""

from __future__ import annotations

import datetime as dt
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
import zipfile


def _resolve_package_root() -> Path:
    if getattr(sys, "frozen", False):
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            return Path(meipass).resolve()
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent.parent


def _discover_anycubic_exe() -> Path | None:
    env_exe = os.environ.get("ANYCUBIC_SLICER_EXE", "").strip()
    if env_exe:
        p = Path(env_exe).expanduser()
        if p.is_file():
            return p
    if os.name == "nt":
        for env_key, default_pf in (("ProgramFiles", r"C:\Program Files"), ("ProgramFiles(x86)", r"C:\Program Files (x86)")):
            base = os.environ.get(env_key, default_pf)
            cand = Path(base) / "AnycubicSlicerNext" / "AnycubicSlicerNext.exe"
            if cand.is_file():
                return cand
    return None


def _run_anycubic_cli(args: list[str], cwd: Path, timeout: int = 300) -> tuple[int, str]:
    if ac_slicer is not None and ANYCUBIC_EXE is not None and Path(ANYCUBIC_EXE).is_file():
        return ac_slicer.run_cli(args, cwd=cwd, timeout=timeout)
    exe = Path(ANYCUBIC_EXE) if ANYCUBIC_EXE is not None else _discover_anycubic_exe()
    if exe is None or not exe.is_file():
        raise FileNotFoundError("AnycubicSlicerNext.exe not found; set ANYCUBIC_SLICER_EXE.")
    no_win = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    proc = subprocess.run(
        [str(exe), *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        stdin=subprocess.DEVNULL,
        creationflags=no_win,
    )
    code = int(proc.returncode)
    if code > 0x7FFFFFFF:
        code -= 1 << 32
    return code, (proc.stdout or "") + (proc.stderr or "")


ROOT = _resolve_package_root()
_ANYCUBIC_MCP_DIR = ROOT / "research" / "repositories" / "anycubic-slicer-mcp"
if _ANYCUBIC_MCP_DIR.is_dir() and str(_ANYCUBIC_MCP_DIR) not in sys.path:
    sys.path.insert(0, str(_ANYCUBIC_MCP_DIR))

try:
    from anycubic_mcp.presets import EXE as _MCP_EXE, PresetStore
    from anycubic_mcp import slicer as ac_slicer
    ANYCUBIC_EXE = _MCP_EXE if (_MCP_EXE is not None and Path(_MCP_EXE).is_file()) else _discover_anycubic_exe()
except ImportError:
    ANYCUBIC_EXE = _discover_anycubic_exe()
    PresetStore = None
    ac_slicer = None

PROFILES_DIR = ROOT / "profiles" / "anycubic_kobra3_dual_ace_v1"
BASE_PRINTER_04 = "Anycubic Kobra 3 0.4 nozzle"
BASE_PRINTER_02 = "Anycubic Kobra 3 0.2 nozzle"
BASE_FILAMENT_04 = "Anycubic PLA @Anycubic Kobra 3 0.4 nozzle"
BASE_FILAMENT_02 = "Anycubic PLA @Anycubic Kobra 3 0.2 nozzle"


def build_versioned_kobra3_8slot_profiles(
    out_dir: Path = PROFILES_DIR,
    hex_colours: list[str] | None = None,
) -> dict[str, object]:
    """Export isolated 8-slot machine/process/filament JSONs without touching global presets."""
    out_dir.mkdir(parents=True, exist_ok=True)
    colours = hex_colours or [
        "#18181A", "#F2F0EA", "#5B2C8E", "#D81B7A",
        "#F48FB1", "#F57C00", "#FDD835", "#00ACC1",
    ]
    n_slots = len(colours)

    if PresetStore is None:
        raise RuntimeError(
            "Local AnycubicSlicerNext / anycubic-slicer-mcp tooling is not installed in this environment."
        )
    store = PresetStore()
    compat_04 = sorted({BASE_PRINTER_04, store.system_root_name("machine", BASE_PRINTER_04), "SurfaceForge Kobra 3 Dual-ACE 0.4 (v1)"})
    compat_02 = sorted({BASE_PRINTER_02, store.system_root_name("machine", BASE_PRINTER_02), "SurfaceForge Kobra 3 Dual-ACE 0.2 (v1)"})

    machine_04 = store.resolve("machine", BASE_PRINTER_04)
    machine_04["name"] = "SurfaceForge Kobra 3 Dual-ACE 0.4 (v1)"
    machine_04["inherits"] = store.system_root_name("machine", BASE_PRINTER_04)
    machine_04["extruder_colour"] = list(colours)
    machine_04["extruder_offset"] = ["0x0"] * n_slots
    machine_04["nozzle_diameter"] = ["0.4"] * n_slots
    machine_04["retract_length"] = ["1"] * n_slots
    machine_04["retraction_distances_when_cut"] = ["0"] * n_slots

    machine_02 = store.resolve("machine", BASE_PRINTER_02)
    machine_02["name"] = "SurfaceForge Kobra 3 Dual-ACE 0.2 (v1)"
    machine_02["inherits"] = store.system_root_name("machine", BASE_PRINTER_02)
    machine_02["extruder_colour"] = list(colours)
    machine_02["extruder_offset"] = ["0x0"] * n_slots
    machine_02["nozzle_diameter"] = ["0.2"] * n_slots
    machine_02["retract_length"] = ["1"] * n_slots
    machine_02["retraction_distances_when_cut"] = ["0"] * n_slots

    (out_dir / "machine_kobra3_dual_ace_04_v1.json").write_text(json.dumps(machine_04, indent=2), encoding="utf-8")
    (out_dir / "machine_kobra3_dual_ace_02_v1.json").write_text(json.dumps(machine_02, indent=2), encoding="utf-8")

    process_specs = [
        ("process_008_hybrid_v1.json", "0.08mm Standard @Anycubic Kobra 3 0.4 nozzle", 0.08, "25%", compat_04),
        ("process_012_hybrid_v1.json", "0.12mm Standard @Anycubic Kobra 3 0.4 nozzle", 0.12, "25%", compat_04),
        ("process_016_fast_v1.json", "0.16mm Standard @Anycubic Kobra 3 0.4 nozzle", 0.16, "25%", compat_04),
        ("process_010_02nozzle_v1.json", "0.10mm Standard @Anycubic Kobra 3 0.2 nozzle", 0.10, "25%", compat_02),
    ]
    saved_processes = []
    for fname, base_name, lh, infill, compat_list in process_specs:
        proc = store.resolve("process", base_name)
        proc["name"] = f"SurfaceForge {base_name} (v1)"
        proc["compatible_printers"] = compat_list
        proc["compatible_printers_condition"] = ""
        proc["flush_volumes_matrix"] = ["280"] * (n_slots * n_slots)
        proc["flush_volumes_vector"] = ["140"] * (2 * n_slots)
        proc["layer_height"] = str(lh)
        proc["initial_layer_print_height"] = str(lh)
        proc["sparse_infill_density"] = infill
        proc["wall_loops"] = "2"
        proc["top_shell_layers"] = "5"
        proc["bottom_shell_layers"] = "5"
        proc["enable_prime_tower"] = "1"
        proc["prime_tower_width"] = "25"
        (out_dir / fname).write_text(json.dumps(proc, indent=2), encoding="utf-8")
        saved_processes.append(fname)

    # Export isolated 8-slot filament JSONs (0.4 and 0.2 base)
    for tag, fil_name, compat_list in [("04", BASE_FILAMENT_04, compat_04), ("02", BASE_FILAMENT_02, compat_02)]:
        base_f = store.resolve("filament", fil_name)
        for i, hx in enumerate(colours):
            fc = dict(base_f)
            fc["name"] = f"SurfaceForge PLA Slot {i+1} ({hx})"
            fc["compatible_printers"] = compat_list
            fc["compatible_printers_condition"] = ""
            fc["compatible_prints"] = []
            fc["compatible_prints_condition"] = ""
            fc["filament_colour"] = [hx]
            fc["default_filament_colour"] = [hx]
            (out_dir / f"filament_{tag}_slot_{i+1}.json").write_text(json.dumps(fc, indent=2), encoding="utf-8")

    manifest = {
        "profile_version": "1.0.0",
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "source_slicer_exe": str(ANYCUBIC_EXE),
        "printable_domain_mm": machine_04.get("printable_area"),
        "bed_exclude_area_mm": machine_04.get("bed_exclude_area"),
        "nominal_volume_mm": [250.0, 250.0, 260.0],
        "usable_safe_bounds_mm": [2.5, 252.5, 2.5, 252.5],
        "n_slots": n_slots,
        "flush_matrix_len": n_slots * n_slots,
        "machine_profiles": ["machine_kobra3_dual_ace_04_v1.json", "machine_kobra3_dual_ace_02_v1.json"],
        "process_profiles": saved_processes,
        "safety_note": "Derived read-only from system presets; global AnycubicSlicerNext presets remain untouched.",
    }
    (out_dir / "profile_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def inspect_3mf_extruder_slots(threemf_path: Path) -> list[int]:
    """Extract and validate unique 1-based physical ACE extruder slots (1..8) from Metadata/model_settings.config."""
    with zipfile.ZipFile(threemf_path, "r") as zf:
        if "Metadata/model_settings.config" not in zf.namelist():
            return []
        cfg = ET.fromstring(zf.read("Metadata/model_settings.config"))
    slots: set[int] = set()
    for part in cfg.findall(".//part"):
        ext_el = part.find("./metadata[@key='extruder']")
        if ext_el is not None:
            val_raw = ext_el.attrib.get("value", "")
            slot_i = int(val_raw)
            if slot_i < 1 or slot_i > 8:
                raise ValueError(f"3MF extruder slot {slot_i} out of valid ACE Pro range 1..8.")
            slots.add(slot_i)
    return sorted(slots)


def slice_with_versioned_profile(
    threemf_path: Path,
    *,
    nozzle_mm: float = 0.4,
    layer_height_mm: float = 0.12,
    n_active_colors: int = 8,
    physical_slots: list[int] | None = None,
    bay_capacity: int | None = None,
    sparse_infill_density: str = "25%",
    enable_support: int = 1,
    wipe_tower_xy: tuple[float, float] = (185.0, 115.0),
    arrange: int = 0,
    work_dir: Path | None = None,
) -> tuple[bool, Path | None, dict[str, object]]:
    """Slice a 3MF using the isolated versioned Dual-ACE profile into work_dir (offline only)."""
    if ANYCUBIC_EXE is None or not Path(ANYCUBIC_EXE).is_file():
        return False, None, {"error": f"AnycubicSlicerNext not available in this environment ({ANYCUBIC_EXE})"}
    if not (PROFILES_DIR / "profile_manifest.json").is_file():
        build_versioned_kobra3_8slot_profiles()

    if work_dir is None:
        import tempfile
        work_dir = Path(tempfile.mkdtemp(prefix="sf5_prof_slice_"))
    else:
        work_dir = Path(work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)

    used_slots = inspect_3mf_extruder_slots(Path(threemf_path))
    validated_phys: list[int] = []
    if physical_slots is not None:
        if not physical_slots:
            raise ValueError("physical_slots must not be empty.")
        seen: set[int] = set()
        for s in physical_slots:
            if isinstance(s, bool) or not isinstance(s, int) or s < 1 or s > 8 or s in seen:
                raise ValueError(f"Invalid or duplicate ACE physical slot: {s!r}")
            seen.add(s)
            validated_phys.append(s)
        if used_slots:
            unexpected_slots = sorted(set(used_slots) - set(validated_phys))
            if unexpected_slots:
                raise ValueError(
                    f"3MF {Path(threemf_path).name} uses ACE slots {used_slots} outside configured physical_slots "
                    f"{validated_phys} (unconfigured: {unexpected_slots})."
                )

    active_color_count = len(used_slots) if used_slots else int(n_active_colors)
    max_slot = max([*(used_slots or [1]), *(validated_phys or [1]), int(n_active_colors), int(bay_capacity or 1)])
    if max_slot > 8:
        raise ValueError(f"ACE Pro bay index {max_slot} exceeds 8-slot capacity.")
    loaded_bay_count = 8 if max_slot > 4 else max(2, max_slot)

    noz_tag = "02" if abs(nozzle_mm - 0.2) < 0.05 else "04"
    m_src = PROFILES_DIR / f"machine_kobra3_dual_ace_{noz_tag}_v1.json"
    if noz_tag == "02":
        p_src = PROFILES_DIR / "process_010_02nozzle_v1.json"
    elif abs(layer_height_mm - 0.08) < 0.01:
        p_src = PROFILES_DIR / "process_008_hybrid_v1.json"
    elif abs(layer_height_mm - 0.16) < 0.01:
        p_src = PROFILES_DIR / "process_016_fast_v1.json"
    else:
        p_src = PROFILES_DIR / "process_012_hybrid_v1.json"

    m_cfg = json.loads(m_src.read_text(encoding="utf-8"))
    p_cfg = json.loads(p_src.read_text(encoding="utf-8"))

    # Adapt process overrides cleanly per run without mutating versioned profiles on disk
    p_cfg["layer_height"] = str(layer_height_mm)
    p_cfg["initial_layer_print_height"] = str(layer_height_mm)
    p_cfg["sparse_infill_density"] = sparse_infill_density
    p_cfg["enable_support"] = str(enable_support)
    p_cfg["wipe_tower_x"] = [str(wipe_tower_xy[0])]
    p_cfg["wipe_tower_y"] = [str(wipe_tower_xy[1])]
    p_cfg["enable_prime_tower"] = "1" if active_color_count > 1 else "0"

    (work_dir / "machine.json").write_text(json.dumps(m_cfg, indent=1), encoding="utf-8")
    (work_dir / "process.json").write_text(json.dumps(p_cfg, indent=1), encoding="utf-8")
    fil_names = []
    for i in range(loaded_bay_count):
        fname = f"filament_{noz_tag}_slot_{i+1}.json"
        shutil.copy2(PROFILES_DIR / fname, work_dir / f"filament_{i}.json")
        fil_names.append(f"filament_{i}.json")

    shutil.copy2(threemf_path, work_dir / Path(threemf_path).name)
    (work_dir / "out").mkdir(exist_ok=True)
    code, log = _run_anycubic_cli(
        [
            "--slice", "0",
            "--outputdir", "out",
            "--load-settings", "machine.json;process.json",
            "--load-filaments", ";".join(fil_names),
            "--arrange", str(arrange),
            "--orient", "0",
            Path(threemf_path).name,
        ],
        cwd=work_dir,
        timeout=300,
    )
    gcodes = sorted((work_dir / "out").glob("plate_*.gcode"))
    if code != 0 or not gcodes:
        return False, None, {
            "exit_code": int(code),
            "log_tail": log[-600:],
            "active_color_count": active_color_count,
            "used_physical_slots": used_slots,
            "configured_physical_slots": list(validated_phys),
            "loaded_bay_count": loaded_bay_count,
            "wipe_tower_xy": list(wipe_tower_xy),
        }
    return True, gcodes[0], {
        "exit_code": 0,
        "gcode": str(gcodes[0]),
        "active_color_count": active_color_count,
        "used_physical_slots": used_slots,
        "configured_physical_slots": list(validated_phys),
        "loaded_bay_count": loaded_bay_count,
        "wipe_tower_xy": list(wipe_tower_xy),
    }


def verify_gcode_model_slots(
    gcode_breakdown: dict[str, object],
    expected_3mf_slots: list[int],
    configured_physical_slots: list[int],
) -> dict[str, object]:
    """Verify actual G-code model extrusion tool moves (T0..T7, excluding purge/prime/support)
    against both 3MF extruder slots and configured ACE Pro physical slots (1..8).
    """
    active_tools_raw = list(gcode_breakdown.get("active_tools") or [])
    actual_slots: list[int] = []
    invalid_tools: list[str] = []
    for tool_name in active_tools_raw:
        s = str(tool_name).strip().upper()
        if s.startswith("T") and s[1:].isdigit():
            slot = int(s[1:]) + 1
            if 1 <= slot <= 8:
                actual_slots.append(slot)
                continue
        invalid_tools.append(str(tool_name))
    actual_slots = sorted(set(actual_slots))

    exp_set = sorted(set(int(s) for s in expected_3mf_slots))
    cfg_set = sorted(set(int(s) for s in configured_physical_slots))

    unexpected_vs_configured = sorted(set(actual_slots) - set(cfg_set))
    unexpected_vs_3mf = sorted(set(actual_slots) - set(exp_set)) if exp_set else []
    missing_vs_3mf = sorted(set(exp_set) - set(actual_slots)) if exp_set else []
    no_model_extrusion_detected = len(actual_slots) == 0

    errors: list[str] = []
    dialect_supported = bool(gcode_breakdown.get("dialect_supported", True))
    metrics_valid = bool(gcode_breakdown.get("metrics_valid", True))
    dialect_status = str(gcode_breakdown.get("dialect_status", "SUPPORTED"))
    if not dialect_supported or not metrics_valid:
        issues = list(gcode_breakdown.get("dialect_issues") or [])
        errors.append(
            f"Dialetto/metriche G-code non valide o non supportate ({dialect_status}): "
            + ("; ".join(issues) if issues else "controllo fallito")
        )
    if invalid_tools:
        errors.append(f"tool G-code non validi: {invalid_tools}")
    if no_model_extrusion_detected:
        errors.append("nessuna estrusione modello (esclusi prime tower/support/purge) rilevata nel G-code")
    if unexpected_vs_configured:
        errors.append(
            f"slot estrusi nel G-code modello fuori dai bay configurati {cfg_set}: {unexpected_vs_configured}"
        )
    if unexpected_vs_3mf:
        errors.append(
            f"slot estrusi nel G-code modello non dichiarati nel 3MF {exp_set}: {unexpected_vs_3mf}"
        )
    if missing_vs_3mf:
        errors.append(
            f"slot attesi dal 3MF {exp_set} mancanti dalle estrusioni modello G-code: {missing_vs_3mf}"
        )

    return {
        "passed": len(errors) == 0,
        "dialect_status": dialect_status,
        "dialect_supported": dialect_supported,
        "metrics_valid": metrics_valid,
        "configured_physical_slots": cfg_set,
        "expected_3mf_slots": exp_set,
        "actual_model_extruded_slots": actual_slots,
        "unexpected_vs_configured": unexpected_vs_configured,
        "unexpected_vs_3mf": unexpected_vs_3mf,
        "missing_vs_3mf": missing_vs_3mf,
        "no_model_extrusion_detected": no_model_extrusion_detected,
        "errors": errors,
    }


if __name__ == "__main__":
    print(json.dumps(build_versioned_kobra3_8slot_profiles(), indent=2))
