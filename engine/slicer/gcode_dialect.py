"""Explicit G-code dialect parser for SurfaceForge offline slicer verification.

Supported dialect:
  Marlin/Klipper G-code produced by AnycubicSlicerNext / OrcaSlicer / PrusaSlicer featuring:
  - Extrusion mode tracking: M82 (absolute E) and M83 (relative E), plus G92 E<val> resets
  - Feature markers: ';TYPE:Outer wall', ';TYPE:Prime tower', ';TYPE:Support', etc.
  - Purge markers: ';FLUSH_START' .. ';FLUSH_END' / '; CP TOOLCHANGE END'
  - Tool changes: T0..T7 (8 Dual-ACE Pro physical bays). Unrecognized tool IDs (e.g. T8+)
    or G-code missing ';TYPE:' markers mark dialect_supported=False and metrics_valid=False
    so downstream verification/optimization fail closed rather than silently misattributing slots.
"""

from __future__ import annotations

import math
from pathlib import Path
import re

SUPPORTED_GCODE_DIALECT = "AnycubicSlicerNext / OrcaSlicer (G1 + ;TYPE: + M82/M83/G92 + T0..T7)"
FILAMENT_G_PER_MM = math.pi * (1.75 / 2.0) ** 2 * 1.24 / 1000.0
_EXCLUDED_TYPE_TOKENS = ("PRIME TOWER", "SUPPORT", "SKIRT", "BRIM", "WIPE", "FLUSH", "CUSTOM")
_MODEL_TYPE_TOKENS = ("WALL", "INFILL", "SURFACE", "GAP FILL", "BRIDGE")


def parse_gcode_model_extrusions(
    gcode_path: Path,
    x_bands_mm: list[tuple[float, float]] | None = None,
) -> dict[str, object]:
    """Parse model extrusions per physical tool (T0..T7) handling M82/M83/G92 and rejecting unsupported dialects."""
    tool_changes = 0
    active_tool: int | None = None
    unrecognized_tools: list[str] = []
    extrusion_mode: str = "UNSPECIFIED"  # Updated on M82 / M83
    seen_m82 = False
    seen_m83 = False
    current_e: float = 0.0
    z_current: float = 0.0

    saw_any_type_marker = False
    saw_any_extrusion_move = False
    in_prime_tower = False
    in_flush = False
    in_model_feature = False

    prime_tower_mm = 0.0
    model_extrusion_mm: dict[int, float] = {}
    model_z_layers: dict[int, set[float]] = {}
    band_hits: dict[str, dict[str, int]] = {}
    if x_bands_mm:
        for idx in range(len(x_bands_mm)):
            band_hits[f"band_{idx + 1}"] = {"T0_moves": 0, "T1_moves": 0}

    with gcode_path.open(encoding="utf-8", errors="replace") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue

            if s.startswith(";Z:") or s.startswith("; Z:"):
                try:
                    z_current = round(float(s.split(":", 1)[1].strip()), 3)
                except ValueError:
                    pass
                continue
            if s.startswith(";FLUSH_START") or s.startswith("; FLUSH_START"):
                in_flush = True
                continue
            if s.startswith(";FLUSH_END") or s.startswith("; FLUSH_END") or s.startswith("; CP TOOLCHANGE END"):
                in_flush = False
                continue
            if s.startswith(";TYPE:"):
                saw_any_type_marker = True
                tname = s.split(":", 1)[1].strip().upper()
                in_prime_tower = "PRIME TOWER" in tname
                excluded = any(k in tname for k in _EXCLUDED_TYPE_TOKENS)
                in_model_feature = (not excluded) and any(k in tname for k in _MODEL_TYPE_TOKENS)
                if "FLUSH" in tname:
                    in_flush = True
                continue
            if s.startswith(";"):
                continue

            # Strip inline comments before parsing machine commands
            cmd = s.split(";", 1)[0].strip()
            if not cmd:
                continue

            # Extrusion mode & reset commands
            if re.match(r"^M82(?:\s|$)", cmd, re.IGNORECASE):
                extrusion_mode = "M82"
                seen_m82 = True
                continue
            if re.match(r"^M83(?:\s|$)", cmd, re.IGNORECASE):
                extrusion_mode = "M83"
                seen_m83 = True
                continue
            m_g92 = re.match(r"^G92\b.*\bE([+-]?[0-9]*\.?[0-9]+)", cmd, re.IGNORECASE)
            if m_g92:
                current_e = float(m_g92.group(1))
                continue

            # Tool selection commands (detect both valid T0..T7 and out-of-range T8+/negative/malformed)
            m_tool = re.match(r"^T(-?\d+)(?:\s|$)", cmd, re.IGNORECASE)
            if m_tool:
                t_idx = int(m_tool.group(1))
                if 0 <= t_idx <= 7:
                    if active_tool is not None and t_idx != active_tool:
                        tool_changes += 1
                    active_tool = t_idx
                else:
                    unrecognized_tools.append(f"T{t_idx}")
                    active_tool = None
                continue
            m_tool_bad = re.match(r"^(T[^\s;]+)(?:\s|$)", cmd, re.IGNORECASE)
            if m_tool_bad:
                unrecognized_tools.append(m_tool_bad.group(1))
                active_tool = None
                continue

            if cmd.startswith(("G0 ", "G1 ")) and " E" in cmd:
                m_e = re.search(r"\bE([+-]?[0-9]*\.?[0-9]+)", cmd)
                if not m_e:
                    continue
                e_val = float(m_e.group(1))
                saw_any_extrusion_move = True
                if extrusion_mode == "M82":
                    delta_e = e_val - current_e
                    current_e = e_val
                else:
                    # Relative extrusion (explicit M83 or slicer default relative)
                    delta_e = e_val
                if delta_e <= 0.0:
                    continue
                if active_tool is None:
                    continue

                has_xy = (" X" in cmd) or (" Y" in cmd)
                if in_prime_tower and has_xy:
                    prime_tower_mm += delta_e
                elif not in_flush and in_model_feature and has_xy:
                    model_extrusion_mm[active_tool] = model_extrusion_mm.get(active_tool, 0.0) + delta_e
                    model_z_layers.setdefault(active_tool, set()).add(z_current)
                    if x_bands_mm and active_tool in (0, 1):
                        mx = re.search(r"\bX([+-]?[0-9]*\.?[0-9]+)", cmd)
                        if mx:
                            xv = float(mx.group(1))
                            for bidx, (bx0, bx1) in enumerate(x_bands_mm):
                                if bx0 <= xv <= bx1:
                                    band_hits[f"band_{bidx + 1}"][f"T{active_tool}_moves"] += 1
                                    break

    dialect_issues: list[str] = []
    dialect_status = "SUPPORTED"
    if unrecognized_tools:
        dialect_status = "UNSUPPORTED_TOOL"
        dialect_issues.append(f"Tool non riconosciuti fuori gamma ACE Pro T0..T7: {sorted(set(unrecognized_tools))}")
    if saw_any_extrusion_move and not saw_any_type_marker:
        dialect_status = "UNSUPPORTED_DIALECT"
        dialect_issues.append("G-code privo di marker ';TYPE:': impossibile separare estrusione modello da purge/supporti.")
    if seen_m82 and seen_m83:
        extrusion_mode_label = "MIXED_M82_M83"
    elif seen_m82:
        extrusion_mode_label = "M82_ABSOLUTE"
    elif seen_m83:
        extrusion_mode_label = "M83_RELATIVE"
    else:
        extrusion_mode_label = "IMPLICIT_RELATIVE"

    dialect_supported = len(dialect_issues) == 0
    metrics_valid = dialect_supported and (not saw_any_extrusion_move or len(model_extrusion_mm) > 0)

    per_tool = {}
    for t_idx in sorted(model_extrusion_mm):
        zs = sorted(model_z_layers.get(t_idx, set()))
        per_tool[f"T{t_idx}"] = {
            "net_model_extrusion_mm": round(model_extrusion_mm[t_idx], 2),
            "net_model_extrusion_g": round(model_extrusion_mm[t_idx] * FILAMENT_G_PER_MM, 2),
            "active_layers": len(zs),
            "z_min_mm": zs[0] if zs else None,
            "z_max_mm": zs[-1] if zs else None,
        }

    return {
        "supported_dialect": SUPPORTED_GCODE_DIALECT,
        "dialect_status": dialect_status,
        "dialect_supported": dialect_supported,
        "dialect_issues": dialect_issues,
        "metrics_valid": metrics_valid,
        "extrusion_mode": extrusion_mode_label,
        "saw_type_markers": saw_any_type_marker,
        "unrecognized_tools": sorted(set(unrecognized_tools)),
        "tool_changes": tool_changes,
        "prime_tower_mm": prime_tower_mm,
        "per_extruder_model_net": per_tool,
        "x_band_extrusion_hits": band_hits if x_bands_mm else None,
    }
