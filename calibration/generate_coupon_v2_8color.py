"""Generate Coupon V2 (8-filament optical combinations calibration plate + optics DB).

Builds a flat-bottomed ~148 x 110 mm 8-filament coupon with:
- Row 0..7: critical 2-filament optical transitions at thicknesses [0.08, 0.16, 0.24, 0.40, 0.64 mm]
- Bottom reference row: 8 pure solid filament anchors (1..8)
Exports clean watertight 3MF, CSV template, Italian calibration guide, and structured
filament_optics_db.json strictly distinguishing simulated vs measured entries.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine.export.threemf import MaterialSpec, export_multimaterial_3mf, validate_3mf_archive
from engine.optics.multifilament import default_vice_city_8_palette

OUT_DIR = ROOT / "calibration" / "coupon_v2"

# Critical 8-filament transitions for GTA VI / Vice City & portraits: (base_idx, top_idx)
CRITICAL_PAIRS: list[tuple[int, int]] = [
    (0, 1),  # Black -> White (grayscale portraits & headlights)
    (0, 4),  # Black -> Pink (warm dusk midtones)
    (0, 5),  # Black -> Orange (sunset depth)
    (0, 6),  # Black -> Yellow (highlights)
    (0, 7),  # Black -> Turquoise (Vice City neon & ocean)
    (2, 3),  # Purple -> Fuchsia (sky gradient)
    (3, 4),  # Fuchsia -> Pink (sunset fade)
    (5, 6),  # Orange -> Yellow (solar disc gradient)
]
TOP_THICKNESS_MM: list[float] = [0.08, 0.16, 0.24, 0.40, 0.64]


def _make_box(x0: float, x1: float, y0: float, y1: float, z0: float, z1: float) -> trimesh.Trimesh:
    ext = (float(x1 - x0), float(y1 - y0), float(z1 - z0))
    cen = (0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1))
    m = trimesh.creation.box(extents=ext)
    m.apply_translation(cen)
    return m


def generate_coupon_v2(out_dir: Path = OUT_DIR) -> dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    palette = default_vice_city_8_palette()

    plate_w = 148.0
    plate_h = 116.0
    base_z = 1.60  # structural opaque plate bottom (Z=0..1.6 mm)
    total_z = 2.40  # flush top surface at Z=2.40 mm everywhere

    parts_by_slot: dict[int, list[trimesh.Trimesh]] = {i: [] for i in range(len(palette))}
    # Full bottom tray in slot 0 (PLA Black structural backing, Z=0..1.0 mm)
    parts_by_slot[0].append(_make_box(0.0, plate_w, 0.0, plate_h, 0.0, 1.00))

    csv_rows: list[list[object]] = []
    patch_w = 16.0
    patch_h = 9.0
    gap_x = 3.0
    gap_y = 2.6
    margin_x = 8.0
    margin_y = 6.0

    # 8 rows of critical pairs x 5 thicknesses (0.08..0.64 mm) -> right columns
    # First column (x = margin_x .. margin_x + patch_w): pure solid anchor of base_idx or slot i
    for r_idx, (b_idx, t_idx) in enumerate(CRITICAL_PAIRS):
        y0 = margin_y + r_idx * (patch_h + gap_y)
        y1 = y0 + patch_h

        # Pure solid slot reference patch on left column (slot r_idx)
        x_anc0 = margin_x
        x_anc1 = x_anc0 + patch_w
        parts_by_slot[r_idx].append(_make_box(x_anc0, x_anc1, y0, y1, 1.00, total_z))
        csv_rows.append([
            f"PURE_S{r_idx+1}",
            r_idx + 1,
            r_idx + 1,
            palette[r_idx].name,
            palette[r_idx].name,
            0.0,
            "", "", "", "",
            "Pure solid reference filament patch",
        ])

        # 5 optical transition patches: Z=1.00..2.40 split into base (1.00..z_int) + top (z_int..2.40)
        for c_idx, t_mm in enumerate(TOP_THICKNESS_MM):
            x0 = margin_x + (c_idx + 1) * (patch_w + gap_x)
            x1 = x0 + patch_w
            z_int = round(total_z - t_mm, 4)
            parts_by_slot[b_idx].append(_make_box(x0, x1, y0, y1, 1.00, z_int))
            parts_by_slot[t_idx].append(_make_box(x0, x1, y0, y1, z_int, total_z))
            csv_rows.append([
                f"R{r_idx+1}_C{c_idx+1}",
                b_idx + 1,
                t_idx + 1,
                palette[b_idx].name,
                palette[t_idx].name,
                t_mm,
                "", "", "", "",
                f"{palette[b_idx].name} substrate + {t_mm:.2f} mm {palette[t_idx].name}",
            ])

    # Export consolidated meshes per slot (at most 8 parts!)
    parts: list[tuple[str, trimesh.Trimesh, MaterialSpec]] = []
    for s_idx, box_list in parts_by_slot.items():
        if not box_list:
            continue
        merged = trimesh.util.concatenate(box_list) if len(box_list) > 1 else box_list[0]
        fil = palette[s_idx]
        parts.append((
            f"Slot{s_idx+1}_{fil.name.replace(' ', '_')}",
            merged,
            MaterialSpec(name=fil.name, rgb=fil.rgb, extruder=s_idx + 1),
        ))

    out_3mf = out_dir / "coupon_v2_8color.3mf"
    export_multimaterial_3mf(parts, out_3mf)
    val = validate_3mf_archive(out_3mf)

    csv_path = out_dir / "measurement_v2_template.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([
            "patch_id", "base_slot", "top_slot", "base_name", "top_name",
            "modeled_top_mm", "measured_L_star", "measured_a_star", "measured_b_star", "measured_hex", "notes",
        ])
        w.writerows(csv_rows)

    db_path = out_dir / "filament_optics_db.json"
    db_payload = {
        "schema_version": "1.0",
        "calibration_status": "simulated",
        "warning": "Tutti i valori TD/K/S correnti sono SIMULATI (literature priors). Aggiornare a 'measured' solo dopo misure fisiche reali su Coupon V1/V2.",
        "filaments": [
            {
                "id": f"slot_{i+1}_{f.name.lower().replace(' ', '_')}",
                "slot_default": i + 1,
                "brand": "Generic/Unmeasured",
                "material": "PLA",
                "color_name": f.name,
                "srgb_255": list(f.rgb),
                "beer_lambert_td_mm": f.td_mm,
                "calibration_source": "simulated",
                "holdout_rmse_de76": None,
                "measured_date": None,
            }
            for i, f in enumerate(palette)
        ],
    }
    db_path.write_text(json.dumps(db_payload, indent=2), encoding="utf-8")

    proc_md = f"""# Procedura di Calibrazione Fisica 8 Colori — Coupon V2 (`{plate_w:.0f} × {plate_h:.0f} mm`)

> [!IMPORTANT]
> Tutti i parametri in `filament_optics_db.json` sono attualmente contrassegnati come `"simulated"`.
> **NON** dichiarare la calibrazione ottica completata finché `coupon_v2_8color.3mf` non viene stampato, misurato e validato con hold-out.

## 1. Preparazione & Stampa (`coupon_v2_8color.3mf`)
1. Dimensioni: `{plate_w:.0f} × {plate_h:.0f} × {total_z:.2f} mm` (compatibile con Anycubic Kobra 3 + 2x ACE Pro).
2. Caricare i filamenti negli slot `1..8` secondo la tabella `filament_optics_db.json`:
   - Slot 1: PLA Black, Slot 2: PLA White, Slot 3: PLA Purple, Slot 4: PLA Fuchsia
   - Slot 5: PLA Pink, Slot 6: PLA Orange, Slot 7: PLA Yellow, Slot 8: PLA Turquoise
3. Impostazioni consigliate: Ugello `0.4 mm`, layer **`0.08 mm`** (per risolvere esattamente `0.08, 0.16, 0.24, 0.40, 0.64 mm`), Infill **`100%`**, Supporti **OFF** (base piana `Z=0`).
4. **Avviare la stampa fisica solo previa autorizzazione esplicita dell'utente.**

## 2. Campionamento & Hold-Out Validation
1. Fotografare/scansionare le `48` patch (`8` ancoraggi solidi + `40` transizioni `8×5`) a illuminazione diffusa 45° ed esposizione manuale bloccata.
2. Compilare `measurement_v2_template.csv` con i valori reali `measured_L_star, measured_a_star, measured_b_star` (o `measured_hex`).
3. Eseguire il fitting con validazione hold-out automatica:
```powershell
uv run python calibration/fit_optical_params.py calibration/coupon_v2/measurement_v2_template.csv --holdout -o calibration/coupon_v2/fitted_v2_optics.json
```
"""
    (out_dir / "CALIBRATION_V2_PROCEDURE.md").write_text(proc_md, encoding="utf-8")

    return {
        "threemf_path": str(out_3mf),
        "patch_count": len(csv_rows),
        "part_count": len(parts),
        "validation": val,
        "db_path": str(db_path),
    }


if __name__ == "__main__":
    print(json.dumps(generate_coupon_v2(), indent=2))
