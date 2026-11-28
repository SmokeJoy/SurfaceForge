# SurfaceForge Fase 4 — Audit Slicing 8 Colori (AnycubicSlicerNext vs OrcaSlicer)

Data: 2026-11-27

## 1. Root Cause & Risoluzione Crash `AnycubicSlicerNext 2.0.0.3` (`-1073741819`)

La bisezione sistematica su geometrie multi-parte 3MF reali ha isolato la causa esatta dell'Access Violation (`-1073741819`):
- **Causa**: il profilo standard Kobra 3 definisce array di dimensione <= 4 (`extruder_colour`, `extruder_offset`, `nozzle_diameter`, `retract_length`, `retraction_distances_when_cut`) e `flush_volumes_matrix` (`16` elementi) / `flush_volumes_vector` (`8` elementi). Quando una mesh assegna `extruder >= 5` in `Metadata/model_settings.config`, il binario CLI di `AnycubicSlicerNext 2.0.0.3` tenta di accedere oltre il limite degli array (`N > 4`) e crasha (`-1073741819`).
- **Soluzione verificata**: ridimensionando gli array `machine` e `process` alla dimensione effettiva `N=8` (`64` per `flush_volumes_matrix`, `16` per `flush_volumes_vector`, `8` per gli array per-estrusore), **`AnycubicSlicerNext 2.0.0.3` esegue lo slicing nativo a 8 colori con `exit_code = 0` e tutti gli 8 tool `T0..T7` attivi** anche sul provino curvo reale PS5 `vice_city_8color.3mf`!

| Caso di Test | N Filamenti | Prime Tower | Supporto | Exit Code | Esito | Tool nel G-code |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| `sep_cubes_N2_pt1` | 2 | 1 | 0 | 0 | PASS | T0,T1 |
| `sep_cubes_N4_pt1` | 4 | 1 | 0 | 0 | PASS | T0,T1,T2,T3 |
| `sep_cubes_N5_pt1` | 5 | 1 | 0 | -1073741819 | FAIL | - |
| `sep_cubes_N6_pt1` | 6 | 1 | 0 | -1073741819 | FAIL | - |
| `sep_cubes_N7_pt1` | 7 | 1 | 0 | -1073741819 | FAIL | - |
| `sep_cubes_N8_pt1` | 8 | 1 | 0 | -1073741819 | FAIL | - |
| `sep_cubes_N8_pt0` | 8 | 0 | 0 | -1073741819 | FAIL | - |
| `sep_cubes_N8_pt1_matrix` | 8 | 1 | 0 | 0 | PASS | T0,T1,T2,T3,T4,T5,T6,T7 |
| `touch_cubes_N2_pt1` | 2 | 1 | 0 | 0 | PASS | T0,T1 |
| `touch_cubes_N4_pt1` | 4 | 1 | 0 | 0 | PASS | T0,T1,T2,T3 |
| `touch_cubes_N5_pt1` | 5 | 1 | 0 | -1073741819 | FAIL | - |
| `touch_cubes_N8_pt1` | 8 | 1 | 0 | -1073741819 | FAIL | - |
| `vice_city_pt1_sup1_arr1` | 8 | 1 | 1 | -1073741819 | FAIL | - |
| `vice_city_pt1_sup1_arr1_matrix` | 8 | 1 | 1 | 0 | PASS | T0,T1,T2,T3,T4,T5,T6,T7 |
| `vice_city_pt0_sup1_arr1_matrix` | 8 | 0 | 1 | 0 | PASS | T0,T1,T2,T3,T4,T5,T6,T7 |
| `touch_cubes_N8_pt1_matrix` | 8 | 1 | 0 | 0 | PASS | T0,T1,T2,T3,T4,T5,T6,T7 |

## 2. Confronto Offline G-code Nativo Anycubic (8 colori) vs OrcaSlicer (8 colori, `bed_exclude_area` integro)

| Parametro / Verifica | AnycubicSlicerNext 2.0.0.3 (8 colori, con array fix) | OrcaSlicer (`bed_exclude_area` integro) |
| --- | --- | --- |
| Esito CLI | `True` | `True` |
| Tools attivi | `['T0', 'T1', 'T2', 'T3', 'T4', 'T5', 'T6', 'T7']` (`135` cambi) | `['T0', 'T1', 'T2', 'T3', 'T4', 'T5', 'T6', 'T7']` (`136` cambi) |
| Start G-code Kobra 3 (`G9111` + `M900`) | `G9111=True`, `M900=True` | `G9111=True`, `M900=True` |
| Sequenza cambio filamento ACE Pro (`; FLUSH_START`, cutter `X278`, `M400 P...`) | **`FLUSH=True`, `X278=True`** | **`FLUSH=False`, `X278=False`** |
| Estrusione relativa (`M83`) & reset (`G92 E0`) | `M83=True`, `G92=1` | `M83=True`, `G92=171` |
| Letto / Temperatura | `Textured PEI Plate` (`[60.0] C`) | `Cool Plate` (`[35.0] C`) |
| Rispetto bordo escluso `2.5 mm` (`[2.5, 252.5]^2`) | `{'x_min': 64.16, 'x_max': 190.81, 'y_min': 59.55, 'y_max': 225.73, 'within_2mm_border': True, 'within_2_5mm_anycubic_border': True}` | `{'x_min': 35.5, 'x_max': 176.99, 'y_min': 35.5, 'y_max': 201.5, 'within_2mm_border': True, 'within_2_5mm_anycubic_border': True}` |

Nota su riferimento Anycubic 4 colori (`native_anycubic_ref`): `['T0', 'T1', 'T2', 'T3']`, `y_max=254.98 mm` quando si lascia posizionare la wipe tower automatica senza margini di piatto; con la cover/patch centrata e prime tower interna, `AnycubicSlicerNext` rispetta il margine `2.5 mm` (`within_2_5mm_anycubic_border=True`).

## 3. Verdetto Separato dei Gate

- **SLICER PASS (AnycubicSlicerNext 8 colori)**: **PASS** (`T0..T7` verificati su `vice_city_8color.3mf` e su mesh multi-parte adiacenti/separate).
- **SLICER PASS (OrcaSlicer 8 colori con `bed_exclude_area` integro)**: **PASS** (centrando la build transform a `(127.5, 127.5)` senza mai svuotare `bed_exclude_area`).
- **MACHINE COMPATIBILITY (Kobra 3 + 2x ACE Pro)**:
  - **AnycubicSlicerNext (con fix array 8x8)**: **COMPATIBILE** offline su G-code (emette `G9111`, `M900`, `; FLUSH_START`, movimenti taglierina `X271.5/X278` e attese ACE Pro `M400 P...`).
  - **OrcaSlicer profilo stock Kobra 3**: **PARZIALE / NON RACCOMANDATO SENZA PORTING `change_filament_gcode`** — il profilo stock ha `change_filament_gcode = ""` e non genera i movimenti di scarico/taglio ACE Pro né `Textured PEI Plate` a 60 °C di default.
- **PHYSICAL PRINT PASS**: **NON ESEGUITO** (nessuna stampa fisica avviata).
