# Report Conservazione Agganci PS5 — Motore Non-Distruttivo (Fase 6)

## Riepilogo Cover_Opposta (Jason & Lucia)
- **Motore usato**: `nondestructive_engine` (`manifold3d` exact CSG boolean, zero ricostruzione heightfield)
- **Agganci/coste posteriori individuati e auditati**: **15**
- **Conservazione media volume nel Core strutturale**: **100.0%** (min: **99.999%**) — vs **2,7%** della Fase 5
- **Errore conservazione volume totale (Core + Decor vs CAD)**: `0.0%`
- **Compenetrazione massima Core-Materiali**: `0.25481 mm³`
- **Stato Cover_Disc**: Inferiore manifold OK (`True`), Superiore (`False` — `Raw CAD has non-manifold seams; voxel remesh or Blender bmesh cleanup available with tracked deviation`)

## Audit Singoli Agganci / Coste Posteriori (`Cover_Opposta`)

| ID | Volume Orig. | Ritenzione Core | Dev. Media | Dev. Max | Centroide (mm) | Ingombro BBox (mm) |
|---|---:|---:|---:|---:|---|---|
| Clip_01 | 649.785 mm³ | **100.0%** | 0.1443 mm | 0.82771 mm | [4.48, -1.67, 0.53] | [19.8, 255.2, 1.0] (Y) |
| Clip_02 | 288.821 mm³ | **100.0%** | 0.08035 mm | 1.02602 mm | [10.68, 71.44, 321.81] | [13.11, 10.42, 25.23] (Z) |
| Clip_03 | 286.586 mm³ | **100.0%** | 0.04582 mm | 0.99405 mm | [2.47, 92.01, 236.13] | [10.52, 9.28, 20.93] (Z) |
| Clip_04 | 257.217 mm³ | **100.0%** | 0.07431 mm | 0.94861 mm | [9.87, -57.29, 348.58] | [11.2, 9.34, 24.9] (Z) |
| Clip_05 | 154.425 mm³ | **100.0%** | 0.10064 mm | 1.21661 mm | [1.04, -106.39, 36.26] | [5.74, 6.76, 20.44] (Z) |
| Clip_06 | 137.212 mm³ | **100.0%** | 0.12074 mm | 1.24687 mm | [-0.55, -107.17, 189.84] | [5.72, 7.09, 20.19] (Z) |
| Clip_07 | 136.592 mm³ | **100.0%** | 0.13415 mm | 1.69349 mm | [1.71, 4.43, 37.49] | [5.56, 7.25, 19.75] (Z) |
| Clip_08 | 135.109 mm³ | **100.0%** | 0.09177 mm | 1.13137 mm | [-9.19, 107.81, 37.42] | [5.94, 6.87, 18.26] (Z) |
| Clip_09 | 125.336 mm³ | **100.0%** | 0.10817 mm | 1.34466 mm | [-3.94, 107.09, 142.13] | [5.66, 6.74, 17.95] (Z) |
| Clip_10 | 124.219 mm³ | **100.0%** | 0.13727 mm | 1.80152 mm | [5.07, -108.44, 324.56] | [5.02, 7.01, 19.22] (Z) |
| Clip_11 | 113.417 mm³ | **100.0%** | 0.09884 mm | 0.564 mm | [22.61, -17.7, 387.35] | [18.44, 251.91, 1.0] (Y) |
| Clip_12 | 97.005 mm³ | **100.0%** | 0.12166 mm | 0.65579 mm | [6.23, -130.5, 321.4] | [8.38, 1.0, 157.76] (Z) |
| Clip_13 | 89.818 mm³ | **99.999%** | 0.14833 mm | 1.7084 mm | [5.78, -49.92, 237.98] | [5.15, 7.23, 19.28] (Z) |
| Clip_14 | 68.658 mm³ | **100.0%** | 0.10265 mm | 0.66689 mm | [-8.03, 129.39, 49.7] | [7.33, 1.0, 115.22] (Z) |
| Clip_15 | 62.611 mm³ | **100.0%** | 0.15353 mm | 1.59877 mm | [4.43, 28.07, 195.88] | [5.48, 7.05, 8.94] (Z) |

## Moduli Rigenerati & Slicing AnycubicSlicerNext (`0.16 mm`)

| Modulo | Colori Attivi | Altezza Z | Slicer PASS | Tempo Stampa | Peso Totale |
|---|---:|---:|---|---:|---:|
| Opposta_M1_BotLeft | 8 | 14.75 mm | True | 17h 44m 20s | 146.44 g |
| Opposta_M2_BotRight | 8 | 18.98 mm | True | 22h 30m 6s | 168.25 g |
| Opposta_M3_TopLeft | 8 | 19.6 mm | True | 18h 15m 41s | 148.06 g |
| Opposta_M4_TopRight | 8 | 23.4 mm | True | 16h 58m 46s | 142.39 g |

## Campioni Stampabili Esportati
- `evidence/phase6_ps5_nondestructive/clip_sample_01.3mf`: Anycubic Slice OK = `True`, Tempo = `51m 57s`, Peso = `4.43 g`
- `evidence/phase6_ps5_nondestructive/seam_joint_sample.3mf`: `valid=None`
