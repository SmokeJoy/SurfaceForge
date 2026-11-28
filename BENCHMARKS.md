# BENCHMARKS — NoLimits3D SurfaceForge (Fasi 1–6)

## 1. Benchmark Kernel Booleani (`shell_with_clips`)
| Approccio | Tempo (s) | Watertight | Errore Vol. | Overlap (mm³) | Ritenzione Clip |
|---|---:|---|---:|---:|---:|
| **A1 `manifold3d 3.5.5` (scelto)** | **4.81** | True | **0.0%** | 0.030 | **100.0%** |
| A2 Blender 5.0 Exact Boolean | 4.53 | True | 0.0% | 0.000 | 100.0% |
| B 3D Face Separation | 0.002 | False | — | Compresa | 100.0% |
| C Local Shell + Rear Union | 0.023 | True | 36.6% | — | 100.0% |

## 2. Benchmark 7 Fixture Generaliste (`nondestructive_engine`)
- `7/7` fixture **PASS** (`flat_plate`, `cylinder`, `wavy_panel`, `shell_with_clips`, `plate_with_holes`, `concave_dish`, `undercut_bracket`): tutte `watertight=True`, `volume_conservation_error_pct = 0.0%`, `protected_retention = 1.0`.

## 3. Audit Agganci `Cover_Opposta` (Motore Non-Distruttivo)
- **Agganci/coste posteriori**: `15/15` auditati individualmente → ritenzione media **`100.0%`**, minima **`99.999%`** (vs `2.7%` heightfield Fase 5).
- **Slicing AnycubicSlicerNext (`0.16 mm`)**:
  - `Opposta_M1_BotLeft` (`14.75 mm`, 8 colori): `17h 44m 20s`, `146.44 g` — PASS
  - `Opposta_M2_BotRight` (`18.98 mm`, 8 colori): `22h 30m 6s`, `168.25 g` — PASS
  - `Opposta_M3_TopLeft` (`19.60 mm`, 8 colori): `18h 15m 41s`, `148.06 g` — PASS
  - `Opposta_M4_TopRight` (`23.40 mm`, 8 colori): `16h 58m 46s`, `142.39 g` — PASS
  - `clip_sample_01.3mf` (campione test aggancio): `51m 57s`, `4.43 g` — PASS

## 4. Benchmark Preset Qualità (`shell_with_clips` in AnycubicSlicerNext)
| Preset | Layer | Infill | ΔE2000 (sim.) | SSIM | Tempo Reale Stampa | Peso | Cambi Colore |
|---|---:|---:|---:|---:|---|---:|---:|
| `FAST` | 0.16 mm | 15% | 12.53 | 0.646 | **10h 4m 38s** | 71.75 g | 270 |
| `BALANCED` | 0.12 mm | 25% | 7.91 | 0.767 | **13h 46m 43s** | 80.75 g | 371 |
| `ULTRA_DETAIL` | 0.08 mm | 25% | 6.62 | 0.782 | **22h 5m 1s** | 95.42 g | 610 |

## 5. Ottimizzazione `Cover_Disc` (`Asymmetric_Bulge_Isolate`, `0.16 mm`, `15%`)
- `Baseline_Uniform_M2` (`51.95 mm`, 8 colori): `1d 14h 38m 45s`, `246.35 g` — PASS
- `Asymmetric_Bulge_Isolate_M1` (`32.97 mm`, 7 colori): `1d 2h 6m 44s`, `176.73 g` — PASS
- `Asymmetric_Bulge_Isolate_M2` (`51.99 mm`, 8 colori): `1d 11h 11m 0s`, `213.95 g` — PASS
*(Tutti i tempi e consumi derivano da G-code generati offline da AnycubicSlicerNext; le metriche ottiche sono simulate fino alla calibrazione fisica.)*
