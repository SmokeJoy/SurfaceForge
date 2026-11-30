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
*(Tutti i tempi e consumi Fasi 1–6 derivano da G-code generati offline da AnycubicSlicerNext; le metriche ottiche sono simulate fino alla calibrazione fisica.)*

---

## 6. Fase 7 P1 — **SMART HYBRID vs Baseline P0** (`shell_with_clips_fixture.stl`, `0.12 mm`, `0.4 mm`, ROI centrale `[0.25..0.75]^2`)

Confronto eseguito su geometria, artwork, palette (8 colori), orientamento (`+Z`), ugello (`0.4 mm`), layer (`0.12 mm`) e profilo Kobra 3 identici (`evidence/phase7_p1_smart_hybrid/p1_pareto_benchmark.json`, anteprime visive in `evidence/phase7_p1_smart_hybrid/06_visual_comparison_sheet.png`).
Le sezioni sono calcolate via `Manifold.slice(z_k)` (incluso ultimo layer parziale) sui solidi post-clamp (`analyze_layer_cross_sections`), le metriche ottiche sono ricostruite dai solidi CAD finali (`reconstruct_post_clamp_optics` con stop su air-gap/cavità, **`SIMULATED`** da prior letteratura), e tempi/cambi/scarti reali derivano da **`AnycubicSlicerNext.exe` (`ESTIMATED_SLICER_OFFLINE`, tutti i 4 profili verificati con `dialect_status=SUPPORTED` & `slot_verification_passed=True`, zero invio in macchina, nessuna stampa fisica)**.

| Profilo | Pareto (Est. / Val. Offline) | Guard ΔGlob <= 4.5 | ROI ΔE2000 (post-clamp) | Globale ΔE2000 (post-clamp) | Swap St. (`Manifold.slice`) | Cambi Reali Slicer | Tempo Stimato Slicer | Scarto Slicer (g) |
|---|---|---|---:|---:|---:|---:|---|---:|
| **`P0_BASELINE`** (`hybrid`) | Non-Dom / Non-Dom | Base | 5.5226 | **6.5000** | 396 | 389 | 13h 51m 09s | 182.80 |
| **`SMART_QUALITY` (Raccomandato)** | **Non-Dom / Non-Dom** | **PASS (`+1.92`)** | **5.5092** (`-0.0134`) | **8.4212** | 225 (`-171`) | **222 (`-167` / `-42.9%`)** | **10h 14m 26s (`-3h 36m`)** | **119.53 (`-34.6%`)** |
| **`SMART_BALANCED`** | Non-Dom / Non-Dom | Opt-in (`+6.51`) | 5.4815 (`-0.0411`) | 13.0071 | 186 (`-210`) | 182 (`-207` / `-53.2%`) | 9h 19m 33s (`-4h 31m`) | 104.35 (`-42.9%`) |
| **`SMART_FAST`** | Non-Dom / Non-Dom | Opt-in (`+14.11`) | 5.5214 (`-0.0012`) | 20.6137 | 144 (`-252`) | 141 (`-248` / `-63.8%`) | 8h 27m 47s (`-5h 23m`) | 88.80 (`-51.4%`) |

- **Profilo raccomandato di default**: **`SMART_QUALITY`** (riduce del **42.9%** i cambi colore e di **3h 36m** il tempo stimato slicer preservando integralmente la ROI `ΔE2000 = 5.51` e contenendo la deriva globale a `+1.92`). `SMART_BALANCED` e `SMART_FAST` restano selezionabili in modalità opt-in con avviso esplicito `HIGH_BACKGROUND_DEGRADATION_OPT_IN`.
- **Distinzione storica**: i numeri di questa sezione P1 (`P0_BASELINE` / `SMART_*`) rappresentano la nuova baseline post-clamp P0/P1 e non vanno confrontati 1:1 senza contesto con i prototipi pre-P0 delle sezioni 1–5.
