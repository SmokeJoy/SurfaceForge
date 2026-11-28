# Ottimizzazione Cover_Disc & Benchmark Preset Qualità (Fase 6 — Priorità 4 & 5)

## 1. Benchmark Reale Preset (`FAST`, `BALANCED`, `ULTRA_DETAIL`) in `AnycubicSlicerNext`
Testato su coupon non-distruttivo `shell_with_clips` (120×80 mm con 4 clip posteriori integre):

| Preset | Layer | Infill | Filamenti Attivi | ΔE2000 Medio | SSIM | Tempo Reale Stampa | Peso | Cambi Colore |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| FAST | 0.16 mm | 15% | 8 | 12.53 | 0.646 | **10h 4m 38s** | 71.75 g | 270 |
| BALANCED | 0.12 mm | 25% | 8 | 7.91 | 0.767 | **13h 46m 43s** | 80.75 g | 371 |
| ULTRA_DETAIL | 0.08 mm | 25% | 8 | 6.62 | 0.782 | **22h 5m 1s** | 95.42 g | 610 |

## 2. Analisi e Ottimizzazione `Cover_Disc` (Gobba Lettore Disco `45.12 mm`)
- **Riparazione conservativa `Cover_Disc_Superiore`**: `Blender 5.0 Voxel Remesh (0.25mm) + Planar Dissolve (1 deg)` -> deviazione media `0.0243 mm`, p99 `0.1795 mm`.
- **Conservazione volume non-distruttivo**: errore `0.0%`, overlap `0.15599 mm³`.

| Strategia Modulo Disc | Filamenti | Altezza Z (mm) | Slicer PASS | Tempo Reale | Peso Totale |
|---|---:|---:|---|---|---:|
| Baseline_Uniform_M2 | 8 | 51.95 mm | True | **1d 14h 38m 45s** | 246.35 g |
| Asymmetric_Bulge_Isolate_M1 | 7 | 32.97 mm | True | **1d 2h 6m 44s** | 176.73 g |
| Asymmetric_Bulge_Isolate_M2 | 8 | 51.99 mm | True | **1d 11h 11m 0s** | 213.95 g |
