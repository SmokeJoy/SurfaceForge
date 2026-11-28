# STATUS — NoLimits3D SurfaceForge

**Versione corrente**: `0.2.0-alpha` (Core `0.7.0-p0` — **Phase 7 P0 + P7-R2 Hardened Gates**, branch `phase7/p0-geometry-gates`)
**Repository GitHub**: `SmokeJoy/SurfaceForge`
**Ambito revisione corrente**: **P7-R1 + P7-R2 (P0 punti 1–4 + 5 bloccanti PR #2)** completati e in attesa di nuova revisione supervisore; **P1 / SMART HYBRID resta backlog** (nessun merge automatico, nessuna stampa fisica avviata).

## Distinzione rigorosa delle evidenze
- **`SIMULATED`**: `pytest -v` (`58 passed` con `SURFACEFORGE_LOCAL_CAD_DIR` impostata / `57 passed, 1 skipped` in ambiente pubblico senza asset privati; inclusi **`26/26`** test P0/P7-R2 in `tests/test_phase7_p0_geometry_gates.py`), `7/7` fixture generaliste, audit locale anonimizzato `Cover_Opposta` (paint + split 6 moduli + riassemblaggio CAD + roundtrip `.3mf` per slot) e metriche ottiche ΔE2000/SSIM su prior letteratura.
- **`SLICER OFFLINE`**: validazione archivio & grafo `.3mf` in CI + slicing reale `AnycubicSlicerNext.exe` offline su Windows verificato su:
  - bay fisici ACE non contigui **`[1, 4, 7]`** (`loaded_bays=8`, `active_colors=3`, `wt=[207.5, 207.5]`, `51m 37s`, `14.77 g`, `10` cambi; G-code `T0/T3/T6` = `11.52, 0.00, 0.00, 1.90, 0.00, 0.00, 1.35, 0.00 g`);
  - batch multi-modulo `[1, 5]` (`2` moduli: `2h 7m 11s / 48.62 g` + `2h 5m 12s / 48.61 g`);
  - modulo 1 `Cover_Opposta` a 8 colori (`loaded_bays=8`, `active_colors=8`, `wt=[207.5, 207.5]`, `20h 47m 8s`, `139.61 g`, `583` cambi).
- **`PHYSICAL NOT RUN`**: calibrazione ottica su provini fisici (Coupon V1/V2), stampa fisica Kobra 3 e test dimensionale/montaggio su scocca PS5 **NON ESEGUITI**.
- **Blocker noti fuori ambito P0**: `Cover_Disc_Superiore_mm.obj` fallisce chiuso la conversione manifold diretta (`Error.NotManifold`, non riparabile conservativamente senza decimation/remesh dedicato), mentre `Cover_Disc_Inferiore_mm.obj` ripara con `dev_max=0.0035 mm`. Inoltre lo split di `Cover_Opposta` (`388.21 x 261.49 mm`) su piatto `<= 195 mm` taglia necessariamente il bordo Y a tutta larghezza (`255–263 mm`) se marcato indivisibile (`Check A` fail-closed `GeometryGateError`), mentre con le 13 clip discrete localizzate (`Check B`) conserva il `100.0%` di ogni clip in singolo modulo (`mechanical_joints_modeled=False`).

## Stato dei 8 Quality Gate

| Gate | Stato | Evidenza Verificata |
|---|---|---|
| **1. SOFTWARE PASS** | **PASS (`58/58` locale / `57+1 skip` pubblico)** | `pytest -v`: ciclo RED P7-R2 (`11 failed, 15 passed`) -> GREEN (`26/26` P0/P7-R2 + suite completa), più `audit_public_release.py --strict`. |
| **2. DECORATIVE GEOMETRY PASS** | **PASS (`SIMULATED` / `7/7` + roundtrip per-slot `.3mf`)** | Partizione exact-hexahedra `m3d.Mesh64`, bound per-slot `.8f` (`<= 0.01 mm³`), `7/7` fixture (`overlap <= 8.3e-14 mm³`), verifica grafo XML `<build>/<components>/<model_settings.config>` su file alterati. |
| **3. FUNCTIONAL GEOMETRY PASS** | **PASS (`SIMULATED` + split/reassembly locale anonimizzato)** | `Cover_Opposta` (`12940` celle, `min_res_wall=1.5791 mm`, `0` violazioni); split 6 moduli Kobra 3 (con 13 clip discrete localizzate `Check B`): `reassembly_passed=True`, `sym_diff=2.30e-4 mm³`, `overlap=3.56e-12 mm³`, ritenzione `100.0%`; `Check A` fail-closed su fasce indivisibili `> 195 mm`. `Cover_Disc_Superiore` bloccata (`NotManifold`). |
| **4. SLICER PASS** | **PASS (`SLICER OFFLINE` reale Windows + CI 3MF)** | Batch multi-modulo, slot ACE sparsi `[1, 4, 7]` (`8` bay caricati, `T0/T3/T6` reali in G-code) e `mod 1` `Cover_Opposta` (`wt=[207.5, 207.5]` con margine reale `10 mm` da `bed_exclude_area`). |
| **5. MACHINE COMPATIBILITY** | **CONDIZIONATO (NON CERTIFICATO)** | Profili Kobra 3 (`250x250`, bordo escluso `2.5 mm`, margine torre `10 mm`, Z max `260 mm`) e mappatura fisica ACE Pro verificati in `SIMULATED` / `SLICER OFFLINE`; **NON CERTIFICATO** senza stampa fisica e misure reali. |
| **6. OPTICAL CALIBRATION PASS** | **DA ESEGUIRE (`PHYSICAL NOT RUN`)** | Database ottico ancora `SIMULATED` da prior di letteratura. Coupon V1/V2 e `calibration/photo_extractor.py` pronti per misure fisiche reali (in coda a valle di P0/P1). |
| **7. PHYSICAL PRINT PASS** | **DA ESEGUIRE (`PHYSICAL NOT RUN`)** | Nessuna stampa fisica avviata né autorizzata. |
| **8. ASSEMBLY PASS** | **DA ESEGUIRE (`PHYSICAL NOT RUN`)** | Test di montaggio reale su scocca PS5 non eseguito; giunzioni meccaniche inter-modulo non modellate (`mechanical_joints_modeled=False`). |
