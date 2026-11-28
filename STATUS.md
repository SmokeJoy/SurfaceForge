# STATUS — NoLimits3D SurfaceForge

**Versione corrente**: `0.2.0-alpha` (Core `0.7.0-p0` — **Phase 7 P0: P7-R1 + P7-R2 + P7-R3 Hardened Gates**, branch `phase7/p0-geometry-gates`)
**Repository GitHub**: `SmokeJoy/SurfaceForge`
**Ambito revisione corrente**: **Chiusura P0 (P7-R1 + P7-R2 + P7-R3)** in attesa di riesame per merge PR #2; **P1 / SMART HYBRID** in preparazione progettuale parallela su Issue #1 (nessun codice P1 sul branch P0, nessun merge automatico, nessuna stampa fisica avviata).

## Distinzione rigorosa: Gate Generic Engine (P0) vs Gate Specifico Progetto PS5
1. **Gate Generic Engine (P0)**:
   - `pytest -v` pubblico (senza asset privati): **`61 passed, 1 skipped`** (`30/30` test avversari P0/P7-R2/P7-R3 in `tests/test_phase7_p0_geometry_gates.py`).
   - Fixture geometriche non-distruttive: **`7/7` PASS** (`watertight=True`, `overlap <= 8.3e-14 mm³`, `prot_ret=1.0`).
   - Sicurezza/licenze (`scripts/audit_public_release.py --strict`): **PASS**.
   - Batch `OfflineSlicerWorker` + GUI: somma reale tempi stimati in secondi (`total_time_seconds`, `UNKNOWN` su header mancanti, esplicitamente distinto da tempi misurati fisicamente), blocco coercizione lossy slot e mismatch post-export, verifica slot effettivi dai soli movimenti di estrusione modello G-code (`verify_gcode_model_slots`, esclusi purge/supporti/prime tower), cancel cooperativo controllato anche al termine dell'ultimo modulo, separazione `verified_session_export` vs `external_diagnostic_3mf`.
2. **Gate Specifico Progetto PS5 (`SURFACEFORGE_LOCAL_CAD_DIR`, read-only locale)**:
   - **`Cover_Opposta` — `FULL PROTECTED SPLIT BLOCKED`**: Check A (`15/15` + `seam_box` + bordi `255–263 mm`) rigettato fail-closed (`GeometryGateError`), perché non esiste alcun piano di taglio su piatto `<= 195 mm` che eviti le fasce perimetrali a tutta larghezza.
   - **`Cover_Opposta` — Check B `PARZIALE SPERIMENTALE`**: copre **solo 13 clip posteriori discrete** (`span_y < 100 mm`, escludendo le 2 regioni perimetrali + `seam_box`; **NON è un `15/15` PASS globale**), `mechanical_joints`: **`NOT MODELED`**, e solo **`1/6` moduli** (`mod 1`) è stato verificato finora nello slicer offline.
   - **`Cover_Disc_Superiore`: `BLOCKED (Error.NotManifold)`** (`Cover_Disc_Inferiore` ripara con `dev_max=0.0035 mm`, ma la metà superiore è non-manifold).

## Distinzione evidenze (`SIMULATED` vs `SLICER OFFLINE` vs `PHYSICAL NOT RUN`)
- **`SIMULATED`**: tutta la suite automatica `pytest -v`, `7/7` fixture generaliste, riassemblaggio CAD-frame, roundtrip `.3mf` per slot, e metriche ottiche ΔE2000/SSIM su prior letteratura.
- **`SLICER OFFLINE`**: validazione archivio & grafo `.3mf` in CI + slicing reale `AnycubicSlicerNext.exe` offline su Windows verificato su:
  - bay fisici ACE non contigui **`[1, 4, 7]`** (`loaded_bays=8`, `active_colors=3`, `wt=[207.5, 207.5]`, stimato `51m 37s`, `14.77 g`, `10` cambi; G-code `T0/T3/T6` = `11.52, 0.00, 0.00, 1.90, 0.00, 0.00, 1.35, 0.00 g`);
  - batch multi-modulo `[1, 5]` (`2` moduli, somma stimata `4h 12m 23s` = `2h 7m 11s + 2h 5m 12s`, `97.23 g` totali);
  - `mod 1` (`1/6`) di `Cover_Opposta` a 8 colori (`loaded_bays=8`, `active_colors=8`, `wt=[207.5, 207.5]`, stimato `20h 47m 8s`, `139.61 g`, `583` cambi).
- **`PHYSICAL NOT RUN`**: calibrazione ottica su provini fisici (Coupon V1/V2), stampa fisica Kobra 3 e test dimensionale/montaggio su scocca PS5 **NON ESEGUITI**.

## Stato degli 8 Quality Gate

| Gate | Stato | Evidenza Verificata |
|---|---|---|
| **1. SOFTWARE PASS** | **PASS (`61+1 skip` pubblico)** | `pytest -v` (`30/30` P0/P7-R2/P7-R3), GUI headless, cancel cooperativo, somma tempi batch / `UNKNOWN`, `audit_public_release.py --strict`. |
| **2. DECORATIVE GEOMETRY PASS** | **PASS (`SIMULATED` / `7/7` + roundtrip per-slot `.3mf`)** | Partizione exact-hexahedra `m3d.Mesh64`, bound per-slot `.8f` (`<= 0.01 mm³`), `7/7` fixture (`overlap <= 8.3e-14 mm³`). |
| **3. FUNCTIONAL GEOMETRY PASS** | **PASS (Generic) / PARZIALE & BLOCKED (PS5)** | Generic engine + split: PASS. PS5: `Cover_Opposta FULL PROTECTED SPLIT BLOCKED` (Check B `13/13` `PARZIALE SPERIMENTALE`, `mechanical_joints NOT MODELED`); `Cover_Disc_Superiore BLOCKED (NotManifold)`. |
| **4. SLICER PASS** | **PASS (`SLICER OFFLINE` locale Windows + verifica slot G-code modello)** | `AnycubicSlicerNext.exe` reale su `[1, 4, 7]`, batch `2/2` moduli `[1, 5]`, e `1/6` moduli `Cover_Opposta`; controllo `verify_gcode_model_slots` su estrusione modello reale. |
| **5. MACHINE COMPATIBILITY** | **CONDIZIONATO (NON CERTIFICATO)** | Profili Kobra 3 (`250x250`, bordo escluso `2.5 mm`, margine torre `10 mm`, Z max `260 mm`), bay ACE Pro e verifica G-code offline; **NON CERTIFICATO** senza stampa fisica né invio G-code reale. |
| **6. OPTICAL CALIBRATION PASS** | **DA ESEGUIRE (`PHYSICAL NOT RUN`)** | Database ottico ancora `SIMULATED` da prior di letteratura. Coupon V1/V2 e `calibration/photo_extractor.py` pronti per misure fisiche reali (P1/post-P0). |
| **7. PHYSICAL PRINT PASS** | **DA ESEGUIRE (`PHYSICAL NOT RUN`)** | Nessuna stampa fisica avviata né autorizzata. |
| **8. ASSEMBLY PASS** | **DA ESEGUIRE (`PHYSICAL NOT RUN`)** | Test di montaggio reale su scocca PS5 non eseguito; giunzioni meccaniche inter-modulo `NOT MODELED`. |
