# STATUS — NoLimits3D SurfaceForge

**Versione corrente**: `0.2.0-alpha` (Core `0.7.0-p0` — **Phase 7 P0 Hardened Gates**, branch `phase7/p0-geometry-gates`)
**Repository GitHub**: `SmokeJoy/SurfaceForge`
**Ambito revisione corrente**: **P7-R1 P0 (punti 1–4)** completato e in attesa di revisione supervisore; **P1 (punti 5–8) resta backlog** (nessun merge automatico, nessuna stampa fisica avviata).

## Distinzione rigorosa delle evidenze
- **`SIMULATED`**: `pytest -v` (`46 passed, 1 skipped`, di cui `15/15` test P0 in `tests/test_phase7_p0_geometry_gates.py`), `7/7` fixture generaliste, audit locale anonimizzato `Cover_Opposta` (`12940/12940` celle, `0` violazioni di parete residua, roundtrip `.3mf` esatto `float64`) e metriche ottiche ΔE2000/SSIM su prior letteratura.
- **`SLICER OFFLINE`**: validazione archivio `.3mf` multiparte in CI; slicing reale AnycubicSlicerNext (`0.16 mm` Dual-ACE 8 slot) solo su esecuzioni locali offline precedenti (non ri-eseguito su tutte le fixture P0).
- **`PHYSICAL NOT RUN`**: calibrazione ottica su provini fisici (Coupon V1/V2), stampa fisica Kobra 3 e test dimensionale/montaggio su scocca PS5 **NON ESEGUITI**.

## Stato dei 8 Quality Gate

| Gate | Stato | Evidenza Verificata |
|---|---|---|
| **1. SOFTWARE PASS** | **PASS (`46 passed, 1 skipped`)** | `pytest -v` (`46/46` attivi + `1` skip condizionale asset privati PS5): include `15/15` test fail-closed P0 (`tests/test_phase7_p0_geometry_gates.py`) verificati con ciclo RED (`14 failed, 1 passed`) → GREEN (`46 passed, 1 skipped`), più audit sicurezza/licenze `--strict`. |
| **2. DECORATIVE GEOMETRY PASS** | **PASS (`SIMULATED` / `7/7` + roundtrip `.3mf`)** | Partizione disgiunta exact-hexahedra a 4 sottogriglie (`m3d.Mesh64` `float64`/`uint64`): `7/7` fixture generaliste watertight (`0.0%` err. vol., `1.5e-16..8.3e-14 mm³` overlap); GUI E2E su `shell_with_clips_fixture.stl`; verifica roundtrip `.3mf` contro CAD (`<= 1e-3 mm³` overlap, `<= 1e-2 mm³` diff. simm. in-memory). |
| **3. FUNCTIONAL GEOMETRY PASS** | **PASS (`SIMULATED` + audit locale anonimizzato)** | Audit P0 anonimizzato su `Cover_Opposta` (`nx=120, ny=120`, `min_structural_wall_mm=1.60`): `gate_passed=True`, `symmetric_diff_mm3=6.55e-12`, overlap max `6.82e-14 mm³`, `15/15` clip posteriori (`99.9996–100.0006%`), `12940/12940` celle con parete residua `min=1.5791 mm >= 1.550 mm` (`0` violazioni) e roundtrip `.3mf` (`1.46e-13 mm³` overlap). |
| **4. SLICER PASS** | **PASS (`SLICER OFFLINE` / CI 3MF)** | GitHub Actions verifica struttura `.3mf` & integrità; auto-splitter Studio (`split_nondestructive_assembly_to_bed`) collegato a `evaluate_plate_fit` + `KOBRA3_MAX_Z_MM=260` + mapping fisico slot ACE Pro (`[1,4,7]`) e verifica roundtrip per modulo. |
| **5. MACHINE COMPATIBILITY** | **CONDIZIONATO (NON CERTIFICATO)** | Profili Kobra 3 (`250x250`, bordo escluso `2.5 mm`, Z max `260 mm`) e mappatura fisica ACE Pro rispettati in `SIMULATED` / `SLICER OFFLINE`; **NON CERTIFICATO** fino a verifica fisica di stampa, spessori reali e tolleranze d'incastro su hardware. |
| **6. OPTICAL CALIBRATION PASS** | **DA ESEGUIRE (`PHYSICAL NOT RUN`)** | Database ottico ancora `SIMULATED` da prior di letteratura. Coupon V1/V2 e `calibration/photo_extractor.py` pronti per misure fisiche reali (in coda a valle di P0/P1). |
| **7. PHYSICAL PRINT PASS** | **DA ESEGUIRE (`PHYSICAL NOT RUN`)** | Nessuna stampa fisica avviata né autorizzata. Da autorizzare dopo chiusura gate P0/P1. |
| **8. ASSEMBLY PASS** | **DA ESEGUIRE (`PHYSICAL NOT RUN`)** | Test di montaggio reale su hardware/scocca PS5 non eseguito; subordinato a stampa fisica e verifica dimensionale. |
