# STATUS — NoLimits3D SurfaceForge

**Versione corrente**: `0.2.0-beta.dev` (Core `0.7.1-p1` — **Phase 7 P1 SMART HYBRID + P0 Accepted Gates**, branch `phase7/p1-smart-hybrid`)
**Repository GitHub**: `SmokeJoy/SurfaceForge`
**Ambito revisione corrente**: **P0 generic engine accettato tecnicamente su [PR #2](https://github.com/SmokeJoy/SurfaceForge/pull/2) (`673df1a`)**; **P1-Core (SMART HYBRID, ROI esplicita, ottica post-clamp da solidi, costi sezione-layer Z `Manifold.slice`, parser G-code `M82`/`M83`/`G92`, Studio GUI Beta)** implementato e raccolto nella [Draft PR #3](https://github.com/SmokeJoy/SurfaceForge/pull/3) su `phase7/p1-smart-hybrid` (nessun merge di PR #2, nessuna stampa fisica, nessun invio G-code, nessun packaging anticipato).

## Distinzione rigorosa: Gate Generic Engine (P0 + P1) vs Gate Specifico Progetto PS5
1. **Gate Generic Engine (`P0 + P1-Core`)**:
   - `pytest -v` pubblico (senza asset privati): **`70 passed, 1 skipped`** (`30/30` P0 in `tests/test_phase7_p0_geometry_gates.py` + `9/9` P1/P7-P1-R1 in `tests/test_phase7_p1_smart_hybrid.py`).
   - Fixture geometriche non-distruttive: **`7/7` PASS** (`watertight=True`, `err_pct=0.0`, `overlap <= 8.35e-14 mm³`, `prot_ret=1.0`).
   - Sicurezza/licenze (`scripts/audit_public_release.py --strict`): **PASS**.
   - **P1 SMART HYBRID**:
     - `engine/optics/roi.py`: ROI esplicita persistente (`rect`/`polygon`), zero ROI nascosta (`UNIFORM_FULL_SURFACE` quando assente).
     - `engine/optics/post_clamp_optics.py`: ricostruzione ottica dai solidi CAD finali (`reconstruct_post_clamp_optics`) con maschere disgiunte (`painted`, `protected`, `direct_fallback`, `unpainted`).
     - `engine/optics/smart_hybrid.py`: costi reali per piano layer via `Manifold.slice(z_k)` + ottimizzatore pruning per-layer + verifica esplicita non-dominanza Pareto (`extract_pareto_nondominated`).
     - `engine/slicer/gcode_dialect.py`: dialetto supportato documentato con `M82`/`M83`/`G92` e blocco fail-closed su `;TYPE:` mancanti o tool fuori `T0..T7`.
     - `desktop/` GUI Beta: editor ROI tabellare & disegno `2D UV`, selettore `smart_hybrid`, pulsante comparazione Pareto vs `P0_BASELINE`.
2. **Gate Specifico Progetto PS5 (Blocker registrati; `SURFACEFORGE_LOCAL_CAD_DIR` non montato nella sessione P1)**:
   - **`Cover_Opposta` — `FULL PROTECTED SPLIT BLOCKED`**: Check A (`15/15` + `seam_box` + bordi `255–263 mm`) rigettato fail-closed (`GeometryGateError`).
   - **`Cover_Opposta` — Check B `PARZIALE SPERIMENTALE`**: copre **solo 13/15** regioni discrete (`span_y < 100 mm`, escludendo le 2 regioni perimetrali + `seam_box`); `mechanical_joints`: **`NOT MODELED`**; slicer offline verificato solo su **`1/6` moduli**.
   - **`Cover_Disc_Superiore`: `BLOCKED (Error.NotManifold)`** (`121` boundary edges, `15` non-manifold edges, winding inconsistente in `PS5_CONSERVATIVE_REPAIR.md`). Studio conservativo e giunti restano su traccia PS5 dedicata.

## Distinzione evidenze (`SIMULATED` vs `ESTIMATED` vs `SLICER OFFLINE` vs `PHYSICAL NOT RUN`)
- **`SIMULATED`**: tutta la suite automatica `pytest -v`, `7/7` fixture generaliste, ottica post-clamp da solidi (`calibration_source="simulated_literature_prior_not_measured"`).
- **`ESTIMATED`**: analisi sezioni piane `Manifold.slice` (incluso ultimo layer parziale e flush unificato in `mm^3`; euristico pre-booleano dichiarato su bucket Z di superficie).
- **`SLICER OFFLINE` (`AnycubicSlicerNext.exe` su Windows, zero invio in macchina)**:
  - Demo pubblica P1 (`shell_with_clips_fixture.stl`, `0.12 mm`, 8 colori, ROI `[0.25..0.75]^2`, tutti i 4 profili verificati con `dialect_status=SUPPORTED` & `slot_verification_passed=True`):
    - `P0_BASELINE`: `389` cambi, `13h 51m 09s`, `80.98 g`, `182.80 g` scarto, ROI ΔE2000=`5.5226`, Globale=`6.5000`.
    - `SMART_QUALITY` (**Raccomandato**, `ΔGlob <= 4.5`): **`222` cambi (`-42.9%`)**, **`10h 14m 26s` (`-26.1%`)**, `72.16 g`, `119.53 g` scarto (`-34.6%`), ROI ΔE2000=`5.5092`, Globale=`8.4212` — PASS (Pareto Non-Dominata).
    - `SMART_BALANCED` (`HIGH_BACKGROUND_DEGRADATION_OPT_IN`): `182` cambi (`-53.2%`), `9h 19m 33s` (`-32.7%`), `70.05 g`, `104.35 g` scarto, ROI ΔE2000=`5.4815`, Globale=`13.0071`.
    - `SMART_FAST` (`HIGH_BACKGROUND_DEGRADATION_OPT_IN`): `141` cambi (`-63.8%`), `8h 27m 47s` (`-38.9%`), `67.43 g`, `88.80 g` scarto, ROI ΔE2000=`5.5214`, Globale=`20.6137`.
- **`PHYSICAL NOT RUN`**: calibrazione ottica su provini fisici (Coupon V1/V2), stampa fisica Kobra 3 e test dimensionale/montaggio su scocca PS5 **NON ESEGUITI**.

## Stato degli 8 Quality Gate

| Gate | Stato | Evidenza Verificata |
|---|---|---|
| **1. SOFTWARE PASS** | **PASS (`70+1 skip` pubblico)** | `pytest -v` (`30/30` P0 + `9/9` P1/P7-P1-R1), ROI pixel alignment, cavità/air-gap, parser `M82`/`M83`/`G92`, `audit_public_release.py --strict`. |
| **2. DECORATIVE GEOMETRY PASS** | **PASS (`SIMULATED` / `7/7` + ottica post-clamp)** | Ottica ricostruita dai solidi CAD finali (`reconstruct_post_clamp_optics`), `7/7` fixture (`overlap <= 8.35e-14 mm³`). |
| **3. FUNCTIONAL GEOMETRY PASS** | **PASS (Generic Engine + SMART HYBRID) / BLOCKED (PS5)** | Invarianti P0 preservati su tutte le configurazioni SMART HYBRID; PS5 invariato (`Cover_Opposta FULL PROTECTED SPLIT BLOCKED`, `Cover_Disc_Superiore BLOCKED NotManifold`). |
| **4. SLICER PASS** | **PASS (`SLICER OFFLINE` Windows + verifica slot/dialetto)** | `AnycubicSlicerNext.exe` reale su `P0_BASELINE`, `SMART_BALANCED`, `SMART_FAST` + P0 `[1, 4, 7]` / batch `2/2`. |
| **5. MACHINE COMPATIBILITY** | **CONDIZIONATO (NON CERTIFICATO)** | Profili Kobra 3 (`250x250`, bordo escluso `2.5 mm`, margine torre `10 mm`, Z max `260 mm`), bay ACE Pro e verifica G-code offline; **NON CERTIFICATO** senza stampa fisica né invio G-code reale. |
| **6. OPTICAL CALIBRATION PASS** | **DA ESEGUIRE (`PHYSICAL NOT RUN`)** | Database ottico ancora `SIMULATED` da prior di letteratura. |
| **7. PHYSICAL PRINT PASS** | **DA ESEGUIRE (`PHYSICAL NOT RUN`)** | Nessuna stampa fisica avviata né autorizzata. |
| **8. ASSEMBLY PASS** | **DA ESEGUIRE (`PHYSICAL NOT RUN`)** | Test di montaggio reale su scocca PS5 non eseguito; giunzioni meccaniche `NOT MODELED`. |
