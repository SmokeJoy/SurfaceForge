# STATUS — NoLimits3D SurfaceForge

**Versione corrente**: `0.7.1b1` (`Studio v0.2 Beta Candidate` — **P7-UAT-R3 Usability, GPU & Memory Hardening**, branch `phase7/uat-r3-perf-gpu-usability`)
**Repository GitHub**: `SmokeJoy/SurfaceForge`
**Ambito revisione corrente**:
- **PR #2 (`phase7/p0-geometry-gates` -> `673df1a`)**: P0 generic engine accettato tecnicamente (Draft aperto, CI GREEN `#46161278802`).
- **PR #3 (`phase7/p1-smart-hybrid` -> `a61d45a`)**: P1-Core SMART HYBRID + correzioni P7-P1-R1 (Draft aperto, CI GREEN `#46383197824`).
- **PR #4 (`phase7/beta-windows-candidate`)**: Packaging Windows Beta Candidate + Decoratore 3D Universale.
- **Branch `phase7/uat-r3-perf-gpu-usability` (risposta tecnica a P7-UAT-R3, Beta pubblica ancora CONGELATA)**:
  - Riduzione consumo RAM su shell densa procedurale da ~1,62M triangoli (`40,0 x 261,1 x 387,9 mm`, 15 clip posteriori) tramite 3MF streaming XML + `iterparse`, indice di adiacenza CSR compatto (`MeshSelectionIndex`), `SharedMeshRaycaster` chunked senza copie full-mesh, serializzazione RLE `face_ids_rle`, controllo budget RAM/VRAM (`ResourceBudget`, `StageProfiler`).
  - Accelerazione GPU reale su NVIDIA GeForce RTX 4060: viewport `GLMeshCanvas` OpenGL 3.3 Core indicizzata (`QOpenGLWidget`, picking `gl_PrimitiveID`, 4 modalità vista esplicite tra cui render solidi finali `final_materials` senza ritorno a point-cloud) + OpenGL 4.3 Compute Shader (`gpu_match_lab_to_gamut`) con fallback CPU sicuro.
  - Fix critico selezione 3D (`"replace"` event in `_on_viewport_region_faces_picked`), blocco fail-closed su 0 facce selezionate in `selected_surfaces` (zero fallback silenzioso su `+Z`), LOD CPU sicuro senza `fast_simplification`, pannelli ridimensionabili (`QSplitter`, `Schermo Intero 3D F11`, `Ripristina Layout`, barra guidata a 5 passi, telemetria hardware live). Ordine merge manuale previsto: **`#2 -> #3 -> #4` -> PR UAT-R3** (nessun merge automatico, nessuna GitHub Release pubblica, nessuna stampa fisica).

## Distinzione rigorosa: Gate Generic Engine (P0 + P1 + Universal 3D + UAT-R3) vs Gate Specifico Progetto PS5
1. **Gate Generic Engine (`P0 + P1-Core + Universal 3D Decorator + P7-UAT-R3`)**:
   - `pytest -v` pubblico (`offscreen`): **`85 passed, 2 skipped`** (`+1/1 PASS` nativo Windows RTX 4060 OpenGL 4.3 Compute `test_uat_r3_gpu_compute_lut_parity_with_cpu` verificato in `3.94 s`).
   - Benchmark denso procedurale **`1.622.396` triangoli** (`make_dense_curved_shell_1_6m_fixture`, `40.02 x 261.1 x 387.9 mm`, 15 clip posteriori, `808.602` facce selezionate; *nota: CAD privato PS5 non montato su workstation*): picco processo **`3.710,98 MB` (`3,62 GB`) WorkingSet / `2.869,03 MB` Private**, `158,90 s` totali, `volume_conservation_error_pct = 0.0%`, `painted_coverage_pct = 100.0%`, `unselected_faces_intact = True`, `min_residual_perp_wall_mm = 2.63 mm >= 1.60 mm`, roundtrip streaming 3MF `22,84 MB` (`1.760.042` triangoli ricaricati) — `evidence/phase7_uat_r3/dense_1_6m_benchmark_report.json`.
   - Parità GPU OpenGL 4.3 Compute vs CPU NumPy (`256x256` = 65.536 px con `QApplication`): **`100,0000%`** esattezza di stato, `max_rgb_diff = 0.0` (`0,4047 s` GPU vs `0,3449 s` CPU; `0,06 MB` VRAM).
   - **Decoratore 3D Universale (`engine/geometry/surface_selection.py`, `printer_profile.py`, `nondestructive_engine.py`)**:
     - Dimensioni modello libere (`export_nondestructive_integral_3mf`: nessuna limitazione/rescaling dal piatto stampante; testati `388 mm` e `1000 mm` obliquo con elaborazione tiled + budget esplicito `mm/px` e RAM + `machine_fit_certified=False`); preparazione piatti / split solo opzionale su profili configurabili (`Anycubic Kobra 3`, `Bambu Lab 256`, `Large Format 350`, `Large Format 400`, `Custom`).
     - Selezione 3D diretta su viewport solido con raycast + occlusione (`pick_visible_face`), patch continua per angolo di curvatura (`grow_contiguous_patch`), singolo triangolo, intero corpo connesso (`select_connected_body`), pennello add/remove (`brush_select_faces`), lazo su schermo con occlusione (`lasso_select_faces`), identità mesh `SHA256` persistente con invalidazione automatica su sostituzione geometria.
     - Anteprima visuale live 3D separata dalla simulazione ottica post-clamp; multi-regione con grafiche/transform/fit/crop indipendenti, gestione overlap (`reject` | `priority`), intattezza facce non selezionate verificata (`<= 0.02 mm`) e rifiuto fail-closed su cavità/sottosquadri o pareti sottili senza fallback distruttivo.
   - Roundtrip 3MF (`engine/export/threemf.py`): precisione coordinate e transform `<item>` elevata a `:.15f` per preservare la coplanarità `float64` di `manifold3d.Mesh64` tra solidi adiacenti durante il reload (`pairwise overlap <= 1e-3 mm^3`).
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
  - Verifica EXE Beta Windows compilato (`SurfaceForgeStudio.exe` in directory pulita isolata, `is_frozen=true`):
    - `--beta-smoke-dir` (`SMART_QUALITY` default): export non-distruttivo `studio_nondestructive_export.3mf` (`symmetric_diff_mm3=1.51e-13`) + slicing offline `8h 38m 43s`, `149` cambi, `68.09 g`, `all_slot_verifications_passed=true`, `all_dialects_supported=true` (`evidence/phase7_beta_candidate/beta_smoke_report.json`).
    - `--universal-smoke-dir` (font nativi Segoe UI, `evidence/phase7_universal_beta/universal_smoke_report.json`): selezione patch curva su mesh obliqua (`782` + `34` triangoli in `2` regioni con immagini indipendenti), anteprima live 3D, export integrale `studio_integral_design.3mf` (`export_kind=integral_unsplit_design`, `machine_fit_certified=false`, `unselected_faces_intact=true`), cambio a guscio `388x240x30.65 mm` con invalidazione automatica vecchie selezioni, export integrale a scala originale + split opzionale in `2` moduli su `Large Format 400` (`plate_split_all_fit_bed=true`, `plate_split_certified=false`).
    - `--uat-r3-smoke-dir` (`is_frozen=true`, font nativi Segoe UI + RTX 4060 OpenGL 3.3 Core, `evidence/phase7_uat_r3/uat_r3_smoke_report.json`): avvio EXE verificato, clic reale `QMouseEvent` seleziona `782` facce (`"replace"`), slider splitter `270 px -> 520 px`, toggle `Schermo Intero 3D (F11)`, engine GPU `gpu_opengl_compute` (`3.1 s`), render finale in `final_materials` con `7` solidi colorati (zero nuvola a puntini), screenshot `01..04.png` ispezionati.
- **`PHYSICAL NOT RUN`**: calibrazione ottica su provini fisici (Coupon V1/V2), stampa fisica Kobra 3 e test dimensionale/montaggio su scocca PS5 **NON ESEGUITI**.

## Stato degli 8 Quality Gate

| Gate | Stato | Evidenza Verificata |
|---|---|---|
| **1. SOFTWARE PASS** | **PASS (`85+2 skip` pubblico)** | `pytest -v` (`30/30` P0 + `9/9` P1 + `3/3` Beta + `6/6` Universal + `6+1 nativo` UAT-R3), benchmark 1.62M tris `3.71 GB` picco RAM (`dense_1_6m_benchmark_report.json`), EXE Windows `C5F2DF...` + smoke GPU (`evidence/phase7_uat_r3/`), `audit_public_release.py --strict` (`0` violazioni). |
| **2. DECORATIVE GEOMETRY PASS** | **PASS (`SIMULATED` / `7/7` + ottica post-clamp)** | Ottica ricostruita dai solidi CAD finali (`reconstruct_post_clamp_optics`), `7/7` fixture (`overlap <= 8.35e-14 mm³`). |
| **3. FUNCTIONAL GEOMETRY PASS** | **PASS (Generic Engine + SMART HYBRID) / BLOCKED (PS5)** | Invarianti P0 preservati su tutte le configurazioni SMART HYBRID; PS5 invariato (`Cover_Opposta FULL PROTECTED SPLIT BLOCKED`, `Cover_Disc_Superiore BLOCKED NotManifold`). |
| **4. SLICER PASS** | **PASS (`SLICER OFFLINE` Windows + verifica slot/dialetto)** | `AnycubicSlicerNext.exe` reale su `P0_BASELINE`, `SMART_BALANCED`, `SMART_FAST` + P0 `[1, 4, 7]` / batch `2/2`. |
| **5. MACHINE COMPATIBILITY** | **CONDIZIONATO (NON CERTIFICATO)** | Profili Kobra 3 (`250x250`, bordo escluso `2.5 mm`, margine torre `10 mm`, Z max `260 mm`), bay ACE Pro e verifica G-code offline; **NON CERTIFICATO** senza stampa fisica né invio G-code reale. |
| **6. OPTICAL CALIBRATION PASS** | **DA ESEGUIRE (`PHYSICAL NOT RUN`)** | Database ottico ancora `SIMULATED` da prior di letteratura. |
| **7. PHYSICAL PRINT PASS** | **DA ESEGUIRE (`PHYSICAL NOT RUN`)** | Nessuna stampa fisica avviata né autorizzata. |
| **8. ASSEMBLY PASS** | **DA ESEGUIRE (`PHYSICAL NOT RUN`)** | Test di montaggio reale su scocca PS5 non eseguito; giunzioni meccaniche `NOT MODELED`. |
