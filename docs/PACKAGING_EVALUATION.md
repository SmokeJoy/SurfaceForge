# Valutazione & Stato Packaging Windows — NoLimits3D SurfaceForge Studio

**Versione corrente pacchetto Windows Beta Candidate**: `0.7.1b1` (`Studio v0.2 Beta Candidate`, branch `phase7/beta-windows-candidate`)

## Obiettivo
Distribuire `SurfaceForge Studio` su Windows 10/11 (x64, avviabile senza terminale né installazione Python manuale), mantenendo compatibilità completa con:
- `PySide6` (`>=6.12.0`, LGPL-3.0-only linking dinamico documentato in `LICENSING_OPTIONS.md`),
- `manifold3d` (`>=3.5.5`, estensione C++ `.pyd`),
- `trimesh`, `scipy`, `numpy`, `Pillow`, `lxml`, `rtree`,
- CLI locale `AnycubicSlicerNext.exe` (rilevata opzionalmente tramite `ANYCUBIC_SLICER_EXE` o percorso standard Windows senza richiedere `research/repositories/anycubic-slicer-mcp` né modificare preset globali).

## Confronto Opzioni

| Criterio | `uv` Launcher / Portable Venv | PyInstaller (`--onedir --windowed`) | Nuitka (`--standalone`) | Inno Setup 6 + `--onedir` |
|---|---|---|---|---|
| **Supporto `manifold3d` C++ `.pyd`** | Nativo (`100%`) | Verificato con `collect_all("manifold3d")` | Possibile, build lento (~12–20 min MSVC) | Basato su PyInstaller `--onedir` |
| **Supporto `PySide6` Qt6 Plugins** | Nativo (`100%`) | Verificato con hook Qt6 | Buono | Ottimo (installer `.exe` per-utente) |
| **Avvio senza terminale** | Via `.bat`/PowerShell | Nativo (`console=False`, bootloader `runw.exe`) | Nativo | Nativo |
| **Stato attuale** | Mantenuto per sviluppo locale | **IMPLEMENTATO & VERIFICATO su Windows** (`651` file, `SurfaceForgeStudio.exe`) | Scartato per ora | **Template pronto (`packaging/surfaceforge_beta.iss`)** (`iscc` opzionale) |

## Architettura Implementata in `0.7.1b1` (`phase7/beta-windows-candidate`)
1. **Risoluzione percorsi frozen-safe (`desktop/runtime_paths.py`)**:
   - `get_bundle_root()` risolve `sys._MEIPASS` in modalità frozen e la root repository in modalità sorgente.
   - `get_user_data_dir()` usa `%LOCALAPPDATA%\SurfaceForge` (con override `SURFACEFORGE_USER_DATA_DIR` per isolare test e installazioni pulite) per log (`logs/surfaceforge_studio.log`), `autosave.sfproj.json` ed `exports/`.
   - `engine/slicer/anycubic_profiles.py` include discovery di `AnycubicSlicerNext.exe` e wrapper `subprocess.run` nativo (`_run_anycubic_cli`), consentendo lo slicing offline dal pacchetto EXE senza includere `research/`.
2. **Spec & Script Windows**:
   - `packaging/surfaceforge_studio.spec`: build `--onedir --windowed` (`console=False`) con `examples/`, `profiles/anycubic_kobra3_dual_ace_v1/`, `desktop/assets/`, `calibration/coupon_v2/`, moduli `engine`/`desktop`/`calibration` e `collect_all` per `manifold3d`/`trimesh`/`rtree`.
   - `scripts/build_windows_beta.ps1`: sincronizza extra opzionale `packaging = ["pyinstaller>=6.10"]` via `uv sync --extra dev --extra packaging` (non aggiunto alle dipendenze base/CI), genera `dist/SurfaceForgeStudio/SurfaceForgeStudio.exe`, compila il setup con `iscc` se presente su `PATH` e stampa conteggio file e SHA256.
   - `scripts/install_windows_beta_local.ps1`: installa il bundle locale in `%LOCALAPPDATA%\Programs\SurfaceForgeStudio` e crea i collegamenti Start Menu / Desktop senza terminale.
   - `packaging/surfaceforge_beta.iss`: script Inno Setup 6 (`PrivilegesRequired=lowest`, nessun privilegio amministratore richiesto).
   - Nota licenza build-tool: `PyInstaller` (GPLv2 con eccezione bootloader) viene utilizzato esclusivamente come strumento di build in `[project.optional-dependencies].packaging` per impacchettare il binario con distribuzione distribuita secondo `LICENSING_OPTIONS.md`.

## Verifica Eseguita su Binario Compilato Windows (`SurfaceForgeStudio.exe`)
- **Build (`scripts/build_windows_beta.ps1`)**: `dist/SurfaceForgeStudio/SurfaceForgeStudio.exe` (`651` file, SHA256 `C3F013F03994F7ECF723F6256FC752611D3FF897E3045486D3F5005BAAD1CCFB`).
- **Test in directory temporanea pulita isolata** (fuori dal repo, con `SURFACEFORGE_USER_DATA_DIR` dedicato):
  - Avvio pulito `SURFACEFORGE_NO_EXEC=1`: exit code `0`, log creato nella directory utente isolata.
  - E2E completo `--beta-smoke-dir` (`is_frozen=true`): motore non-distruttivo booleano (`gate_passed=true`, `symmetric_diff_mm3=1.51e-13`), export `studio_nondestructive_export.3mf` (serializzazione `:.15f` float64) nella cartella utente, confronto Pareto (`P0_BASELINE`, `SMART_QUALITY`, `SMART_BALANCED`, `SMART_FAST`), slicing offline `AnycubicSlicerNext.exe` (`8h 38m 43s` stimato offline, `149` cambi, `68.09 g`, `all_slot_verifications_passed=true`, `all_dialects_supported=true`).
  - E2E universale `--universal-smoke-dir` (`is_frozen=true`, font nativi Windows Segoe UI, `evidence/phase7_universal_beta/universal_smoke_report.json`): selezione 3D su mesh obliqua (`782` + `34` facce in `2` regioni con grafiche indipendenti), anteprima live 3D per-pixel, export integrale a scala CAD originale (`studio_integral_design.3mf`, `unselected_faces_intact=true`, `machine_fit_certified=false`), sostituzione con guscio `388x240x30.65 mm` con invalidazione selezioni obsolete, export integrale + preparazione piatti opzionale su `Large Format 400` (`2` moduli, `plate_split_all_fit_bed=true`, `plate_split_certified=false`).
  - Evidenza visiva GUI catturata in `evidence/phase7_beta_candidate/` (`01_beta_main_window.png`, `02_beta_uv_roi_overlay.png`, `03_beta_pareto_and_slicer_report.png`, `beta_smoke_report.json`) ed `evidence/phase7_universal_beta/` (`01_solid_mesh_selection_oblique.png`, `02_live_texture_preview_oblique.png`, `03_multi_region_two_images_integral.png`, `04_large_388mm_integral_and_plate_prep.png`, `universal_smoke_report.json`).
- **Limite esplicito**: nessun installer firmato né GitHub Release pubblica rilasciata; nessuna stampa fisica eseguita (`PHYSICAL NOT RUN`); Gate 5 (`MACHINE COMPATIBILITY`) resta **`CONDIZIONATO (NON CERTIFICATO)`**.
