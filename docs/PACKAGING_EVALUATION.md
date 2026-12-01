# Valutazione & Stato Packaging Windows — NoLimits3D SurfaceForge Studio

**Versione corrente pacchetto Windows Beta Candidate**: `0.7.1b1` (`Studio v0.2 Beta Candidate`, branch `phase7/uat-r3-perf-gpu-usability`)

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
- **Build (`scripts/build_windows_beta.ps1`)**: `dist/SurfaceForgeStudio/SurfaceForgeStudio.exe` (`654` file, SHA256 `177564601E66C744D657118407B992E6809FC60B92BD1C87267B0E7125631FAE`).
- **Test in directory temporanea pulita isolata** (fuori dal repo, con `SURFACEFORGE_USER_DATA_DIR` dedicato):
  - Avvio pulito `SURFACEFORGE_NO_EXEC=1`: exit code `0`, log creato nella directory utente isolata.
  - E2E `--uat-r3-smoke-dir` (`is_frozen=true`, native Segoe UI + `NVIDIA GeForce RTX 4060/PCIe/SSE2`, `evidence/phase7_uat_r3/uat_r3_smoke_report.json`): clic reale `QMouseEvent` su viewport (`782` facce selezionate via `"replace"`), splitter libero `270 px -> 520 px`, toggle `Schermo Intero 3D (F11)`, toggle `Zone Critiche` su barra 3D, `gpu_auto` trasparente per fase (`gpu_opengl_compute` verificato fino a `44.41×` in `uat_r4_staged_benchmark_report.json`), render finale in `final_materials` con `7` solidi colorati, screenshot `01_initial_selection_live.png` .. `04_comparison_tab.png` ispezionati senza clipping o path utente (`audit_public_release.py --strict` = `0` violazioni).
  - E2E precedenti P1 & Universale in `evidence/phase7_beta_candidate/` e `evidence/phase7_universal_beta/`.
- **Limite esplicito**: nessun installer firmato né GitHub Release pubblica rilasciata (release pubblica congelata); nessuna stampa fisica eseguita (`PHYSICAL NOT RUN`); Gate 5 (`MACHINE COMPATIBILITY`) resta **`CONDIZIONATO (NON CERTIFICATO)`**.
