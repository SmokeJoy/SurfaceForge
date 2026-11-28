# Valutazione Packaging Windows — NoLimits3D SurfaceForge Studio v0.2 Alpha

## Obiettivo
Distribuire `SurfaceForge Studio v0.2 Alpha` su Windows 10/11 (x64, senza richiedere un setup manuale Python all'utente finale), mantenendo compatibilità con:
- `PySide6` (`>=6.12.0`),
- `manifold3d` (`3.5.5`, estensione C++ `.pyd`),
- `trimesh`, `scipy`, `numpy`, `Pillow`, `lxml`, `rtree`,
- CLI locale `AnycubicSlicerNext` (opzionale sul PC dell'utente per lo slicing offline).

## Confronto Opzioni

| Criterio | `uv` Launcher / Portable Venv | PyInstaller (`--onedir`) | Nuitka (`--standalone`) | Inno Setup + `--onedir` |
|---|---|---|---|---|
| **Supporto `manifold3d` C++ `.pyd`** | Nativo (`100%`) | Richiede `--collect-binaries manifold3d` | Possibile, build lento (~12–20 min MSVC) | Basato su PyInstaller `--onedir` |
| **Supporto `PySide6` Qt6 Plugins** | Nativo (`100%`) | Supportato con hook Qt6 | Buono | Ottimo (installer `.exe` classico) |
| **Dimensione Distribuzione** | ~280 MB + `.venv` | ~320–380 MB non compresso | ~250–310 MB | ~140 MB installer compresso LZMA2 |
| **Tempo di Build CI** | `< 10 s` | ~90–150 s | ~15–25 min | ~3 min totali |
| **Debug & Aggiornamento Alpha** | Immediato (`scripts/launch_studio.bat`) | Medio (rebuild richiesto) | Basso | Adatto a v0.2 Beta / v1.0 |

## Decisione Raccomandata per v0.2 Alpha (`0.6.0-alpha`)
1. **Immediato (Alpha locale Windows)**:
   - Launcher diretto senza terminale visibile tramite **`scripts/launch_studio.bat`** / **`scripts/setup_windows.ps1`** (crea collegamento Desktop + menu Start con icona `desktop/assets/surfaceforge_icon.ico`) appoggiato a `uv run surfaceforge-studio`.
2. **Prossimo passo Release Candidate (`v0.2 Beta`)**:
   - **PyInstaller `--onedir` + Inno Setup 6**, con comando di build dedicato:
     ```powershell
     uv run pyinstaller --noconfirm --windowed --name SurfaceForgeStudio `
       --icon desktop/assets/surfaceforge_icon.ico `
       --collect-binaries manifold3d --collect-submodules engine `
       --add-data "examples;examples" --add-data "assets;assets" `
       --add-data "calibration/coupon_v2;calibration/coupon_v2" `
       desktop/app.py
     ```
   - Si sconsiglia `--onefile` in quanto l'estrazione temporanea di Qt6 + `manifold3d` rallenterebbe l'avvio di ~4–7 secondi su Windows Defender.
