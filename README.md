# NoLimits3D SurfaceForge (`v0.2.0-alpha` — Core `0.6.0-alpha`)

Motore geometrico booleano **non-distruttivo** e piattaforma desktop **SurfaceForge Studio v0.2 Alpha** per *3D Conformal Filament Painting* multi-colore FFF/FDM (progettato per Anycubic Kobra 3 + 2x ACE Pro 8-slot, generalizzato a superfici planari, curve e cilindriche).

## Architettura Principale
- **Motore Booleano Non-Distruttivo (`engine/geometry/nondestructive_engine.py`)**: usa `manifold3d` (`Apache-2.0`) per mantenere la mesh CAD originale intatta (`StructuralCore_F0`), proteggere clip/sottosquadri/pareti sottili (`ProtectedGeometryMask`, `min_structural_wall_mm`) ed eseguire intersezioni booleane complementari senza overlap.
- **Motore Ottico Kubelka-Munk / Beer-Lambert (`engine/optics/`)**: miscelazione spettrale a 8 filamenti, ROI adattiva e preset `FAST`, `BALANCED`, `ULTRA_DETAIL` (`quality_presets.py`).
- **Esportatore 3MF & Splitter Kobra 3 (`engine/export/threemf.py`, `engine/printability/plate_splitter.py`)**: solidi watertight con salvataggio unità, centroidi e rispetto dell'area di esclusione piatto.
- **SurfaceForge Studio v0.2 Alpha (`desktop/`)**: interfaccia PySide6 con wireframe, sezione tagliata Z, filtro layer materiali, vista 2D UV, overlay zone protette, drag-and-drop, Undo/Redo, autosave ed estrattore fotografico omografico (`calibration/photo_extractor.py`).

## Installazione Rapida
```powershell
# Requisiti: Python >= 3.12 e uv
uv sync --extra dev

# Avvio Studio GUI
uv run surfaceforge-studio
# oppure su Windows con doppio click:
.\scripts\launch_studio.bat

# Suite di verifica completa
uv run pytest -v
```

## Governance, Licenze & Stato Verifiche
- **Supervisione tecnica e flusso PR**: vedi [`SUPERVISION.md`](SUPERVISION.md) e [`AGENTS.md`](AGENTS.md).
- **Licenze**: nessuna licenza definitiva scelta automaticamente per il codice originale; opzioni documentate in [`LICENSING_OPTIONS.md`](LICENSING_OPTIONS.md) e [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
- **Quality Gate**: `SOFTWARE PASS`, `DECORATIVE GEOMETRY PASS (sim.)`, `FUNCTIONAL GEOMETRY PASS` e `3MF/CI PASS` verdi. `OPTICAL CALIBRATION PASS`, `PHYSICAL PRINT PASS` e `ASSEMBLY PASS` restano **DA ESEGUIRE** (`STATUS.md`).
- **Asset Privati**: eventuali file CAD privati o grafiche terze parti NON sono inclusi in questo repository e restano nel workspace locale protetti da `.gitignore`.

Documentazione correlata: [`STATUS.md`](STATUS.md) · [`ROADMAP.md`](ROADMAP.md) · [`BENCHMARKS.md`](BENCHMARKS.md) · [`CHANGELOG.md`](CHANGELOG.md) · [`docs/USER_MANUAL.md`](docs/USER_MANUAL.md)
