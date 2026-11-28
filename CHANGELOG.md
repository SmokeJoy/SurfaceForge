# Changelog — NoLimits3D SurfaceForge

## [0.6.0-alpha] — Fase 6: Non-Destructive Surface Engine & Studio v0.2 Alpha
### Aggiunto
- **Motore Non-Distruttivo Generalista (`engine/geometry/nondestructive_engine.py`)**: operazioni booleane esatte (`manifold3d 3.5.5`) che mantengono la mesh CAD originale come struttura portante (`StructuralCore`) e scavano solo tasche ottiche locali rispettose di `ProtectedGeometryMask`, `MinimumStructuralWall`, `PaintableSurfaceMask` (`±X, ±Y, ±Z, cylindrical_radial`) e fallback a colori diretti su pareti sottili.
- **Suite 7 Fixture Generaliste (`engine/geometry/general_fixtures.py`)**: `flat_plate`, `cylinder`, `wavy_panel`, `shell_with_clips`, `plate_with_holes`, `concave_dish`, `undercut_bracket`.
- **Preset Qualità Reali (`engine/optics/quality_presets.py`)**: `FAST`, `BALANCED`, `ULTRA_DETAIL` collegati a `layer_height_mm`, infill, strategia ottica e pruning degli slot inutilizzati.
- **Estrattore Fotografico Coupon (`calibration/photo_extractor.py`)**: omografia a 4 punti, bilanciamento del bianco neutro, verifica uniformità illuminazione, rilevamento glare speculare e incertezza CIELAB.
- **Audit per-singola-clip PS5 (`prototypes/phase6_ps5_nondestructive.py`)** e campioni stampabili `clip_sample_01.3mf`, `seam_joint_sample.3mf`.
- **SurfaceForge Studio v0.2 Alpha (`desktop/`)**:
  - Modalità Wireframe, sezione tagliata Z/X (`clipping plane`), filtro materiali reali (`Core`, `F0..F7`), overlay zone protette e seam, vista 2D UV.
  - Drag-and-drop file (`.stl/.obj/.3mf/.png/.jpg`) e controlli mouse immagine (sposta, scala, ruota).
  - Stack Undo/Redo (`Ctrl+Z` / `Ctrl+Y`), Autosave automatico, Report Verifica Funzionale integrato, logging su `~/.surfaceforge/logs/surfaceforge_studio.log`, icona `.ico`/`.png`.
  - Progetto demo completo Dual-Cover PS5 GTA VI (`examples/demo_ps5_dual_cover_gtavi.sfproj.json`).

### Corretto
- Risolto il problema bloccante della Fase 5 in cui la ricostruzione *heightfield* tratteneva solo il 2.7% (`0.089 cm³`) degli agganci posteriori della cover PS5: il motore non-distruttivo conserva la geometria funzionale originale via booleane esatte.

## [0.5.0] — Fase 5: Ottimizzazione Tempi, Cover_Disc & Studio v0.1
- Introdotti `Hybrid Adaptive ROI`, `Direct BG + Optical ROI`, pipeline `Cover_Disc` 4/4 in AnycubicSlicerNext e prima GUI `Studio v0.1`.
