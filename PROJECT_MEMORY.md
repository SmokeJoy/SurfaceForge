# PROJECT MEMORY — NoLimits3D SurfaceForge

- **Repository pubblica GitHub**: `SmokeJoy/SurfaceForge` (branch `main`; supervisione in `SUPERVISION.md`).
- **Hardware target**: Anycubic Kobra 3 (`250x250` utili su dominio `0..255 mm` con bordo escluso perimetrale `2.5 mm`) + 2x ACE Pro (8 filamenti `T0..T7`).
- **Asset CAD privati**: letti solo localmente tramite `SURFACEFORGE_LOCAL_CAD_DIR` (esclusi da Git/CI/Release pubbliche). Demo pubblica basata su fixture procedurale `examples/shell_with_clips_fixture.stl` e artwork originale `examples/demo_sunset_geometric_artwork.png`.
- **Invarianti tecnici chiave**:
  1. Mai ricostruire un oggetto con agganci o sottosquadri come heightfield: usare `engine/geometry/nondestructive_engine.py` (`manifold3d`).
  2. `NonDestructiveResult.meshes` usa la chiave `"StructuralCore_F0"` per il core strutturale e `"Decor_F{slot}"` per i volumi decorativi.
  3. Nei moduli esportati per AnycubicSlicerNext, centrare `Y` in `min(125.0, 14.0 + 0.5*span_y)` con `wipe_tower_xy = (165..175, 180..185)` e `arrange=0` per azzerare sovrapposizioni sulla mesh e violazioni di `bed_exclude_area`.
  4. `analyze_gcode_breakdown` espone `time_normal`, `total_slicer_filament_g`, `tool_changes`.
  5. Profilo Anycubic CLI (`engine/slicer/anycubic_profiles.py`) opzionale in CI Linux (`PresetStore = None` se non disponibile); il gate CI su Ubuntu valida i JSON profilati già generati e le specifiche Kobra 3.
  6. Database ottico filamenti ancora `SIMULATED`: nessuna misura fisica artificiale.
