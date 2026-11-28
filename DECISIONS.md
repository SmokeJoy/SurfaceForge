# DECISIONS — NoLimits3D SurfaceForge

1. **D1–D8 (Fasi 0–5)**: separazione read-only dei riferimenti CAD locali privati tramite `SURFACEFORGE_LOCAL_CAD_DIR`, profili isolati Anycubic 8-slot `profiles/anycubic_kobra3_dual_ace_v1/`, separazione rigorosa tra `SIMULATED` e `MEASURED`.
2. **D9 (Fase 6) — Kernel Booleano Primario `manifold3d 3.5.5`**: preferito a Blender Exact Boolean out-of-process per velocità in-process senza IPC su disco (`4.81 s`, `0.0%` errore volume), a Face Separation e a Shell+Rear Merge.
3. **D10 (Fase 6) — Riparazione Conservativa Mesh Non-Manifold**: opzione locale tramite Blender 5.0 Voxel Remesh (`0.25 mm`) + Planar Dissolve (`1°`) con tracciamento della deviazione geometrica rispetto all'originale.
4. **D11 (Fase 6) — Posizionamento Piatto + WipeTower Kobra 3**: posizionamento moduli entro `Y = [14..150] mm` con `wipe_tower_xy = (165..175, 180..185)` per rispettare `bed_exclude_area` (`2.5 mm`) ed evitare collisioni.
5. **D12 (Fase 6) — Packaging Alpha Windows**: `uv` + `scripts/launch_studio.bat` + `scripts/setup_windows.ps1`, rimandando `PyInstaller --onedir + Inno Setup` a `v0.2.0-beta` (`docs/PACKAGING_EVALUATION.md`).
6. **D13 (Migrazione GitHub `v0.2.0-alpha`) — Governance & Clean Public Repo**: centralizzazione su `SmokeJoy/SurfaceForge` con flusso PR-only descritto in `SUPERVISION.md`, esclusione totale di CAD privati PS5 e artwork terze parti tramite `.gitignore` e script `scripts/audit_public_release.py`, e rinvio della scelta definitiva di licenza al Proprietario (`LICENSING_OPTIONS.md`).
