# AGENTS.md — Regole Operative NoLimits3D SurfaceForge

## Principi Fondamentali
1. **Lingua**: tutta la documentazione di progetto, le PR, le issue e i rapporti al supervisore sono redatti in **italiano**. Codice, simboli e docstring possono essere in inglese tecnico chiaro.
2. **Governance & Supervisione (`SUPERVISION.md`)**:
   - Repository centrale pubblica: `SmokeJoy/SurfaceForge`.
   - Tutti gli sviluppi successivi a `v0.2.0-alpha` avvengono su **branch dedicati** tramite **Pull Request** con template compilato. Nessun merge automatico senza revisione tecnica indipendente (ChatGPT) / approvazione Proprietario.
3. **Protezione Asset Privati & Pubblicazione Sicura**:
   - I modelli CAD privati (`$SURFACEFORGE_LOCAL_CAD_DIR` / `local_private_cad/`) e gli artwork commerciali non autorizzati restano **esclusivamente nel workspace locale**, mai tracciati né committati su GitHub.
   - Eseguire sempre `scripts/audit_public_release.py` prima di ogni push o release.
4. **Conformità Licenze & Clean-Room (`THIRD_PARTY_NOTICES.md` & `LICENSING_OPTIONS.md`)**:
   - `stackforge` (MIT), `ditherforge` (MIT), `lithoform` (MIT), `tinting-voxel` (Apache-2.0), `manifold3d` (Apache-2.0): riuso/ispirazione consentiti rispettando notice.
   - `PySide6` (`LGPL-3.0-only`): mantenere collegamento dinamico e conformità LGPLv3.
   - `kromacut` (**AGPL-3.0**) e `painted2printed` (**GPL-3.0**): **NON** copiare codice sorgente in `engine/`.
   - Nessuna licenza finale (`LICENSE`) va impostata senza approvazione esplicita del Proprietario.
5. **Distinzione Rigorosa delle Verifiche (8 Quality Gate)**:
   - Distinguere sempre tra `SOFTWARE PASS`, `DECORATIVE GEOMETRY PASS`, `FUNCTIONAL GEOMETRY PASS`, `SLICER PASS` (CI vs Anycubic locale offline), `MACHINE COMPATIBILITY`, `OPTICAL CALIBRATION PASS`, `PHYSICAL PRINT PASS`, `ASSEMBLY PASS`.
   - Non dichiarare mai superata una prova fisica/stampa se non realmente eseguita e misurata.
6. **Sicurezza Hardware & Slicer**:
   - L'integrazione slicer (`AnycubicSlicerNext`) è **solo offline**. È severamente vietato inviare stampe o modificare firmware/aree di esclusione hardware.
7. **Aggiornamento Documentazione Permanente**:
   - Ogni PR aggiorna `STATUS.md`, `PROJECT_MEMORY.md`, `BENCHMARKS.md`, `DECISIONS.md` quando applicabile e mantiene il repository pulito.
