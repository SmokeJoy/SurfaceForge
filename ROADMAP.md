# ROADMAP — NoLimits3D SurfaceForge

- **Fase 0 — Ricerca & Benchmark** (`COMPLETATA`): confronto tecnologie litofania/HueForge/StackForge e selezione architettura conforme.
- **Fase 1 — Prototipo Geometrico & 3MF** (`COMPLETATA`): STL/3MF multi-materiale watertight verificati nello slicer.
- **Fase 2 — Modello Ottico Kubelka-Munk & Metriche** (`COMPLETATA`): calibrazione Beer-Lambert / Kubelka-Munk, CIEDE2000, SSIM, dithering selettivo.
- **Fase 3 — Motore Ibrido 8 Colori & Patch PS5** (`COMPLETATA`): integrazione Dual-ACE Pro `T0..T7` verificata su G-code reali.
- **Fase 4 — Cover PS5 Completa & Plate Splitter** (`COMPLETATA`): risoluzione crash `N>4` Anycubic, suddivisione in moduli Kobra 3 e Coupon V2.
- **Fase 5 — Ottimizzazione Tempi, Cover_Disc & Studio v0.1** (`COMPLETATA`): `Hybrid Adaptive ROI`, pipeline `Cover_Disc`, prima GUI PySide6 (`v0.1`); emerso blocco ritenzione clip (`2.7%`).
- **Fase 6 — Non-Destructive Surface Engine & Studio v0.2 Alpha** (`COMPLETATA`):
  - Motore booleano esatto `manifold3d` (`0.6.0-alpha`): ritenzione clip `Cover_Opposta` portata da `2.7%` a **`99.999–100.0%`** su `15/15` agganci.
  - Motore generalista su `7/7` fixture 3D (`flat_plate`, `cylinder`, `wavy_panel`, `shell_with_clips`, `plate_with_holes`, `concave_dish`, `undercut_bracket`).
  - Benchmark `FAST/BALANCED/ULTRA_DETAIL` e ottimizzazione asimmetrica `Cover_Disc` in AnycubicSlicerNext.
  - `SurfaceForge Studio v0.2 Alpha` + E2E GUI→3MF→Anycubic + Review Bundle SHA-256.
- **Fase 7 — Calibrazione Ottica Fisica, Stampa Campioni & Qualità Estetica (PROSSIMA)**:
  1. Stampare `Coupon V1`, `Coupon V2` e `clip_sample_01.3mf` previa autorizzazione dell'utente;
  2. Misurare le patch con `calibration/photo_extractor.py` per passare da `SIMULATED` a `MEASURED`;
  3. Affinare resa estetica delle cover GTA VI verso i concept di riferimento e verificare il montaggio fisico su PS5.
