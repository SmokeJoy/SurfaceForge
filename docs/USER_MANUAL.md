# Manuale Utente — NoLimits3D SurfaceForge Studio v0.2 Alpha (`0.6.0-alpha`)

## 1. Avvio Rapido su Windows
- **Doppio click** su `scripts/launch_studio.bat` oppure esegui da terminale:
  ```powershell
  uv run surfaceforge-studio
  ```
- Per creare un collegamento sul Desktop Windows con l'icona di SurfaceForge:
  ```powershell
  powershell -ExecutionPolicy Bypass -File scripts/setup_windows.ps1
  ```
- Log di sessione salvati automaticamente in `%USERPROFILE%\.surfaceforge\logs\surfaceforge_studio.log` e autosalvataggio in `%USERPROFILE%\.surfaceforge\autosave.sfproj.json`.

## 2. Flusso di Lavoro Non-Distruttivo (Step-by-Step)
1. **Carica Modello 3D**: trascina un file `.stl`, `.obj` o `.3mf` nella finestra o clicca **Sfoglia...** in `1. Modello & Artwork`.
2. **Scegli Superficie Decorable**: `+Z`, `+X`, `-Z`, `-X`, `+Y`, `-Y` o `cylindrical_radial` per cilindri.
3. **Carica Artwork (PNG/JPEG)**: trascina l'immagine sulla viewport o usa **Sfoglia...**. Puoi spostarla tenendo premuto **`Shift + Tasto Sinistro`**, ruotarla con **`Shift + Tasto Destro`** oppure regolare Offset/Scala/Rotazione nei controlli numerici.
4. **Configura Filamenti (1–8)**: doppio click su una cella colore per modificare la tinta o regola i parametri `TD (mm)`. I parametri di default sono `simulated` finché non esegui una calibrazione fisica reale con Coupon V1/V2.
5. **Scegli Preset Qualità**:
   - `FAST`: layer `0.16 mm`, infill `15%`, sfondo diretto + ROI ottica selettiva.
   - `BALANCED`: layer `0.12 mm`, infill `25%`, Kubelka-Munk adattivo su ROI.
   - `ULTRA_DETAIL`: layer `0.08 mm`, stratificazione fine completa fino a 8 strati.
6. **Genera Non-Distruttivo + Esporta 3MF**:
   - Mantiene il CAD originale intatto (`StructuralCore`), protegge clip posteriori e spessori sottili (`min_structural_wall_mm`), verifica `0 mm³` di overlap booleano ed esporta `.3mf` watertight pronti per Anycubic Slicer Next.
7. **Ispezione 3D Avanzata (`Anteprima 3D Non-Distruttiva`)**:
   - Usa il selettore **Layer** per isolare `Core` o i singoli filamenti (`Decor_F0..F7`);
   - Usa lo slider **Sezione Z** per ispezionare gli incastri interni;
   - Attiva **Wireframe**, **2D UV** o **Zone Protette**.
8. **Slice Offline Anycubic 8-Color**: lancia la verifica CLI offline su Anycubic Slicer Next (nessun comando di stampa fisica viene mai inviato).

## 3. Calibrazione Ottica da Foto (`Database Filamenti & Calibrazione`)
- Clicca **Estrai Patch da Foto Coupon...** per eseguire omografia a 4 punti, bilanciamento del bianco neutro, controllo uniformità illuminazione e rilevamento riflessi speculari (`glare`) prima del fitting hold-out.
