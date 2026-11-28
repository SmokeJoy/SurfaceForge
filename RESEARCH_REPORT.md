# RESEARCH_REPORT.md — Fase 0: Analisi Tecnologica, Repository e Letteratura Scientifica

Data verifica: **2026-11-27**

---

## 1. Matrice Comparativa Verificata dei Repository Candidati

Ogni riga riflette la lettura diretta del codice sorgente, dei file `LICENSE` e l'esecuzione locale di test/build sui repository clonati in `research/repositories/`.

| Progetto | Commit SHA | Linguaggio / Stack | Licenza Verificata | Superfici Curve / 3D | Ottica Traslucenza | Export 3MF | Stato Test / Build Locali | Decisione Riuso |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **StackForge** (`LuckyStrix/stackforge`) | `6bd3d26f` | Python (`numpy`, `scipy`, `Pillow`, `PySide6` opzionale) | **MIT** | Sì (`top_paint.py` z-buffer, `paint.py` voxel + EDT 3D) | Sì (`optics.py` Beer-Lambert RGB + `spectral.py` Kubelka-Munk 36 bande) | Sì (`core/threemf.py`, modifier volumes Orca/Prusa) | **PASS**: 104/104 test non-GUI in 24.93s | **Pilastro primario**: riuso architettura e integrazione Kubelka-Munk / `paint_budget` |
| **DitherForge** (`rtwfroody/ditherforge`) | `4d3552a4` | Go + CGO/C++ (CGAL, Manifold) + Wails | **MIT** | Sì (GLB/STL + alpha-wrap + voxel) | Parziale (palette/swatch perceptual) | Sì (`internal/export3mf`) | **PARZIALE**: Go puri PASS; CGO/CGAL/Manifoldbool & Wails FAIL su Windows | **Riferimento secondario**: spunti su dithering 3D e swatch |
| **Lithoform** (`JesseRWeigel/lithoform`) | `4f557ede` | Python (`numpy`, `Pillow`) | **MIT** | Cilindriche (`curve()`) | Solo backlit Beer-Lambert (`exp(-mu*t)`) | No (STL binario) | **PASS**: 44/44 test (+11 subtest) in 0.44s | **Riferimento geometrico**: controlli watertight/Euler e curve cilindriche |
| **Tinting Voxel** (`garnetlyx/tinting-voxel`) | `feebdb64` | Python (FastAPI) + React/Three.js | **Apache-2.0** | No (piastre piane) | Sì (trasmissione base-10 per canale) | Sì (`threemf_writer.py`) | Non eseguiti (dipendenze web/FastAPI) | **Riferimento secondario**: greedy meshing e separazione N-colori |
| **Anycubic Slicer MCP** (`EmreTekir/anycubic-slicer-mcp`) | `f50688d5` | Python (`mcp`, `anyio`) | **MIT** | N/A (driver CLI slicer) | N/A | Gestisce project 3MF + `Metadata/model_settings.config` | Collection `test_offline.py` fallita per `anyio` mancante; **driver CLI verificato live** su `AnycubicSlicerNext.exe` | **Integrato nel workflow QA**: verifica slicing offline, cambi filamento e G-code |
| **Kromacut** (`vycdev/Kromacut`) | `19c70aab` | TypeScript, React, Three.js, Tauri | **AGPL-3.0** | Parziale (modalità 3D/flat) | Avanzata (`effectiveOptics.ts` + interazione substrato) | Sì (`export3mf.ts`) | Non compilato (solo ispezione codice) | **Solo studio concettuale** (NO copia codice per vincolo AGPL-3.0) |
| **Painted2Printed** (`Omegadarling/painted2printed`) | `305e67c1` | Python (Blender Add-on) | **GPL-3.0** | Sì (via mesh/UV Blender) | No (colori diretti quantizzati) | Sì (`<m:colorgroup>`) | Non eseguito (richiede Blender addon host) | **Solo studio spec 3MF** (NO copia codice per vincolo GPL-3.0) |
| **AutoForge** (`hvoss-tech/AutoForge`) | `3f499d44` | Python + PyTorch + Triton + WebUI | *Assente nel repo* (non-commercial) | No (heightmap piana) | Sì (Gumbel-Softmax) | STL + HueForge project | Non eseguito | **Scartato**: licenza non permissiva e stack PyTorch/Triton sovradimensionato |

> Nota su `regiellis/kromacut`: verificato su GitHub API come fork a 0 stelle fermo a `2026-09-13`; lo sviluppo attivo è su `vycdev/Kromacut`.

---

## 2. Analisi Approfondita dei Moduli Chiave di StackForge

Ispezionati direttamente in `research/repositories/stackforge/src/stackforge/`:
1. **`tools/top_paint.py`**: rasterizza con z-buffer dall'alto (`+Z`) mesh 3MF/GLB arbitrarie e genera modifier volumes (`BoxBuilder` + `greedy_rects`) per la superficie superiore. Limite: fa **quantizzazione discreta** per pixel (colori solidi o dithering), **non** modula continuamente lo spessore ottico interno.
2. **`tools/paint.py` & `tools/paint_stack.py`**:
   - Voxelizza la mesh con winding number lungo `+Z` (`voxelize()`), calcola la distanza euclidea anisotropa dalla superficie (`distance_transform_edt` in `shell_mask()`), stima le normali `n` e classifica la superficie in `band_classes` (`WALL_BAND_MM = 0.6` su pareti verticali, `layer_height` su facce piane).
   - **Nota critica per Anycubic Kobra 3**: `stackforge` è ottimizzato per stampanti multi-toolhead indipendenti (Prusa XL / Snapmaker J1). Su stampanti a **singolo hotend + ACE Pro** (Kobra 3), usare voxel/modifier su molti layer di una superficie curva genera centinaia o migliaia di cambi filamento (spurghi). Il modulo `tools/paint_budget.py` mitiga questo problema con programmazione dinamica sui layer (`cost + lam * changes`), ed è un componente chiave da adattare al caso Kobra 3 nella Fase 2/3.
3. **`core/spectral.py`**: implementazione rigorosa in NumPy del modello **Kubelka-Munk two-flux** su 36 bande spettrali (380–730 nm, 10 nm), con funzioni CIE 1931 2° e adattamento cromatico Bradford. Richiede calibrazione fisica con spettrofotometro (`tools/measure.py` + ArgyllCMS `spotread`).
4. **`tools/dither_compare.py`**: introduce il confronto **S-CIELAB-lite** (`blurred_de`), dimostrando perché l'errore $\Delta E$ per-pixel penalizza artificialmente l'halftoning rispetto alla percezione visiva reale.

---

## 3. Integrazione Anycubic Slicer Next & `anycubic-slicer-mcp`

Dall'analisi diretta di `anycubic-slicer-mcp/anycubic_mcp/slicer.py` e `presets.py`:
- `C:\Program Files\AnycubicSlicerNext\AnycubicSlicerNext.exe` è installato e supporta CLI headless BambuStudio/Orca-style (`--slice 0`, `--load-settings`, `--load-filaments`, `--export-3mf`, `--info`).
- I profili Kobra 3 verificati localmente in `%APPDATA%\AnycubicSlicerNext` includono:
  - Stampante: `Anycubic Kobra 3 0.4 nozzle`
  - Processo: `0.08mm Standard @Anycubic Kobra 3 0.4 nozzle` (oltre a un profilo utente `0.08mm Standard @AC K3 - hueforge`)
  - Filamenti: `Anycubic PLA @Anycubic Kobra 3 0.4 nozzle`, `Anycubic PLA Matte @Anycubic Kobra 3 0.4 nozzle`, ecc.
- **Scoperta chiave dall'esecuzione reale su CLI**: passando due STL come oggetti separati sullo stesso piatto, `AnycubicSlicerNext` fallisce con `[error] gcode path conflicts found` se le superfici si toccano. Passando invece un unico `<object>` multi-parte (`<components>` + `Metadata/model_settings.config` con assegnazione `extruder`), come esportato da `SurfaceForge/engine/export/threemf.py`, lo slicer gestisce correttamente la giunzione tra materiali.

---

## 4. Sintesi Letteratura Scientifica Integrata

1. **Color Contoning (Babaei et al., ACM TOG / SIGGRAPH 2017 — `10.1145/3072959.3073605`)**:
   - Dimostra la riproduzione tonale continua tramite **composizione stratificata interna** di materiali traslucenti sovrapposti, evitando l'effetto granuloso del dithering laterale quando il contrasto tra inchiostri/filamenti è alto. Base teorica diretta del nostro Approccio C (`optical_conformal`).
2. **Colored Fused Filament Fabrication (Reiner et al. / arXiv:1709.09689)**:
   - Affronta la mappatura cromatica su **superfici 3D FDM arbitrarie** con cambio materiale limitato, evidenziando il vincolo geometrico dei perimetri/pareti e la necessità di preservare il contorno esterno rispetto all'estrusione.
3. **Hatching for 3D Prints (Kuipers et al., TU Delft — *Line-Based Halftoning for Dual-Extrusion FFF*)**:
   - Dimostra che sulle superfici inclinate l'halftoning a voxel/celle su griglia XY soffre di aliasing e dipendenza dall'angolo della normale rispetto al piano di stampa (`cos(theta)`), proponendo halftoning allineato ai layer/percorsi. Conferma la necessità di compensazione per pendenza (`t_z = t_n / max(n_z, cos_min)`) implementata in `conformal_layers.py`.
4. **Optical Properties of FDM Filaments (DTU)**:
   - Analizza come riflettanza, diffusione laterale (subsurface scattering) e finish superficiale dei polimeri FDM deviino dal semplice modello Beer-Lambert ideale, motivando la futura adozione del modello Kubelka-Munk calibrato su coupon fisici reali (Fase 2).

---

## 5. Architettura Selezionata per NoLimits3D SurfaceForge

- **Motore Core**: Python 3.12 + NumPy + SciPy + Trimesh + Pillow (100% locale, nessuna API cloud, licenze MIT/BSD).
- **Principio Geometrico Fondamentale (Approccio C — Stratificazione Ottica Conforme)**:
  - A differenza di `stackforge-top-paint` (solo colori diretti/dithered discreti tramite modifier boxes) e di `lithoform`/`kromacut` (prevalentemente piastre piane o litofanie backlit), **SurfaceForge** genera **solidi complementari watertight a interfaccia condivisa** all'interno della mesh curva mantenendo invariata la superficie esterna ($0.0\text{ mm}$ di deviazione).
- **Pipeline di Verifica Automatica**: test matematici + geometrici (`pytest`) + reload 3MF + slicing CLI headless `AnycubicSlicerNext.exe` (solo analisi G-code, mai invio alla stampante).
