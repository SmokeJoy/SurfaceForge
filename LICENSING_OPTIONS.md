# Opzioni di Licenza — NoLimits3D SurfaceForge

> **Nota di Governance**: nessuna licenza definitiva (`LICENSE`) è stata ancora scelta autonomamente per il codice originale di `SurfaceForge`. La decisione finale spetta esclusivamente al **Proprietario**. Questo documento riepiloga le licenze delle dipendenze verificate e le alternative legali compatibili.

---

## 1. Audit Licenze Dipendenze Runtime & Dev (`pyproject.toml`)

Verificato direttamente tramite metadata Python dei pacchetti installati nell'ambiente di sviluppo (`uv.lock`):

| Pacchetto | Versione | Licenza SPDX Verificata | Impatto / Obblighi Principali |
|---|---:|---|---|
| `numpy` | `2.5.5` | `BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0` | Permissiva — preservare copyright notice in distribuzioni binarie |
| `scipy` | `1.18.1` | `BSD-3-Clause` | Permissiva — preservare copyright notice |
| `pillow` | `13.0.0` | `MIT-CMU` | Permissiva — preservare copyright notice |
| `trimesh` | `5.2.2` | `MIT` | Permissiva — preservare notice MIT |
| `networkx` | `3.7` | `BSD-3-Clause` | Permissiva — preservare notice BSD-3-Clause |
| `lxml` | `6.1.3` | `BSD-3-Clause` | Permissiva — preservare notice BSD-3-Clause |
| `rtree` | `1.4.1` | `MIT` | Permissiva (`libspatialindex` LGPL/MIT su ruote binarie; verificare linking se redistribuito come installer binario) |
| `manifold3d` | `3.5.5` | `Apache-2.0` | Permissiva con clausola brevetti — preservare file `LICENSE` + `NOTICE` in distribuzioni |
| `PySide6` | `6.12.0` | `LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only` | **Vincolo chiave GUI**: sotto LGPL-3.0, richiede collegamento dinamico (standard con PySide6), attribuzione Qt/LGPLv3, possibilità per l'utente di sostituire la libreria Qt e divieto di *tivoization* |
| `shiboken6` | `6.12.0` | `LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only` | Come `PySide6` |
| `pytest` (dev) | `9.2.0` | `MIT` | Solo dev/CI |
| `anyio` (dev) | `4.16.0` | `MIT` | Solo dev/CI |
| `mcp` (dev) | `1.30.0` | `MIT` | Solo dev/CI |

## 2. Audit Componenti & Ispirazioni Upstream (Clean-Room)

Vedi [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) per i commit SHA esatti:
- **Modelli/formule di letteratura & riferimenti permissivi**:
  - `stackforge` (`MIT`) — ispirazione Kubelka-Munk / voxel / S-CIELAB; preservare attribuzione notice se riutilizzato.
  - `ditherforge` (`MIT`), `lithoform` (`MIT`), `tinting-voxel` (`Apache-2.0`).
  - `anycubic-slicer-mcp` (`MIT`) — strumento esterno opzionale sulla workstation locale (**NON** redistribuito nei sorgenti core di `SurfaceForge`).
- **Esclusioni Clean-Room**:
  - `kromacut` (`AGPL-3.0`): nessun codice copiato.
  - `painted2printed` (`GPL-3.0`): nessun codice copiato.
  - `autoforge` (`non-commercial`): nessun codice copiato.

---

## 3. Alternative Raccomandate al Proprietario

| Opzione | Applicabilità | Pro | Contro / Obblighi |
|---|---|---|---|
| **A. Apache-2.0** *(raccomandata se Open Source permissivo)* | Tutto il repository (`engine/` + `desktop/`), con `PySide6` usato come dipendenza dinamica LGPL-3.0 | Compatibile con `manifold3d` (`Apache-2.0`), protezione brevettuale esplicita, consente usi commerciali da terzi mantenendo le notice | Consente a terzi fork proprietari di `engine/` |
| **B. MIT** | Core + GUI | Massima semplicità e adozione | Nessuna clausola brevetti esplicita; in eventuali bundle PyInstaller va comunque documentata la conformità LGPL-3.0 di `PySide6` |
| **C. GPL-3.0 / AGPL-3.0** | Tutto il repository | Impedisce fork chiusi commerciali del motore | Rende copyleft forte anche eventuali plugin/estensioni future |
| **D. Dual / Apache-2.0 su `engine/` + Commerciale** | Solo se si vuole vendere una distribuzione chiusa; richiede sostituzione o licenza commerciale Qt per `PySide6` in caso di linking statico | Protezione commerciale del prodotto Studio | Richiede manutenzione e chiarezza contrattuale separata; non attiva finché `PySide6` è sotto LGPL-3.0-only in distribuzione binaria non conforme |

**Azione richiesta al Proprietario**: scegliere una delle opzioni sopra (es. `Apache-2.0` o `MIT`) prima della pubblicazione della prima Beta (`v0.2.0-beta`).
