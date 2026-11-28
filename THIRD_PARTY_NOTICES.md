# THIRD_PARTY_NOTICES.md — Licenze e Attribuzioni Verificate

Tutte le licenze seguenti sono state verificate sia sui repository di ricerca upstream (clonati localmente, esclusi dalla repository pubblica) sia sui metadata dei pacchetti installati nell'ambiente `SurfaceForge`.

## 1. Riferimenti & Ricerca Upstream

| Repository | URL | Commit SHA Verificato | File Licenza | Licenza SPDX | Politica d'Uso in SurfaceForge |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `stackforge` | https://github.com/LuckyStrix/stackforge | `6bd3d26f72df93f04bb4fd9c093f58584fc507e4` | `LICENSE` | **MIT** | Ispirazione algoritmica Kubelka-Munk / voxel / S-CIELAB. Copyright Carter Laubach (2026). |
| `ditherforge` | https://github.com/rtwfroody/ditherforge | `4d3552a434e8084d9b5fe573959a3493325be29f` | `LICENSE` | **MIT** | Riferimento algoritmico pipeline palette/dithering. Copyright (c) 2025 Tim Newsome. |
| `lithoform` | https://github.com/JesseRWeigel/lithoform | `4f557ede5dd9b56d09c32ff3ce2741bb555b25a9` | `LICENSE` | **MIT** | Riferimento geometrico mesh watertight + Beer-Lambert. Copyright (c) 2026 Jesse Weigel. |
| `tinting-voxel` | https://github.com/garnetlyx/tinting-voxel | `feebdb64bdd2dfa876fc06ef9dd64706b364e226` | `LICENSE` | **Apache-2.0** | Riferimento separazione N-colori / export 3MF. |
| `anycubic-slicer-mcp` | https://github.com/EmreTekir/anycubic-slicer-mcp | `f50688d504073b73390abb1815b57caee301bba3` | `LICENSE` | **MIT** | Tooling CLI locale opzionale per `AnycubicSlicerNext` (non redistribuito nel repo). Copyright (c) 2026 EmreTekir. |
| `kromacut` | https://github.com/vycdev/Kromacut | `19c70aab537bd2eb695d8afef3875a26084a1eed` | `LICENSE` | **AGPL-3.0** | **SOLO STUDIO CONCETTUALE (NO COPIA CODICE)**. |
| `painted2printed` | https://github.com/Omegadarling/painted2printed | `305e67c13f4d1131ca1ef4d2bdd6e32b8d1feb61` | `LICENSE` | **GPL-3.0** | **SOLO STUDIO SPECIFICHE 3MF (NO COPIA CODICE)**. |
| `autoforge` | https://github.com/hvoss-tech/AutoForge | `3f499d44c0750f22eed613ecbb492185fd394e64` | *(assente)* | Non specificata / Non-Commercial | **ESCLUSO**. |

## 2. Dipendenze Runtime e Tooling (`pyproject.toml`)
- `manifold3d` (`3.5.5`): **Apache-2.0**
- `PySide6` & `shiboken6` (`6.12.0`): **LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only** (collegamento dinamico Qt6)
- `numpy` (`2.5.5`): **BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0**
- `scipy` (`1.18.1`): **BSD-3-Clause**
- `pillow` (`13.0.0`): **MIT-CMU**
- `trimesh` (`5.2.2`): **MIT**
- `networkx` (`3.7`): **BSD-3-Clause**
- `lxml` (`6.1.3`): **BSD-3-Clause**
- `rtree` (`1.4.1`): **MIT**
- `pytest` (`9.2.0`), `anyio` (`4.16.0`), `mcp` (`1.30.0`): **MIT**

Per analisi completa delle alternative di licenza per il codice originale vedi [`LICENSING_OPTIONS.md`](LICENSING_OPTIONS.md).
