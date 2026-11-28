# Specifiche Compatibilità Anycubic Kobra 3 + 2× ACE Pro (v2 — Profili Isolati & Versionati)

Data: 2026-11-27

## 1. Profili Derivati Isolati (`profiles/anycubic_kobra3_dual_ace_v1/`)
I profili ufficiali di sistema di `AnycubicSlicerNext 2.0.0.3` **non vengono mai modificati globalmente**.
Lo script `engine/slicer/anycubic_profiles.py` legge in sola lettura `PresetStore` ed esporta profili versionati dedicati in `profiles/anycubic_kobra3_dual_ace_v1/`:
- `machine_kobra3_dual_ace_04_v1.json` (8 slot `0.4 mm`) e `machine_kobra3_dual_ace_02_v1.json` (8 slot `0.2 mm`)
- `process_008_hybrid_v1.json`, `process_012_hybrid_v1.json`, `process_016_fast_v1.json`, `process_010_02nozzle_v1.json`
- `filament_04_slot_1..8.json` e `filament_02_slot_1..8.json`
- `profile_manifest.json`

Fix applicati nei profili derivati (rispetto ai preset stock dimensionati a $\le 4$):
- `extruder_colour`, `extruder_offset`, `nozzle_diameter`, `retract_length`, `retraction_distances_when_cut` di lunghezza esattamente `8`.
- `flush_volumes_matrix` di lunghezza `64` (`8×8`) e `flush_volumes_vector` di lunghezza `16` (`2×8`).

## 2. Dominio Piatto, Aree di Esclusione e Movimenti di Servizio
| Grandezza | Valore Reale | Note Tecniche |
| :--- | :--- | :--- |
| **Volume nominale pubblicizzato** | `250 × 250 × 260 mm` | Area utile netta garantita per il pezzo + brim |
| **Dominio piatto slicer (`printable_area`)** | `0..255 × 0..255 mm` | Sistema coordinate interno Anycubic Kobra 3 |
| **`bed_exclude_area` (4 fasce bordo `2.5 mm`)** | `[0..2.5]`, `[252.5..255]` su X e Y | **SEMPRE PRESERVATO INTATTO** → area sicura `[2.5, 252.5]^2` = `250.0 × 250.0 mm` |
| **Posizionamento moduli SurfaceForge** | Lato sinistro `[10.0, 154.0] × [22.5, 232.5]` | Prime Tower a destra (`X = 185.0, Y = 115.0`) lontana dai bordi esclusi |
| **Movimenti di servizio taglierina ACE Pro** | `X = 271.5 mm` → `X = 278.0 mm` (`; FLUSH_START`) | Escursione meccanica di taglio/spurgo **oltre X=255** verso la pozzetta destra (normali nel G-code nativo) |

## 3. Avvertenza di Certificazione
La presenza dei comandi `T0..T7`, `G9111`, `M900`, `; FLUSH_START`, `X278` e delle attese `M400 P...` nel G-code offline conferma **compatibilità sintattica/strutturale con AnycubicSlicerNext 2.0.0.3**, ma **non costituisce certificazione fisica finale** finché il primo G-code a 8 slot non viene eseguito fisicamente sotto supervisione dell'utente su Kobra 3 + 2× ACE Pro.
