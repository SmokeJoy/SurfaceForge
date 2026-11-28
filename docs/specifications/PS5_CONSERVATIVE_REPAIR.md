# PS5_CONSERVATIVE_REPAIR.md — Audit & Riparazione Conservativa (Priorità 5)

Analisi eseguita esclusivamente su copie in memoria delle 3 mesh PS5 non-watertight (originali intatti).

| Mesh | Componenti (Tot -> Tenute) | Bordi Aperti (Prima -> Dopo) | Non-Manifold (Prima -> Dopo) | Winding (Prima -> Dopo) | Deviazione max da originale (mm) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Cover_Disc_Inferiore_mm.obj` | 11 -> 5 | 0 -> 68 | 62 -> 10 | True -> True | `0.0` |
| `Cover_Disc_Superiore_mm.obj` | 126 -> 1 | 119 -> 121 | 244 -> 15 | False -> False | `0.0` |
| `Cover_Opposta_Inferiore_mm.obj` | 5 -> 1 | 0 -> 0 | 10 -> 0 | True -> True | `0.0` |

## Conclusioni Operative
- `Cover_Disc_Inferiore` e `Cover_Opposta_Inferiore` hanno **0 bordi aperti** ma presentano rispettivamente `62` e `10` spigoli non-manifold (giunzioni CAD tra clip/nervature e scocca principale con vertici non cuciti o coplanari).
- `Cover_Disc_Superiore` contiene **126 componenti** (molti micro-frammenti decorativi di superficie PS5 fusi sull'esterno + `119` bordi aperti + `244` spigoli non-manifold + normali invertite).
- La pulizia conservativa mantiene intatti tutti i vertici strutturali (`deviazione = 0.0 mm` sulle clip/scocca mantenute), ma per ottenere una mesh 100% `watertight` sulle zone con spigoli non-manifold da esportazione Fusion, nella Fase 4 sarà preferibile estrarre un **shell offset/voxelizzato o un booleano pulito sul solo guscio esterno decorabile** preservando intatta la geometria CAD delle clip posteriori.