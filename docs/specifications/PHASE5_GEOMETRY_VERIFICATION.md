# Verifica Geometrica Indipendente Fase 5 — Cover_Opposta CAD Originale vs Moduli Fase 4

Data: 2026-11-27

## 1. Metriche Quantitative Indipendenti (Griglia di Verifica `320×220`, passo `[1.211, 1.185] mm`)
- **Copertura sagoma reale**: `99.38%` (`0.62%` sul bordo estremo per discrepanza celle `1.45 mm`).
- **Deviazione superficie esterna (+X)**: media **`0.0015 mm`**, P95 **`0.0045 mm`**, max `1.2005 mm` (ai raccordi di bordo).
- **Spessore strutturale parete (zona 2-hit)**: originale mediano `2.869 mm` vs generato `2.869 mm`, deviazione posteriore P95 = `0.0152 mm`.
- **Continuità alle giunzioni tra moduli**: step P95 giunzione Z = `0.2366 mm`, giunzione Y = `0.0981 mm`.

## 2. Esito Critico sugli Agganci / Clip Posteriori (Controllo Onesto)
- Area multi-hit posteriore (clip / nervature CAD originali): `0.47%` della superficie.
- Volume sporgente delle clip oltre la parete (`> 3.2 mm`):
  - **CAD originale**: **`3.254 cm³`**
  - **Moduli Fase 4 heightfield**: **`0.089 cm³`** (`2.7%`)
- **Diagnosi**: l'audit indipendente ha scoperto che, sebbene lo splitter Fase 4 **non tagli** le zone clip lungo le giunzioni e preservi fedelmente la scocca da `2.88 mm`, la sola cattura del 2° raycast `-X` taglia via i ganci sporgenti sul retro oltre la parete base (`~3.254 cm³`). Per montare fisicamente la cover sulla PS5 occorre fondere/unire il volume posteriore dei ganci originali dentro `Core_Structural` (oppure adottare il guscio strutturale integrale/separato).

## 3. Mappe & Sezioni
- Mappa deviazioni esterna/interna + clip: `evidence/phase5_geometry_audit/deviation_map_outer_inner.png`
- Sezioni comparative XY e XZ: `evidence/phase5_geometry_audit/cross_sections_comparison.png`
