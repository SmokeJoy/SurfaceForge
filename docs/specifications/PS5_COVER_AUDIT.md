# PS5_COVER_AUDIT.md — Audit Read-Only Cover PS5 (Priorità 6)

Sorgente (sola lettura): `$SURFACEFORGE_LOCAL_CAD_DIR` (dataset locale privato non redistribuito)
Volume utile Kobra 3: `250.0 × 250.0 × 260.0 mm`

## 1. Ispezione Mesh Ricostruite (`_mm.obj`)

| Parte | Triangoli | Dimensioni X × Y × Z (mm) | Watertight | Entra singola in Kobra 3? | Spessore parete mediano (mm) | Single-2-hit lungo X (%) |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: |
| `Cover_Disc_Inferiore_mm.obj` | 14,576 | `44.53 × 260.27 × 205.0` | NO | NO | 2.86 | 86.0% |
| `Cover_Disc_Superiore_mm.obj` | 126,349 | `26.92 × 259.87 × 182.9` | NO | SÌ | 2.93 | 94.0% |
| `Cover_Opposta_Inferiore_mm.obj` | 5,632 | `24.49 × 260.37 × 205.0` | NO | NO | 2.87 | 99.6% |
| `Cover_Opposta_Superiore_mm.obj` | 7,540 | `31.32 × 260.06 × 183.22` | PASS | NO | 2.88 | 99.6% |

## 2. Analisi Geometrica & Strategia di Proiezione
- Le due cover complete misurano ~`388 mm` in altezza (Z) e ~`261 mm` in larghezza (Y), ma nel dataset `09_fusion_ready/PS5_user_covers/` sono **già suddivise in due parti** (`Inferiore` ~`205 mm` Z, `Superiore` ~`183 mm` Z).
- Ciascuna delle due metà ha ancora ampiezza `Y ≈ 260–261 mm` vs piatto Kobra 3 `250 × 250 mm` (diagonale XY del piatto = `353.5 mm`, ma con spessore Z/X combinato occorre verificare l'ingombro diagonale o prevedere uno split in 3–4 moduli per cover).
- **Valutazione Heightfield**: le percentuali di `multi_hit_overhang_pct` lungo X rivelano la presenza delle nervature/clip interne di aggancio sul lato posteriore della scocca. Pertanto la **superficie esterna decorabile** è quasi single-valued dal lato esterno (+X o -X a seconda del guscio), MA le clip interne richiedono di **non** usare un semplice heightfield globale passante: occorre estrarre/separare il guscio esterno decorabile (depth masking / shell extraction stile `stackforge` o ray-casting solo sul primo hit esterno) preservando intatte le clip posteriori (**MODE E**).