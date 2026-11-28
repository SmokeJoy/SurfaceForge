# Studio Conservativo Cover PS5 Lato Disco & Readiness Mappa di Leonida

Data: 2026-11-27

## 1. Analisi Topologica Originale (Sola Lettura)
- **Cover_Disc_Inferiore**: `7222` vertici, `14576` facce, `11` componenti, watertight=`False`, non-manifold edges=`62`, winding consistent=`True`.
- **Cover_Disc_Superiore**: `63097` vertici, `126349` facce, `126` componenti (`125` micro-frammenti `<32` facce), watertight=`False`, boundary edges=`119`, non-manifold edges=`244`, winding consistent=`False`.

## 2. Separazione Pelle Esterna vs Zone Non-Heightfield
- Ingombro assemblato: `[44.53, 261.02, 387.9] mm` (`44.53 × 261.02 × 387.90 mm`).
- Superficie compatibile con doppia intersezione lungo `X`: **92.42%**.
- Zone multi-hit (labbro fessura lettore disco, sottosquadri del rigonfiamento e ganci posteriori): **7.58%**.
- Analisi pendenza esterna sul rigonfiamento disco: `cos(theta) p05 = 0.831`, superficie ripida `>45° = 4.52%`.
  - **Raccomandazione tecnica**: Sul versante ripido del rigonfiamento disco, la compensazione spessore ottico `t_z = t_normale / cos(theta)` va combinata con stampa a layer sottile (`0.08 mm`) o orientamento ottimizzato per singolo modulo, mentre il labbro interno della fessura disco (`multi_hit`) deve restare solido monocromatico (`PLA Black`) senza tasche ottiche fragili.

## 3. Suddivisione Kobra 3 & Mappa di Leonida (Cover B)
- Piano splitting automatico su sagoma reale Disc Cover: griglia `2x2` (`4` moduli, tutti con `fits_kobra3=True`).
- Continuità assemblaggio: `True` (`0` gap, `0` sovrapposizioni).
- Anteprima readiness mappa Leonida: `evidence/phase4_disc_study/leonida_map_disc_preview.png`.
