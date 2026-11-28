# Procedura di Calibrazione Fisica & Protocollo Fotografico — Coupon V1 (`80 × 50 mm`)

## 1. Stampa del Coupon (`coupon_v1.3mf`)
1. Aprire `calibration/coupon_v1/coupon_v1.3mf` in **Anycubic Slicer Next** (oppure importare `coupon_v1_black.stl` e `coupon_v1_white.stl` come parti dello stesso oggetto).
2. Assegnare Slot 1 = **PLA Nero opaco** (`#18181A`), Slot 2 = **PLA Bianco traslucido** (`#F2F0EA`).
3. Impostazioni consigliate:
   - Nozzle `0.4 mm`, Infill **`100%`**, Supporti **OFF** (fondo piatto `Z=0`).
   - Prima calibrazione rapida: **`0.12 mm`** (`1h 30m`, `32.63 g`, `34` cambi).
   - Calibrazione alta precisione per ritratti: **`0.08 mm`** (`2h 11m`, `39.26 g`, `50` cambi).
4. **Avviare la stampa fisica solo previa approvazione esplicita dell'utente.**

## 2. Protocollo Fotografico Riproducibile (Senza Spettrofotometro)
1. **Illuminazione**: due sorgenti diffuse uniformi (o finestra schermata + pannello bianco) posizionate a **45°** rispetto alla superficie del coupon, fotocamera perpendicolare a **0°** (distanza ~40 cm) per evitare riflessi speculari diretti.
2. **Esposizione fissa manuale**: bloccare ISO (`100–200`), bilanciamento del bianco (`5500 K` o preset luce diurna) ed esposizione manuale in modo che la patch bianca `P9` non saturi (`RGB <= 245`) e la patch nera `P0` resti leggibile (`RGB >= 15`).
3. **Riferimento cromatico**: includere nella stessa inquadratura un cartoncino neutro/bianco o una ColorChecker (o usare `P0` e `P9` come ancoraggi di scala se noti).
4. **Campionamento**: mediare almeno `20×20` pixel al centro di ciascuna delle 10 patch `P0..P9` (fascia superiore del coupon) ed esportare in `measurement_template.csv` (`measured_hex` oppure `measured_L_star, measured_a_star, measured_b_star`).

## 3. Fitting Automatico dei Parametri Ottici
Una volta compilato `calibration/coupon_v1/measurement_template.csv`, eseguire:
```powershell
uv run python calibration/fit_optical_params.py calibration/coupon_v1/measurement_template.csv -o calibration/coupon_v1/fitted_optics.json
```
Lo script calcola automaticamente sia `fitted_td_mm` (Beer-Lambert) sia `fitted_K_per_mm` e `fitted_S_per_mm` (Kubelka-Munk) con errore residuo `rmse_delta_e_76`.
