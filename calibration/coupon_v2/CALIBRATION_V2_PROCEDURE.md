# Procedura di Calibrazione Fisica 8 Colori — Coupon V2 (`148 × 116 mm`)

> [!IMPORTANT]
> Tutti i parametri in `filament_optics_db.json` sono attualmente contrassegnati come `"simulated"`.
> **NON** dichiarare la calibrazione ottica completata finché `coupon_v2_8color.3mf` non viene stampato, misurato e validato con hold-out.

## 1. Preparazione & Stampa (`coupon_v2_8color.3mf`)
1. Dimensioni: `148 × 116 × 2.40 mm` (compatibile con Anycubic Kobra 3 + 2x ACE Pro).
2. Caricare i filamenti negli slot `1..8` secondo la tabella `filament_optics_db.json`:
   - Slot 1: PLA Black, Slot 2: PLA White, Slot 3: PLA Purple, Slot 4: PLA Fuchsia
   - Slot 5: PLA Pink, Slot 6: PLA Orange, Slot 7: PLA Yellow, Slot 8: PLA Turquoise
3. Impostazioni consigliate: Ugello `0.4 mm`, layer **`0.08 mm`** (per risolvere esattamente `0.08, 0.16, 0.24, 0.40, 0.64 mm`), Infill **`100%`**, Supporti **OFF** (base piana `Z=0`).
4. **Avviare la stampa fisica solo previa autorizzazione esplicita dell'utente.**

## 2. Campionamento & Hold-Out Validation
1. Fotografare/scansionare le `48` patch (`8` ancoraggi solidi + `40` transizioni `8×5`) a illuminazione diffusa 45° ed esposizione manuale bloccata.
2. Compilare `measurement_v2_template.csv` con i valori reali `measured_L_star, measured_a_star, measured_b_star` (o `measured_hex`).
3. Eseguire il fitting con validazione hold-out automatica:
```powershell
uv run python calibration/fit_optical_params.py calibration/coupon_v2/measurement_v2_template.csv --holdout -o calibration/coupon_v2/fitted_v2_optics.json
```
