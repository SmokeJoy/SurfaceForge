## Obiettivo
<!-- Descrivi chiaramente il problema risolto o la funzionalità introdotta. -->

## Modifiche apportate
<!-- Elenca i file/moduli modificati e il razionale ingegneristico. -->

## Test eseguiti
- [ ] `pytest -v` (locale / CI)
- [ ] Validazione geometrica watertight & booleani non-distruttivi
- [ ] Test GUI headless (`QT_QPA_PLATFORM=offscreen`)
- [ ] Audit sicurezza & licenze (`scripts/audit_public_release.py`)
- [ ] Slicing offline locale AnycubicSlicerNext (gate locale separato, se pertinente)

## Evidenze
<!-- Link o path ad artefatti, JSON, screenshot o log generati dai test dopo l'ultima modifica. -->

## Benchmark
<!-- Confronto quantitativo prima/dopo (tempi CPU, ΔE2000, SSIM, peso/tempi slicer, ritenzione clip). -->

## Regressioni
<!-- Segnala eventuali peggioramenti o impatti su moduli esistenti, oppure scrivi "Nessuna regressione osservata". -->

## Limitazioni
<!-- Dichiarazione onesta di cosa non è stato coperto, cosa resta simulato vs misurato fisicamente. -->

## Stato degli 8 Quality Gate
| Gate | Stato | Note |
|---|---|---|
| 1. SOFTWARE PASS | | |
| 2. DECORATIVE GEOMETRY PASS | | |
| 3. FUNCTIONAL GEOMETRY PASS | | |
| 4. SLICER PASS | | |
| 5. MACHINE COMPATIBILITY | | |
| 6. OPTICAL CALIBRATION PASS | | |
| 7. PHYSICAL PRINT PASS | | |
| 8. ASSEMBLY PASS | | |
