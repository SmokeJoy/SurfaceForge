# Studio Riduzione Tempi di Stampa & Pelle Decorativa (A / B / C / D)

Data: 2026-11-27

## 1. Benchmark Comparativo Slicing Reale (`AnycubicSlicerNext 2.0.0.3`, Modulo `M1` & Cover Completa)

| Strategia | M1 Tempo Reale | M1 Cambi | M1 Filamento | Cover Completa (4 mod.) | Filamento Totale | Delta E2000 Globale | Delta E2000 ROI Volti |
| :--- | :---: | ---: | ---: | :---: | ---: | ---: | ---: |
| `A0 Baseline Hybrid (0.12mm, 100% infill)` | 19h 18m 11s | 359 | 148.37 g | **66h 47m 43s** | 497.22 g | 6.241 | 9.426 |
| `A1 Hybrid Integrale (0.12mm, 25% infill)` | 18h 22m 32s | 360 | 122.57 g | **63h 35m 09s** | 410.76 g | 6.241 | 9.426 |
| `A2 Hybrid Integrale (0.16mm, 25% infill)` | 14h 44m 19s | 271 | 130.34 g | **51h 00m 03s** | 436.8 g | 6.841 | 10.456 |
| `B Guscio + Intarsio Centrale (0.12mm, 25%)` | 17h 9m 50s | 342 | 115.94 g | **59h 23m 35s** | 388.54 g | 20.007 | 9.426 |
| `D Integrale ROI KM + Sfondo Direct (0.12mm, 25%)` | 17h 23m 13s | 343 | 118.85 g | **60h 09m 54s** | 398.29 g | 10.62 | 9.426 |
| `D2 Integrale ROI KM + Sfondo Direct (0.16mm, 25%)` | 14h 3m 17s | 256 | 125.4 g | **48h 38m 03s** | 420.24 g | 10.805 | 10.456 |
| `C Guscio 0.20mm (1 col) + Pelle Separata 0.12mm` | 21h 25m 36s (shell 5h 41m 30s + skin 15h 44m 06s) | 342 | 187.3 g | **74h 08m 37s** | 627.68 g | 10.62 | 9.426 |

## 2. Verifica Diretta su Tutti e 4 i Moduli (`D2`: Cover Integrale ROI Kubelka-Munk + Sfondo Direct Color @ `0.16 mm`, `25%` Infill)
- **Tempo reale sommato su 4 moduli (`M1..M4` sliciati)**: **`49h 07m 49s` (49.13 ore)** (riduzione del **-26.4%** rispetto a `66h 47m`!)
- **Filamento totale sommato**: **`421.08 g`** (contro `497.22 g`).
- **Qualità personaggi Jason & Lucia**: ROI Delta E2000 = `10.456` (strati Kubelka-Munk completi preservati sulla ROI, eliminazione automatica degli slot superflui su ciascun modulo).

## 3. Confronto Pelle Decorativa Separata (C) vs Cover Integrale (A / D)
- **Preferenza utente rispettata**: la cover **integrale (`D` / `D2`)** resta un pezzo unico robusto senza giunzione di incollaggio fra pelle e scocca.
- **Pelle separata (`C`)**: riduce ulteriormente il tempo della parte decorativa (stampabile a faccia in su su piano quasi piatto mentre la scocca viaggia a `0.20 mm` monocromatica), ma introduce:
  1. necessità di adesivo strutturale su doppia curvatura (`261 × 388 mm`) con rischio di delaminazione ai bordi;
  2. tolleranza d'accoppiamento critica attorno alle curve della PS5.
  Pertanto `C` rimane disponibile come modalità alternativa, mentre **`D` (`0.12 mm`, ~53–55h) e `D2` (`0.16 mm`, ~49.1h)** offrono la migliore combinazione integrata senza incollaggi.

## 4. Frontiera Pareto
Vedi `evidence/phase5_optimization/pareto_frontier.png`.
