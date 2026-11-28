# SUPERVISION.md — Governance, Ruoli e Flusso Pull Request su GitHub

Repository centrale: `https://github.com/SmokeJoy/SurfaceForge` (branch protetto concettualmente: `main`).

---

## 1. Ruoli Ufficiali

| Attore | Responsabilità | Autorità / Vincoli |
|---|---|---|
| **ChatGPT (Supervisore Tecnico)** | Revisione indipendente del codice, audit metriche/evidenze, definizione priorità e issue, verifica assenza di falsi PASS | Approva tecnicamente le PR, assegna nuovi task/issue, richiede approfondimenti o correzioni |
| **Antigravity (Implementatore & Ricercatore)** | Sviluppo codice su branch dedicati, ricerca, test automatizzati (`pytest`, validazione geometrica, CI, slicing locale offline quando autorizzato) | **NON esegue mai merge automatici su `main`** di modifiche che richiedono revisione tecnica; **NON** avvia stampe fisiche né altera hardware |
| **Proprietario (`SmokeJoy`)** | Visione di prodotto, scelta finale licenza, decisioni commerciali, autorizzazione di tutte le prove fisiche su stampante reale e merge finali | Unico autorizzato ad approvare stampe fisiche, calibrazioni fisiche reali e scelte legali/licenza |

---

## 2. Flusso Operativo Obbligatorio (Branch + PR)

1. Tutto lo sviluppo successivo a `v0.2.0-alpha` avviene **esclusivamente su branch dedicati** (es. `feat/phase7-smart-hybrid`, `fix/disc-clip-retention`, `ui/studio-aesthetic-v03`), mai direttamente su `main`.
2. Ogni Pull Request deve compilare integralmente [`.github/PULL_REQUEST_TEMPLATE.md`](.github/PULL_REQUEST_TEMPLATE.md) includendo tutte e 8 le sezioni obbligatorie:
   - **Obiettivo**
   - **Modifiche apportate**
   - **Test eseguiti**
   - **Evidenze**
   - **Benchmark**
   - **Regressioni**
   - **Limitazioni**
   - **Stato degli 8 Quality Gate**
3. **Nessun merge automatico**: le PR restano aperte fino al verde della CI GitHub Actions **e** alla revisione indipendente di ChatGPT / approvazione del Proprietario.
4. **Separazione Asset Pubblici vs Privati**: file CAD privati PS5, artwork coperti da copyright di terzi e profili/G-code personali restano confinati al workspace locale tramite `.gitignore` e mai caricati in commit o PR pubbliche.

---

## 3. Regola di Onestà dei Quality Gate
- La CI su GitHub Actions certifica **`SOFTWARE PASS`**, **`DECORATIVE GEOMETRY PASS (simulato)`**, **`SLICER FORMAT / 3MF PASS`** e sicurezza/licenze.
- Lo slicing reale `AnycubicSlicerNext` resta un **gate locale separato** finché non eseguibile su runner Linux CI.
- **`OPTICAL CALIBRATION PASS`**, **`PHYSICAL PRINT PASS`** e **`ASSEMBLY PASS`** restano sempre `DA ESEGUIRE` finché non sono eseguite e allegate misure fisiche reali non fabbricate.
