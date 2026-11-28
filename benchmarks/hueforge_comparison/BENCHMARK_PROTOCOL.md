# Protocollo Benchmark Riproducibile: SurfaceForge vs HueForge

Questo protocollo fissa condizioni **identiche e verificabili** per confrontare oggettivamente un modello generato da SurfaceForge con un eventuale output ottenuto legittimamente da **HueForge** (senza MAI dichiarare superiorità senza misure reali sullo stesso target).

## Condizioni Fisse Standard
- **Immagine di riferimento**: `fixtures/SurfaceForge_Jason_Lucia_test.png` (`326×281` convertita a sRGB lineare per metriche oggettive)
- **Dimensioni fisiche**: `90.0 × 90.0 mm` (pannello piano/curvo confrontabile)
- **Filamenti**: `2` filamenti (`PLA Black #18181A`, `PLA White #F2F0EA`)
- **Nozzle**: `0.40 mm`
- **Altezza layer**: `0.08 mm` (primi layer solidi identici, strati traslucidi multipli di `0.08 mm`)
- **Condizioni di illuminazione per verifica ottica**: luce diffusa a `45°` bilaterale, acquisizione perpendicolare a `0°` con calibrazione neutro P0/P9

## Esecuzione
```powershell
# Solo baseline SurfaceForge riproducibile:
uv run python benchmarks/hueforge_comparison/run_hueforge_benchmark.py

# Confronto reale se si dispone di un render/foto/3MF HueForge legittimo:
uv run python benchmarks/hueforge_comparison/run_hueforge_benchmark.py --hueforge-image path/to/hueforge_preview.png --hueforge-3mf path/to/hueforge_export.3mf
```
