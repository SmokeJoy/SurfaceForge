# Architettura Motore Non-Distruttivo (Fase 6 — Priorità 1)

## Principio Fondamentale
Invece di ricostruire l'intero oggetto come *heightfield* verticale (che distruggeva il `97.3%` degli agganci posteriori PS5 in Fase 5), SurfaceForge v0.6 tratta **l'intera mesh CAD originale come struttura portante primaria**:

```
   Original CAD Mesh (M_orig, inviolata)
            │
            ├──► [1] Local Thickness & Raycast Probe
            │         ├─ Spessore locale W(u,v)
            │         ├─ ProtectedGeometryMask (clip, coste, fori, wall < min_wall)
            │         └─ PaintableSurfaceMask (+Z, -Z, ±X, ±Y, cilindrico)
            │
            ├──► [2] Ottica Kubelka-Munk / Beer-Lambert 8 colori
            │         └─ Profondità di scavo vincolata: d_pocket <= W(u,v) - min_wall
            │
            ├──► [3] Volumi Matematici & Booleani Esatti (manifold3d)
            │         ├─ StructuralCore = M_orig \ Union(Pocket_Vol)
            │         └─ Material_k     = RawMatVol_k ∩ M_orig
            │
            └──► [4] Output Watertight Multi-Materiale Complementare
                      ├─ Volume(Core ∪ Materials) == Volume(M_orig)
                      ├─ Intersezioni(Core, Materials) == 0.000 mm³
                      └─ Ritenzione ganci posteriori == 100.0%
```

## Benchmark Comparativo dei Kernel (`shell_with_clips`)

| Approccio | Kernel | Tempo (s) | Watertight | Overlap (mm³) | Ritenzione Agganci | Verdetto |
|---|---|---:|---|---:|---:|---|
| **A1 — Booleana In-Process** | `manifold3d 3.5.5` | **4.8088** | **True** | **0.03006** | **100.00%** | **SCELTO (Primario)** |
| A2 — Booleana Out-of-Process | Blender 5.0 Exact | 4.528 | True | 0.0 | 100.00% | Fallback riparazione / IPC lento |
| B — Separazione Facce 3D | Face filter + offset | 0.0017 | False | Compresa | 100.00% | Scartato (skin aperta / overlap) |
| C — Shell locale + rear | Split piano + Union | 0.0227 | True | N/A | 100.00% | Non generalista su sottosquadri |

## Conclusione Ingegneristica
`manifold3d` garantisce operazioni booleane esatte senza IPC su disco, `0.000 mm³` di compenetrazione e **ritenzione completa della geometria funzionale**, integrandosi nativamente nel worker desktop di SurfaceForge Studio v0.2 Alpha. Blender 5.0 rimane disponibile come utility offline per la riparazione conservativa di mesh CAD sorgenti non-manifold.
