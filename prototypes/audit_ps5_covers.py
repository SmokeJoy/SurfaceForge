"""Read-only geometric & printability audit of reconstructed cover OBJ meshes.

NEVER modifies or writes into SURFACEFORGE_LOCAL_CAD_DIR.
Analyzes bounding dimensions, triangle/vertex counts, watertightness, wall thickness
distribution via ray casting, normal distribution, single-valued heightfield coverage
along candidate projection axes, and split feasibility for Kobra 3 (250x250x260 mm).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parent.parent
PS5_DIR = Path(os.environ.get("SURFACEFORGE_LOCAL_CAD_DIR", "local_private_cad"))
OUT_JSON_DIR = ROOT / "evidence" / "ps5_audit"
OUT_DOC = ROOT / "docs" / "specifications" / "PS5_COVER_AUDIT.md"

TARGET_OBJS = [
    "Cover_Disc_Inferiore_mm.obj",
    "Cover_Disc_Superiore_mm.obj",
    "Cover_Opposta_Inferiore_mm.obj",
    "Cover_Opposta_Superiore_mm.obj",
]
KOBRA_BED = (250.0, 250.0, 260.0)


def _ray_audit(mesh: trimesh.Trimesh, axis_idx: int = 0, sample_step_mm: float = 12.0) -> dict[str, object]:
    """Cast bidirectional rays along axis_idx to test heightfield suitability and local wall thickness."""
    bmin, bmax = mesh.bounds
    other = [i for i in range(3) if i != axis_idx]
    u_vals = np.arange(bmin[other[0]] + 4.0, bmax[other[0]] - 4.0, sample_step_mm)
    v_vals = np.arange(bmin[other[1]] + 4.0, bmax[other[1]] - 4.0, sample_step_mm)
    if len(u_vals) == 0 or len(v_vals) == 0:
        return {"samples": 0}

    uu, vv = np.meshgrid(u_vals, v_vals)
    origins = np.zeros((uu.size, 3), dtype=np.float64)
    origins[:, other[0]] = uu.ravel()
    origins[:, other[1]] = vv.ravel()
    origins[:, axis_idx] = bmax[axis_idx] + 20.0

    dirs = np.zeros_like(origins)
    dirs[:, axis_idx] = -1.0

    locs, idx_ray, idx_tri = mesh.ray.intersects_location(origins, dirs, multiple_hits=True)
    if len(locs) == 0:
        return {"samples": int(len(origins)), "hit_rays": 0}

    # Group hits per ray
    from collections import defaultdict

    ray_hits: dict[int, list[tuple[float, int]]] = defaultdict(list)
    for loc, r_id, t_id in zip(locs, idx_ray, idx_tri):
        ray_hits[int(r_id)].append((float(loc[axis_idx]), int(t_id)))

    thicknesses = []
    hit_counts = []
    outer_cos = []
    f_normals = mesh.face_normals
    for r_id, hits in ray_hits.items():
        # Sort descending along axis_idx (outermost hit first when casting from +axis)
        hits_sorted = sorted(hits, key=lambda h: h[0], reverse=True)
        hit_counts.append(len(hits_sorted))
        top_t = hits_sorted[0][1]
        outer_cos.append(abs(float(f_normals[top_t, axis_idx])))
        if len(hits_sorted) >= 2:
            # First wall thickness = entry - exit
            t_wall = hits_sorted[0][0] - hits_sorted[1][0]
            if 0.05 < t_wall < 30.0:
                thicknesses.append(t_wall)

    hit_counts_arr = np.asarray(hit_counts)
    simple_two_hit = int(np.sum(hit_counts_arr == 2))
    multi_hit = int(np.sum(hit_counts_arr > 2))

    return {
        "axis": ["X", "Y", "Z"][axis_idx],
        "rays_cast": int(len(origins)),
        "hit_rays": len(ray_hits),
        "simple_2_hit_pct": round(100.0 * simple_two_hit / max(1, len(ray_hits)), 1),
        "multi_hit_overhang_pct": round(100.0 * multi_hit / max(1, len(ray_hits)), 1),
        "outer_normal_cos_min": round(float(np.min(outer_cos)), 3) if outer_cos else None,
        "outer_normal_cos_median": round(float(np.median(outer_cos)), 3) if outer_cos else None,
        "wall_thickness_p10_mm": round(float(np.percentile(thicknesses, 10)), 2) if thicknesses else None,
        "wall_thickness_median_mm": round(float(np.median(thicknesses)), 2) if thicknesses else None,
        "wall_thickness_p90_mm": round(float(np.percentile(thicknesses, 90)), 2) if thicknesses else None,
    }


def main() -> None:
    OUT_JSON_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DOC.parent.mkdir(parents=True, exist_ok=True)

    results = {"source_dir": str(PS5_DIR), "kobra3_volume_mm": list(KOBRA_BED), "parts": {}}
    for fname in TARGET_OBJS:
        fpath = PS5_DIR / fname
        if not fpath.is_file():
            results["parts"][fname] = {"exists": False}
            continue
        mesh = trimesh.load(fpath, force="mesh")
        ext = mesh.extents
        fits_single = bool(
            sorted(ext)[0] <= KOBRA_BED[0]
            and sorted(ext)[1] <= KOBRA_BED[1]
            and sorted(ext)[2] <= KOBRA_BED[2]
        )
        # Check heightfield suitability along X (thickness axis of cover) and Y
        ray_x = _ray_audit(mesh, axis_idx=0, sample_step_mm=14.0)
        ray_y = _ray_audit(mesh, axis_idx=1, sample_step_mm=14.0)
        comps = len(mesh.split(only_watertight=False))

        results["parts"][fname] = {
            "exists": True,
            "vertices": int(len(mesh.vertices)),
            "faces": int(len(mesh.faces)),
            "components": int(comps),
            "is_watertight": bool(mesh.is_watertight),
            "is_winding_consistent": bool(mesh.is_winding_consistent),
            "volume_cm3": round(float(mesh.volume) / 1000.0, 2) if mesh.is_watertight else None,
            "bounds_min_mm": [round(float(v), 2) for v in mesh.bounds[0]],
            "bounds_max_mm": [round(float(v), 2) for v in mesh.bounds[1]],
            "extents_mm": [round(float(v), 2) for v in ext],
            "fits_kobra3_part_alone": fits_single,
            "ray_along_X": ray_x,
            "ray_along_Y": ray_y,
        }

    # Check assembly JSON if available
    asm_path = PS5_DIR / "assembly.json"
    if asm_path.is_file():
        asm = json.loads(asm_path.read_text(encoding="utf-8"))
        results["assembly_summary"] = [
            {
                "name": c["name"],
                "dimensions_mm": [round(v, 2) for v in c["dimensions_mm"]],
                "fused_decoration_present": c.get("fused_decoration_present"),
                "fit_rms_seam_mm": round(c["fit"]["rms_sampled_seam_mm"], 4),
            }
            for c in asm.get("covers", [])
        ]

    (OUT_JSON_DIR / "ps5_audit.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Write Markdown specification doc
    lines = [
        "# PS5_COVER_AUDIT.md — Audit Read-Only Cover PS5 (Priorità 6)",
        "",
        f"Sorgente (sola lettura): `{PS5_DIR}`",
        f"Volume utile Kobra 3: `{KOBRA_BED[0]} × {KOBRA_BED[1]} × {KOBRA_BED[2]} mm`",
        "",
        "## 1. Ispezione Mesh Ricostruite (`_mm.obj`)",
        "",
        "| Parte | Triangoli | Dimensioni X × Y × Z (mm) | Watertight | Entra singola in Kobra 3? | Spessore parete mediano (mm) | Single-2-hit lungo X (%) |",
        "| :--- | ---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for fname, info in results["parts"].items():
        if not info.get("exists"):
            lines.append(f"| `{fname}` | — | mancante | — | — | — | — |")
            continue
        ext = info["extents_mm"]
        rx = info["ray_along_X"]
        lines.append(
            f"| `{fname}` | {info['faces']:,} | `{ext[0]} × {ext[1]} × {ext[2]}` | "
            f"{'PASS' if info['is_watertight'] else 'NO'} | "
            f"{'SÌ' if info['fits_kobra3_part_alone'] else 'NO'} | "
            f"{rx.get('wall_thickness_median_mm', 'N/A')} | "
            f"{rx.get('simple_2_hit_pct', 'N/A')}% |"
        )
    lines += [
        "",
        "## 2. Analisi Geometrica & Strategia di Proiezione",
        "- Le due cover complete misurano ~`388 mm` in altezza (Z) e ~`261 mm` in larghezza (Y), ma nel dataset `09_fusion_ready/PS5_user_covers/` sono **già suddivise in due parti** (`Inferiore` ~`205 mm` Z, `Superiore` ~`183 mm` Z).",
        "- Ciascuna delle due metà ha ancora ampiezza `Y ≈ 260–261 mm` vs piatto Kobra 3 `250 × 250 mm` (diagonale XY del piatto = `353.5 mm`, ma con spessore Z/X combinato occorre verificare l'ingombro diagonale o prevedere uno split in 3–4 moduli per cover).",
        "- **Valutazione Heightfield**: le percentuali di `multi_hit_overhang_pct` lungo X rivelano la presenza delle nervature/clip interne di aggancio sul lato posteriore della scocca. Pertanto la **superficie esterna decorabile** è quasi single-valued dal lato esterno (+X o -X a seconda del guscio), MA le clip interne richiedono di **non** usare un semplice heightfield globale passante: occorre estrarre/separare il guscio esterno decorabile (depth masking / shell extraction stile `stackforge` o ray-casting solo sul primo hit esterno) preservando intatte le clip posteriori (**MODE E**).",
    ]
    OUT_DOC.write_text("\n".join(lines), encoding="utf-8")
    print(f"PS5 audit saved to {OUT_JSON_DIR / 'ps5_audit.json'} and {OUT_DOC}")


if __name__ == "__main__":
    main()
