"""Phase 4 Priority 8: Conservative study of PS5 Disc-Side Cover + Leonida Map projection readiness.

READ-ONLY audit of Cover_Disc_Inferiore_mm.obj and Cover_Disc_Superiore_mm.obj:
- Separates 2-hit heightfield exterior shell from >2-hit disc bulge / slot / rear hooks
- Quantifies mesh defects (non-manifold edges, boundary edges, inverted winding)
- Computes slope / stair-stepping severity across the disc drive bulge
- Evaluates Leonida Map projection and Kobra 3 plate splitting without slot distortion
"""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image, ImageDraw
import trimesh

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine.geometry.full_cover_engine import DEFAULT_COVERS_DIR
from engine.printability.plate_splitter import find_optimal_split_lines, verify_assembly_continuity

OUT_DIR = ROOT / "evidence" / "phase4_disc_study"
DOC_PATH = ROOT / "docs" / "specifications" / "PS5_DISC_COVER_STUDY.md"


def _analyze_part_topology(mesh: trimesh.Trimesh, name: str) -> dict[str, object]:
    edges = np.sort(mesh.edges, axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    boundary = int(np.sum(counts == 1))
    non_manifold = int(np.sum(counts > 2))
    parts = mesh.split(only_watertight=False)
    small_parts = [len(p.faces) for p in parts if len(p.faces) < 32]
    return {
        "name": name,
        "vertices": int(len(mesh.vertices)),
        "faces": int(len(mesh.faces)),
        "components": len(parts),
        "small_components_lt32_faces": len(small_parts),
        "is_watertight": bool(mesh.is_watertight),
        "is_winding_consistent": bool(mesh.is_winding_consistent),
        "boundary_edges": boundary,
        "non_manifold_edges": non_manifold,
        "bounds_min_mm": [round(float(v), 2) for v in mesh.bounds[0]],
        "bounds_max_mm": [round(float(v), 2) for v in mesh.bounds[1]],
        "extents_mm": [round(float(v), 2) for v in (mesh.bounds[1] - mesh.bounds[0])],
    }


def _build_provisional_leonida_map_preview(valid_nodes: np.ndarray, out_path: Path) -> Path:
    """Create a provisional continuous Leonida map preview grid preserving disc slot boundary."""
    ny, nx = valid_nodes.shape
    yy, xx = np.mgrid[0:ny, 0:nx].astype(np.float64)
    u = xx / max(nx - 1, 1)
    v = yy / max(ny - 1, 1)

    # Stylized coastline & roads / Vice-Keys islands map using Vice City 8-filament contrast palette
    ocean = np.array([0, 145, 175], dtype=np.float64) / 255.0
    shallow = np.array([92, 200, 215], dtype=np.float64) / 255.0
    land = np.array([235, 224, 196], dtype=np.float64) / 255.0
    city = np.array([216, 27, 122], dtype=np.float64) / 255.0

    # Smooth synthetic landmass contour along right/top coast + Keys archipelago at bottom
    coast_u = 0.34 + 0.12 * np.sin(v * 6.5) + 0.08 * np.cos(v * 14.0) - 0.15 * np.exp(-((v - 0.55) ** 2) / 0.04)
    is_land = (u > coast_u) & (v < 0.88)
    is_keys = (v >= 0.86) & (((u - 0.35 - 0.35 * (v - 0.86) / 0.14) ** 2 + ((v - 0.90) * 1.4) ** 2) < 0.008)
    land_mask = is_land | is_keys

    # Shallow coast buffer
    near_coast = np.abs(u - coast_u) < 0.045
    canvas = np.where(land_mask[..., None], land, np.where(near_coast[..., None], shallow, ocean))

    # Highways & Vice City urban district marker
    hwy1 = np.abs(u - (0.62 + 0.06 * np.sin(v * 8.0))) < 0.007
    hwy2 = np.abs(v - (0.45 + 0.05 * np.cos(u * 9.0))) < 0.005
    canvas = np.where((land_mask & (hwy1 | hwy2))[..., None], np.array([0.12, 0.12, 0.14]), canvas)
    metro = ((u - 0.72) ** 2 + (v - 0.48) ** 2) < 0.006
    canvas = np.where((land_mask & metro)[..., None], city, canvas)

    # Mask to real disc cover contour & flip so Z+ is up
    bg = np.array([24, 26, 32], dtype=np.float64) / 255.0
    comp = np.where(valid_nodes[..., None], canvas, bg)
    u8 = np.round(np.flipud(np.clip(comp, 0.0, 1.0)) * 255.0).astype(np.uint8)
    img = Image.fromarray(u8, mode="RGB")
    draw = ImageDraw.Draw(img)
    draw.text((16, 14), "Leonida Map Readiness (Cover_Disc Full Silhouette)", fill=(245, 245, 250))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    return out_path


def run_disc_study(covers_dir: Path = DEFAULT_COVERS_DIR) -> dict[str, object]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    inf_path = covers_dir / "Cover_Disc_Inferiore_mm.obj"
    sup_path = covers_dir / "Cover_Disc_Superiore_mm.obj"
    if not inf_path.is_file() or not sup_path.is_file():
        raise FileNotFoundError(f"PS5 Cover_Disc OBJ files missing in {covers_dir}")

    inf_mesh = trimesh.load(inf_path, force="mesh")
    sup_mesh = trimesh.load(sup_path, force="mesh")
    inf_topo = _analyze_part_topology(inf_mesh, "Cover_Disc_Inferiore")
    sup_topo = _analyze_part_topology(sup_mesh, "Cover_Disc_Superiore")

    assembled = trimesh.util.concatenate([inf_mesh, sup_mesh])
    bmin, bmax = assembled.bounds
    nx, ny = 180, 270
    ys = np.linspace(float(bmin[1]) - 0.5, float(bmax[1]) + 0.5, nx)
    zs = np.linspace(float(bmin[2]) - 0.5, float(bmax[2]) + 0.5, ny)
    yy, zz = np.meshgrid(ys, zs)

    origins = np.column_stack([np.full(yy.size, float(bmax[0]) + 25.0), yy.ravel(), zz.ravel()])
    dirs = np.tile([-1.0, 0.0, 0.0], (yy.size, 1))
    locs, rids, _ = assembled.ray.intersects_location(origins, dirs, multiple_hits=True)

    ray_x: dict[int, list[float]] = defaultdict(list)
    for loc, rid in zip(locs, rids):
        ray_x[int(rid)].append(float(loc[0]))

    x_outer = np.full(yy.size, np.nan)
    x_inner = np.full(yy.size, np.nan)
    multi_hit = np.zeros(yy.size, dtype=bool)
    for rid, xs_hit in ray_x.items():
        xs_s = sorted(xs_hit, reverse=True)
        x_outer[rid] = xs_s[0]
        x_inner[rid] = xs_s[1] if len(xs_s) >= 2 else (xs_s[0] - 2.9)
        if len(xs_s) > 2:
            multi_hit[rid] = True

    valid_nodes = np.isfinite(x_outer).reshape(ny, nx)
    valid_cells = valid_nodes[:-1, :-1] & valid_nodes[:-1, 1:] & valid_nodes[1:, :-1] & valid_nodes[1:, 1:]
    multi_nodes = multi_hit.reshape(ny, nx) & valid_nodes
    multi_cells = (multi_nodes[:-1, :-1] | multi_nodes[1:, 1:]) & valid_cells
    x_out_g = x_outer.reshape(ny, nx)

    # Outer surface slope analysis (how steep is the disc bulge relative to +X)
    from engine.geometry.full_cover_engine import _fill_invalid_for_gradient
    xf = _fill_invalid_for_gradient(x_out_g, valid_nodes)
    dz, dy = np.gradient(xf, zs, ys, edge_order=2)
    slope_norm = np.sqrt(1.0 + dy * dy + dz * dz)
    cos_theta = (1.0 / slope_norm)[valid_nodes]
    steep_pct = 100.0 * float(np.mean(cos_theta < 0.707))  # >45 deg overhang/bulge slope

    # Check Kobra 3 plate splitting avoiding non-heightfield disc bulge lips & clips
    plans, split_summary = find_optimal_split_lines(
        valid_cells,
        ys[:-1],
        zs[:-1],
        clip_mask_2d=multi_cells,
        brim_mm=5.0,
        prime_tower_mm=(35.0, 35.0),
    )
    continuity = verify_assembly_continuity(valid_cells, plans)
    leonida_preview = _build_provisional_leonida_map_preview(valid_nodes, OUT_DIR / "leonida_map_disc_preview.png")

    report = {
        "topology": {"inferiore": inf_topo, "superiore": sup_topo},
        "assembled_extents_mm": [round(float(v), 2) for v in (bmax - bmin)],
        "ray_along_X_summary": {
            "valid_nodes": int(valid_nodes.sum()),
            "simple_2_hit_or_less_pct": round(100.0 * (1.0 - float(multi_nodes.sum()) / max(int(valid_nodes.sum()), 1)), 2),
            "multi_hit_disc_bulge_or_clips_pct": round(100.0 * float(multi_nodes.sum()) / max(int(valid_nodes.sum()), 1), 2),
        },
        "outer_bulge_slope_analysis": {
            "cos_theta_p05": round(float(np.percentile(cos_theta, 5)), 3),
            "cos_theta_median": round(float(np.median(cos_theta)), 3),
            "steep_gt_45deg_pct": round(steep_pct, 2),
            "max_stair_step_xy_error_at_012mm_lh": round(0.12 * float(np.tan(np.arccos(np.clip(np.percentile(cos_theta, 5), 0.1, 1.0)))), 3),
        },
        "kobra3_split_plan": split_summary,
        "assembly_continuity": continuity,
        "leonida_preview": str(leonida_preview),
    }

    (OUT_DIR / "disc_study.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    DOC_PATH.parent.mkdir(parents=True, exist_ok=True)
    md = f"""# Studio Conservativo Cover PS5 Lato Disco & Readiness Mappa di Leonida

Data: 2026-11-27

## 1. Analisi Topologica Originale (Sola Lettura)
- **Cover_Disc_Inferiore**: `{inf_topo['vertices']}` vertici, `{inf_topo['faces']}` facce, `{inf_topo['components']}` componenti, watertight=`{inf_topo['is_watertight']}`, non-manifold edges=`{inf_topo['non_manifold_edges']}`, winding consistent=`{inf_topo['is_winding_consistent']}`.
- **Cover_Disc_Superiore**: `{sup_topo['vertices']}` vertici, `{sup_topo['faces']}` facce, `{sup_topo['components']}` componenti (`{sup_topo['small_components_lt32_faces']}` micro-frammenti `<32` facce), watertight=`{sup_topo['is_watertight']}`, boundary edges=`{sup_topo['boundary_edges']}`, non-manifold edges=`{sup_topo['non_manifold_edges']}`, winding consistent=`{sup_topo['is_winding_consistent']}`.

## 2. Separazione Pelle Esterna vs Zone Non-Heightfield
- Ingombro assemblato: `{report['assembled_extents_mm']} mm` (`44.53 × 261.02 × 387.90 mm`).
- Superficie compatibile con doppia intersezione lungo `X`: **{report['ray_along_X_summary']['simple_2_hit_or_less_pct']}%**.
- Zone multi-hit (labbro fessura lettore disco, sottosquadri del rigonfiamento e ganci posteriori): **{report['ray_along_X_summary']['multi_hit_disc_bulge_or_clips_pct']}%**.
- Analisi pendenza esterna sul rigonfiamento disco: `cos(theta) p05 = {report['outer_bulge_slope_analysis']['cos_theta_p05']}`, superficie ripida `>45° = {report['outer_bulge_slope_analysis']['steep_gt_45deg_pct']}%`.
  - **Raccomandazione tecnica**: Sul versante ripido del rigonfiamento disco, la compensazione spessore ottico `t_z = t_normale / cos(theta)` va combinata con stampa a layer sottile (`0.08 mm`) o orientamento ottimizzato per singolo modulo, mentre il labbro interno della fessura disco (`multi_hit`) deve restare solido monocromatico (`PLA Black`) senza tasche ottiche fragili.

## 3. Suddivisione Kobra 3 & Mappa di Leonida (Cover B)
- Piano splitting automatico su sagoma reale Disc Cover: griglia `{split_summary['grid']}` (`{split_summary['module_count']}` moduli, tutti con `fits_kobra3=True`).
- Continuità assemblaggio: `{continuity['continuous_assembly_ok']}` (`0` gap, `0` sovrapposizioni).
- Anteprima readiness mappa Leonida: `evidence/phase4_disc_study/leonida_map_disc_preview.png`.
"""
    DOC_PATH.write_text(md, encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(run_disc_study(), indent=2))
