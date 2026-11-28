"""Verify all 7 generalist CAD fixtures through SurfaceForge's non-destructive engine."""
from __future__ import annotations

import json
import time
from pathlib import Path

import manifold3d as m3d
import numpy as np
from PIL import Image, ImageDraw

from engine.export.threemf import MaterialSpec, export_multimaterial_3mf, validate_3mf_archive
from engine.geometry.general_fixtures import ALL_FIXTURE_NAMES, build_fixture
from engine.geometry.nondestructive_engine import (
    apply_nondestructive_surface_painting,
    trimesh_to_manifold,
)
from engine.optics.multifilament import default_vice_city_8_palette


def _make_artwork(seed_label: str) -> Image.Image:
    im = Image.new("RGB", (192, 144), (242, 138, 178))
    dr = ImageDraw.Draw(im)
    for x in range(192):
        r = int(242 - 0.8 * x)
        g = int(100 + 0.5 * x)
        b = int(185 + 0.25 * x)
        dr.line([(x, 0), (x, 143)], fill=(max(0, min(255, r)), max(0, min(255, g)), max(0, min(255, b))))
    dr.ellipse([52, 28, 140, 116], fill=(245, 224, 90), outline=(22, 22, 28), width=4)
    return im


def main() -> None:
    filaments = default_vice_city_8_palette()
    out_dir = Path("evidence/phase6_general_fixtures")
    out_dir.mkdir(parents=True, exist_ok=True)
    img = _make_artwork("general")

    results: list[dict] = []
    for name in ALL_FIXTURE_NAMES:
        fx = build_fixture(name)
        orig_mf = trimesh_to_manifold(fx.mesh)
        t0 = time.perf_counter()
        res = apply_nondestructive_surface_painting(
            fx.mesh,
            img,
            filaments,
            paint_mask=fx.paint_mask,
            protected_mask=fx.protected_mask,
            optical_model="kubelka_munk",
            matching_mode="hybrid_adaptive_roi",
            layer_height_mm=0.12,
            max_top_layers=4,
            nx=64,
            ny=48,
            orig_manifold=orig_mf,
        )
        elapsed_s = round(time.perf_counter() - t0, 4)

        protected_retention = 1.0
        if fx.protected_test_cutter is not None:
            orig_prot = orig_mf ^ fx.protected_test_cutter
            out_union = res.core_manifold
            for mmf in res.material_manifolds.values():
                out_union = out_union + mmf
            out_prot = out_union ^ fx.protected_test_cutter
            if orig_prot.volume() > 1e-6:
                protected_retention = float(out_prot.volume() / orig_prot.volume())

        # Export printable sample .3mf for key generalist fixtures
        threemf_valid = None
        if name in {"cylinder", "plate_with_holes", "undercut_bracket"}:
            parts = []
            for pname, (mm, f_idx) in res.meshes.items():
                fil = filaments[f_idx]
                parts.append((f"{pname}_{fil.name}", mm, MaterialSpec(fil.name, fil.rgb, f_idx + 1)))
            p3mf = out_dir / f"{name}_nondestructive.3mf"
            export_multimaterial_3mf(parts, p3mf)
            threemf_valid = validate_3mf_archive(p3mf).get("valid", False)

        all_wt = all(mm.is_watertight for mm, _ in res.meshes.values())
        max_ov = max(
            float(res.collision_audit["max_core_material_overlap_mm3"]),
            float(res.collision_audit["max_material_material_overlap_mm3"]),
        )
        thin_fb_cells = int(res.thickness_audit["thin_wall_fallback_cells"])
        row = {
            "fixture": name,
            "description": fx.description,
            "paint_mode": fx.paint_mask.mode,
            "elapsed_s": elapsed_s,
            "all_watertight": all_wt,
            "volume_conservation_error_pct": res.collision_audit["volume_conservation_error_pct"],
            "overlap_volume_mm3": max_ov,
            "protected_retention": round(protected_retention, 6),
            "thin_wall_fallback_cells": thin_fb_cells,
            "n_material_volumes": len(res.material_manifolds),
            "mean_de2000": res.metrics["mean_delta_e_2000"],
            "threemf_sample_valid": threemf_valid,
            "pass": bool(
                all_wt
                and res.collision_audit["collision_free_and_complementary"]
                and protected_retention >= 0.995
            ),
        }
        results.append(row)
        print(f"[FIXTURE {name}] watertight={all_wt} err_pct={row['volume_conservation_error_pct']} overlap={max_ov} prot_ret={row['protected_retention']} thin_fb={thin_fb_cells} pass={row['pass']}")

    summary = {
        "n_fixtures": len(results),
        "n_passed": sum(1 for r in results if r["pass"]),
        "results": results,
    }
    (out_dir / "fixtures_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    assert summary["n_passed"] == summary["n_fixtures"], "Not all generalist fixtures passed!"


if __name__ == "__main__":
    main()
