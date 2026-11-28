"""Printability checks for Anycubic Kobra 3 (250x250x260 mm, 0.4 mm nozzle)."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import trimesh


@dataclass(frozen=True)
class PrinterProfile:
    """FDM printer build-volume and nozzle constraints."""

    name: str = "Anycubic Kobra 3 + 2x ACE Pro"
    bed_x_mm: float = 250.0
    bed_y_mm: float = 250.0
    max_z_mm: float = 260.0
    nozzle_mm: float = 0.40
    min_layer_height_mm: float = 0.08
    max_colors: int = 8


def check_meshes_printability(
    meshes: dict[str, trimesh.Trimesh],
    profile: PrinterProfile = PrinterProfile(),
    min_thickness_map_mm: np.ndarray | None = None,
) -> dict[str, object]:
    """Run deterministic geometric & printability checks on multi-material meshes."""
    all_bounds = np.vstack([m.bounds for m in meshes.values() if len(m.vertices) > 0])
    bb_min = all_bounds.min(axis=0)
    bb_max = all_bounds.max(axis=0)
    extents = bb_max - bb_min

    fits_bed = (
        extents[0] <= profile.bed_x_mm
        and extents[1] <= profile.bed_y_mm
        and extents[2] <= profile.max_z_mm
    )

    per_mesh = {}
    all_watertight = True
    all_positive_volume = True

    for name, m in meshes.items():
        wt = bool(m.is_watertight)
        wc = bool(m.is_winding_consistent)
        vol = float(m.volume)
        all_watertight = all_watertight and wt
        all_positive_volume = all_positive_volume and (vol > 0.0)
        per_mesh[name] = {
            "vertices": int(len(m.vertices)),
            "faces": int(len(m.faces)),
            "is_watertight": wt,
            "is_winding_consistent": wc,
            "volume_mm3": vol,
        }

    thickness_ok = True
    min_t = None
    if min_thickness_map_mm is not None:
        pos = min_thickness_map_mm[min_thickness_map_mm > 0]
        min_t = float(np.min(pos)) if pos.size > 0 else 0.0
        thickness_ok = min_t >= profile.min_layer_height_mm - 1e-6

    return {
        "printer": profile.name,
        "extents_mm": [float(x) for x in extents],
        "fits_build_volume": bool(fits_bed),
        "all_watertight": bool(all_watertight),
        "all_positive_volume": bool(all_positive_volume),
        "material_count": len(meshes),
        "within_max_colors": len(meshes) <= profile.max_colors,
        "min_positive_thickness_mm": min_t,
        "thickness_ge_min_layer": bool(thickness_ok),
        "meshes": per_mesh,
    }
