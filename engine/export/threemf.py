"""Multi-material 3MF exporter & structural validator compatible with Anycubic Slicer Next / OrcaSlicer."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET
import zipfile
import numpy as np
import trimesh


@dataclass(frozen=True)
class MaterialSpec:
    """Material slot definition for multi-extruder 3MF export."""

    name: str
    rgb: tuple[int, int, int]
    extruder: int = 1  # 1-based extruder slot (Anycubic ACE Pro 1..8)

    @property
    def hex_color(self) -> str:
        r, g, b = self.rgb
        return f"#{r:02X}{g:02X}{b:02X}FF"

    @property
    def hex_rgb(self) -> str:
        r, g, b = self.rgb
        return f"#{r:02X}{g:02X}{b:02X}"


def _format_vertices_and_triangles(mesh: trimesh.Trimesh) -> tuple[str, str]:
    v_lines = [f'          <vertex x="{v[0]:.15f}" y="{v[1]:.15f}" z="{v[2]:.15f}"/>' for v in mesh.vertices]
    t_lines = [f'          <triangle v1="{f[0]}" v2="{f[1]}" v3="{f[2]}"/>' for f in mesh.faces]
    return "\n".join(v_lines), "\n".join(t_lines)


def export_multimaterial_3mf(
    parts: list[tuple[str, trimesh.Trimesh, MaterialSpec]],
    output_path: str | Path,
    bed_center_xy: tuple[float, float] = (0.0, 0.0),
) -> Path:
    """Export multiple named meshes with distinct materials into a valid 3MF archive.

    Writes standard 3MF core model (``3D/3dmodel.model``) with ``basematerials``
    and per-object ``Metadata/model_settings.config`` (OrcaSlicer / Bambu / Anycubic
    Slicer Next compatible extruder mapping).
    """
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    # Compute assembly centroid for build transform
    all_bounds = np.vstack([m.bounds for _, m, _ in parts if len(m.vertices) > 0])
    center_xy = 0.5 * (all_bounds.min(axis=0)[:2] + all_bounds.max(axis=0)[:2])
    shift_x = float(bed_center_xy[0] - center_xy[0])
    shift_y = float(bed_center_xy[1] - center_xy[1])

    content_types = """<?xml version="1.0" encoding="UTF-8"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>
  <Default Extension="config" ContentType="text/xml"/>
</Types>
"""

    rels_xml = """<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Target="/3D/3dmodel.model" Id="rel-1" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>
</Relationships>
"""

    # Build basematerials
    base_lines = ['    <basematerials id="1">']
    for _, _, mat in parts:
        base_lines.append(f'      <base name="{mat.name}" displaycolor="{mat.hex_color}"/>')
    base_lines.append("    </basematerials>")

    # Build mesh objects (IDs start at 2)
    object_blocks: list[str] = []
    component_lines: list[str] = []
    config_part_blocks: list[str] = []

    for idx, (part_name, mesh, mat) in enumerate(parts):
        obj_id = idx + 2
        v_xml, t_xml = _format_vertices_and_triangles(mesh)
        object_blocks.append(
            f'    <object id="{obj_id}" name="{part_name}" type="model" pid="1" pindex="{idx}">\n'
            f"      <mesh>\n"
            f"        <vertices>\n{v_xml}\n        </vertices>\n"
            f"        <triangles>\n{t_xml}\n        </triangles>\n"
            f"      </mesh>\n"
            f"    </object>"
        )
        component_lines.append(f'        <component objectid="{obj_id}"/>')
        config_part_blocks.append(
            f'    <part id="{obj_id}" subtype="normal_part">\n'
            f'      <metadata key="name" value="{part_name}"/>\n'
            f'      <metadata key="extruder" value="{mat.extruder}"/>\n'
            f"    </part>"
        )

    assembly_id = len(parts) + 2
    model_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<model unit="millimeter" xml:lang="en-US" '
        'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">\n'
        '  <metadata name="Application">NoLimits3D SurfaceForge 0.1.0</metadata>\n'
        "  <resources>\n"
        + "\n".join(base_lines)
        + "\n"
        + "\n".join(object_blocks)
        + "\n"
        + f'    <object id="{assembly_id}" name="SurfaceForge_Assembly" type="model">\n'
        + "      <components>\n"
        + "\n".join(component_lines)
        + "\n      </components>\n"
        + "    </object>\n"
        + "  </resources>\n"
        + "  <build>\n"
        + f'    <item objectid="{assembly_id}" transform="1 0 0 0 1 0 0 0 1 {shift_x:.15f} {shift_y:.15f} 0"/>\n'
        + "  </build>\n"
        + "</model>\n"
    )

    model_settings_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        "<config>\n"
        f'  <object id="{assembly_id}">\n'
        '    <metadata key="name" value="SurfaceForge_Assembly"/>\n'
        '    <metadata key="extruder" value="1"/>\n'
        + "\n".join(config_part_blocks)
        + "\n  </object>\n"
        + "</config>\n"
    )

    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", rels_xml)
        zf.writestr("3D/3dmodel.model", model_xml)
        zf.writestr("Metadata/model_settings.config", model_settings_xml)

    return out


def validate_3mf_archive(path: str | Path) -> dict[str, object]:
    """Validate 3MF ZIP structure, XML well-formedness, and Trimesh reload."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"3MF file not found: {p}")

    with zipfile.ZipFile(p, "r") as zf:
        names = set(zf.namelist())
        required = {"[Content_Types].xml", "_rels/.rels", "3D/3dmodel.model"}
        missing = required - names
        if missing:
            raise ValueError(f"3MF missing required entries: {sorted(missing)}")

        model_bytes = zf.read("3D/3dmodel.model")
        root = ET.fromstring(model_bytes)
        ns = {"m": "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"}
        unit = root.attrib.get("unit")
        objects = root.findall(".//m:object", ns)
        mesh_objects = [o for o in objects if o.find("m:mesh", ns) is not None]

    loaded = trimesh.load(p, force="scene")
    geoms = loaded.geometry if isinstance(loaded, trimesh.Scene) else {"default": loaded}
    geom_stats = {}
    for gname, gmesh in geoms.items():
        geom_stats[gname] = {
            "vertices": int(len(gmesh.vertices)),
            "faces": int(len(gmesh.faces)),
            "is_watertight": bool(gmesh.is_watertight),
            "is_winding_consistent": bool(gmesh.is_winding_consistent),
            "volume_mm3": float(gmesh.volume),
        }

    return {
        "file": str(p),
        "size_bytes": p.stat().st_size,
        "unit": unit,
        "xml_mesh_objects": len(mesh_objects),
        "reloaded_geometries": len(geoms),
        "geometries": geom_stats,
    }
