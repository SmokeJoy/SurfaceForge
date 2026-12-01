"""Multi-material 3MF streaming exporter & low-memory validator compatible with Anycubic Slicer Next / OrcaSlicer."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET
import zipfile

import lxml.etree as LET
import numpy as np
import trimesh

_MODEL_NS = "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"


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


def _stream_write_vertices_and_triangles(writer, mesh: trimesh.Trimesh, *, chunk_rows: int = 40000) -> None:
    """Write <vertices> and <triangles> incrementally into an open text/binary ZIP stream."""
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)

    writer.write("      <mesh>\n        <vertices>\n")
    n_v = len(verts)
    for s0 in range(0, n_v, chunk_rows):
        s1 = min(n_v, s0 + chunk_rows)
        lines = [
            f'          <vertex x="{v[0]:.17g}" y="{v[1]:.17g}" z="{v[2]:.17g}"/>'
            for v in verts[s0:s1]
        ]
        writer.write("\n".join(lines))
        writer.write("\n")

    writer.write("        </vertices>\n        <triangles>\n")
    n_f = len(faces)
    for s0 in range(0, n_f, chunk_rows):
        s1 = min(n_f, s0 + chunk_rows)
        lines = [
            f'          <triangle v1="{int(f[0])}" v2="{int(f[1])}" v3="{int(f[2])}"/>'
            for f in faces[s0:s1]
        ]
        writer.write("\n".join(lines))
        writer.write("\n")
    writer.write("        </triangles>\n      </mesh>\n")


def export_multimaterial_3mf(
    parts: list[tuple[str, trimesh.Trimesh, MaterialSpec]],
    output_path: str | Path,
    bed_center_xy: tuple[float, float] = (0.0, 0.0),
) -> Path:
    """Export multiple named meshes with distinct materials into a valid 3MF archive using streaming I/O.

    Writes standard 3MF core model (``3D/3dmodel.model``) with ``basematerials``
    and per-object ``Metadata/model_settings.config`` (OrcaSlicer / Bambu / Anycubic
    Slicer Next compatible extruder mapping).
    """
    import io

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    all_bounds = np.vstack([m.bounds for _, m, _ in parts if len(m.vertices) > 0])
    center_xy = 0.5 * (all_bounds.min(axis=0)[:2] + all_bounds.max(axis=0)[:2])
    shift_x = float(bed_center_xy[0] - center_xy[0])
    shift_y = float(bed_center_xy[1] - center_xy[1])
    if abs(shift_x) < 1e-12:
        shift_x = 0.0
    if abs(shift_y) < 1e-12:
        shift_y = 0.0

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

    base_lines = ['    <basematerials id="1">']
    component_lines: list[str] = []
    config_part_blocks: list[str] = []
    for idx, (part_name, _mesh, mat) in enumerate(parts):
        obj_id = idx + 2
        base_lines.append(f'      <base name="{mat.name}" displaycolor="{mat.hex_color}"/>')
        component_lines.append(f'        <component objectid="{obj_id}"/>')
        config_part_blocks.append(
            f'    <part id="{obj_id}" subtype="normal_part">\n'
            f'      <metadata key="name" value="{part_name}"/>\n'
            f'      <metadata key="extruder" value="{mat.extruder}"/>\n'
            f"    </part>"
        )
    base_lines.append("    </basematerials>")
    assembly_id = len(parts) + 2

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
        zf.writestr("Metadata/model_settings.config", model_settings_xml)

        with zf.open("3D/3dmodel.model", "w") as raw_stream:
            writer = io.TextIOWrapper(raw_stream, encoding="utf-8", newline="\n")
            writer.write('<?xml version="1.0" encoding="UTF-8"?>\n')
            writer.write(
                '<model unit="millimeter" xml:lang="en-US" '
                f'xmlns="{_MODEL_NS}">\n'
            )
            writer.write('  <metadata name="Application">NoLimits3D SurfaceForge 0.7.1b1</metadata>\n')
            writer.write("  <resources>\n")
            writer.write("\n".join(base_lines) + "\n")
            for idx, (part_name, mesh, _mat) in enumerate(parts):
                obj_id = idx + 2
                writer.write(f'    <object id="{obj_id}" name="{part_name}" type="model" pid="1" pindex="{idx}">\n')
                _stream_write_vertices_and_triangles(writer, mesh)
                writer.write("    </object>\n")
            writer.write(f'    <object id="{assembly_id}" name="SurfaceForge_Assembly" type="model">\n')
            writer.write("      <components>\n")
            writer.write("\n".join(component_lines) + "\n")
            writer.write("      </components>\n")
            writer.write("    </object>\n")
            writer.write("  </resources>\n")
            writer.write("  <build>\n")
            writer.write(f'    <item objectid="{assembly_id}" transform="1 0 0 0 1 0 0 0 1 {shift_x:.17g} {shift_y:.17g} 0"/>\n')
            writer.write("  </build>\n")
            writer.write("</model>\n")
            writer.flush()
            writer.detach()

    return out


def _compact_mesh_integrity_stats(verts: np.ndarray, faces: np.ndarray) -> tuple[bool, bool, float]:
    """Verify edge watertightness & winding consistency using O(F) 1D int64 edge keys (minimal RAM)."""
    if len(verts) == 0 or len(faces) == 0:
        return False, False, 0.0
    n_v = int(len(verts))
    stride = n_v + 1

    # Signed mesh volume via vectorized cross-dot product
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    signed_vol = float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)

    e0 = faces[:, [0, 1, 2]].ravel()
    e1 = faces[:, [1, 2, 0]].ravel()
    lo = np.minimum(e0, e1)
    hi = np.maximum(e0, e1)
    undir_keys = lo.astype(np.int64) * stride + hi.astype(np.int64)
    undir_keys.sort()
    # Every edge in a closed 2-manifold must appear exactly twice
    if len(undir_keys) % 2 != 0:
        is_wt = False
    else:
        pairs_eq = np.all(undir_keys[0::2] == undir_keys[1::2])
        no_nonmanifold = len(undir_keys) <= 2 or bool(np.all(undir_keys[1:-1:2] != undir_keys[2::2]))
        is_wt = bool(pairs_eq and no_nonmanifold)

    # Winding consistency: every undirected edge must appear once in forward direction and once reversed
    fwd = e0 < e1
    fwd_keys = lo[fwd].astype(np.int64) * stride + hi[fwd].astype(np.int64)
    rev_keys = lo[~fwd].astype(np.int64) * stride + hi[~fwd].astype(np.int64)
    if len(fwd_keys) != len(rev_keys):
        is_wind = False
    else:
        fwd_keys.sort()
        rev_keys.sort()
        is_wind = bool(np.array_equal(fwd_keys, rev_keys))

    return is_wt, is_wind, signed_vol


def stream_parse_3mf_model(threemf_path: str | Path) -> dict[str, object]:
    """Stream-parse 3D/3dmodel.model using lxml.etree.iterparse with aggressive node clearing.

    Preserves full 3MF XML graph (<basematerials>, <object>, <components>, <build><item>,
    attribute metadata) while eliminating multi-GB ElementTree DOM explosions on 1M+ meshes.
    """
    p = Path(threemf_path)
    tag_prefix = f"{{{_MODEL_NS}}}"
    t_model = tag_prefix + "model"
    t_basemat = tag_prefix + "basematerials"
    t_base = tag_prefix + "base"
    t_object = tag_prefix + "object"
    t_mesh = tag_prefix + "mesh"
    t_vertices = tag_prefix + "vertices"
    t_vertex = tag_prefix + "vertex"
    t_triangles = tag_prefix + "triangles"
    t_triangle = tag_prefix + "triangle"
    t_components = tag_prefix + "components"
    t_component = tag_prefix + "component"
    t_build = tag_prefix + "build"
    t_item = tag_prefix + "item"

    unit: str | None = None
    basematerials: dict[str, list[dict[str, str]]] = {}
    objects: dict[str, dict[str, object]] = {}
    build_items: list[dict[str, str | None]] = []

    cur_bm_id: str | None = None
    cur_obj_id: str | None = None
    cur_verts: list[tuple[float, float, float]] = []
    cur_tris: list[tuple[int, int, int]] = []
    cur_comps: list[dict[str, str]] = []
    has_mesh = False
    has_components = False

    with zipfile.ZipFile(p, "r") as zf:
        with zf.open("3D/3dmodel.model", "r") as f_model:
            context = LET.iterparse(f_model, events=("start", "end"))
            for event, elem in context:
                tag = elem.tag
                if event == "start":
                    if tag == t_model and unit is None:
                        unit = elem.attrib.get("unit")
                    elif tag == t_basemat:
                        cur_bm_id = elem.attrib.get("id")
                        if cur_bm_id is not None:
                            basematerials[cur_bm_id] = []
                    elif tag == t_object:
                        cur_obj_id = elem.attrib.get("id")
                        cur_verts = []
                        cur_tris = []
                        cur_comps = []
                        has_mesh = False
                        has_components = False
                        if cur_obj_id is not None:
                            objects[cur_obj_id] = {
                                "id": cur_obj_id,
                                "name": elem.attrib.get("name", f"obj_{cur_obj_id}"),
                                "pid": elem.attrib.get("pid"),
                                "pindex": elem.attrib.get("pindex"),
                                "has_mesh": False,
                                "has_components": False,
                                "vertices": None,
                                "faces": None,
                                "components": [],
                            }
                    elif tag == t_mesh:
                        has_mesh = True
                    elif tag == t_components:
                        has_components = True
                else:  # "end"
                    if tag == t_vertex and cur_obj_id is not None:
                        cur_verts.append((
                            float(elem.attrib["x"]),
                            float(elem.attrib["y"]),
                            float(elem.attrib["z"]),
                        ))
                        elem.clear()
                        while elem.getprevious() is not None:
                            del elem.getparent()[0]
                    elif tag == t_triangle and cur_obj_id is not None:
                        cur_tris.append((
                            int(elem.attrib["v1"]),
                            int(elem.attrib["v2"]),
                            int(elem.attrib["v3"]),
                        ))
                        elem.clear()
                        while elem.getprevious() is not None:
                            del elem.getparent()[0]
                    elif tag == t_base and cur_bm_id is not None:
                        basematerials[cur_bm_id].append(dict(elem.attrib))
                        elem.clear()
                    elif tag == t_component and cur_obj_id is not None:
                        cur_comps.append({str(k): str(v) for k, v in elem.attrib.items()})
                        elem.clear()
                    elif tag == t_item:
                        build_items.append({
                            "objectid": elem.attrib.get("objectid"),
                            "transform": elem.attrib.get("transform"),
                        })
                        elem.clear()
                    elif tag in (t_vertices, t_triangles, t_mesh, t_components, t_basemat, t_build):
                        elem.clear()
                        while elem.getprevious() is not None:
                            del elem.getparent()[0]
                    elif tag == t_object:
                        if cur_obj_id is not None and cur_obj_id in objects:
                            rec = objects[cur_obj_id]
                            rec["has_mesh"] = has_mesh
                            rec["has_components"] = has_components
                            rec["components"] = list(cur_comps)
                            if has_mesh:
                                rec["vertices"] = np.asarray(cur_verts, dtype=np.float64) if cur_verts else np.zeros((0, 3), dtype=np.float64)
                                rec["faces"] = np.asarray(cur_tris, dtype=np.int64) if cur_tris else np.zeros((0, 3), dtype=np.int64)
                        cur_obj_id = None
                        cur_verts = []
                        cur_tris = []
                        cur_comps = []
                        elem.clear()
                        while elem.getprevious() is not None:
                            del elem.getparent()[0]

    return {
        "unit": unit,
        "basematerials": basematerials,
        "objects": objects,
        "build_items": build_items,
    }


def validate_3mf_archive(path: str | Path) -> dict[str, object]:
    """Validate 3MF ZIP structure, XML well-formedness, and streaming per-object geometry integrity."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"3MF file not found: {p}")

    with zipfile.ZipFile(p, "r") as zf:
        names = set(zf.namelist())
        required = {"[Content_Types].xml", "_rels/.rels", "3D/3dmodel.model"}
        missing = required - names
        if missing:
            raise ValueError(f"3MF missing required entries: {sorted(missing)}")

    parsed = stream_parse_3mf_model(p)
    objects: dict[str, dict[str, object]] = parsed["objects"]  # type: ignore[assignment]
    mesh_objects = [o for o in objects.values() if o["has_mesh"]]

    geom_stats: dict[str, dict[str, object]] = {}
    for obj in mesh_objects:
        gname = str(obj["name"])
        vs = obj["vertices"]
        fs = obj["faces"]
        assert isinstance(vs, np.ndarray) and isinstance(fs, np.ndarray)
        is_wt, is_wind, signed_vol = _compact_mesh_integrity_stats(vs, fs)
        geom_stats[gname] = {
            "vertices": int(len(vs)),
            "faces": int(len(fs)),
            "is_watertight": bool(is_wt),
            "is_winding_consistent": bool(is_wind),
            "volume_mm3": float(abs(signed_vol)),
        }

    return {
        "file": str(p),
        "size_bytes": p.stat().st_size,
        "unit": parsed["unit"],
        "xml_mesh_objects": len(mesh_objects),
        "reloaded_geometries": len(geom_stats),
        "geometries": geom_stats,
    }
