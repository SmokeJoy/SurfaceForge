"""Project serialization (.sfproj.json) for SurfaceForge Studio v0.2 Beta Candidate (0.7.1b1)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any

from engine.geometry.surface_selection import decode_face_ids_rle, encode_face_ids_rle


@dataclass
class FilamentSlotConfig:
    slot: int
    name: str
    rgb: list[int]
    td_mm: float
    material: str = "PLA"
    brand: str = "Generic"
    calibration_source: str = "simulated"


@dataclass
class DecorRegionProjectConfig:
    """Persisted arbitrary 3D surface selection & artwork configuration referencing mesh face IDs."""

    region_id: str = "reg_1"
    name: str = "Regione 1"
    face_ids: list[int] = field(default_factory=list)
    selection_mode: str = "patch"  # "patch" | "triangle" | "body" | "brush" | "lasso" | "axis_shortcut"
    angle_threshold_deg: float = 35.0
    projection_mode: str = "auto"  # "auto" | "planar_local" | "cylindrical_local"
    image_path: str = ""
    image_offset_xy: list[float] = field(default_factory=lambda: [0.0, 0.0])
    image_scale: float = 1.0
    image_rotation_deg: float = 0.0
    image_fit_mode: str = "contain"  # "contain" | "cover" | "stretch"
    image_crop_uv: list[float] = field(default_factory=lambda: [0.0, 0.0, 1.0, 1.0])
    roi_regions: list[dict[str, Any]] = field(default_factory=list)
    priority: int = 1
    enabled: bool = True


@dataclass
class StudioProject:
    name: str = "Untitled SurfaceForge Project"
    version: str = "0.7.1b1"
    model_path: str = ""
    mesh_sha256: str = ""
    image_path: str = ""
    decorable_axis: str = "+Z"  # Optional axis shortcut; arbitrary surfaces use decor_regions
    image_offset_xy: list[float] = field(default_factory=lambda: [0.0, 0.0])
    image_scale: float = 1.0
    image_rotation_deg: float = 0.0
    quality_preset: str = "BALANCED"  # FAST | BALANCED | ULTRA_DETAIL
    optical_mode: str = "hybrid_adaptive_roi"
    use_nondestructive_engine: bool = True
    allow_destructive_preview_fallback: bool = False
    preserve_physical_ace_slots: bool = True
    min_structural_wall_mm: float = 1.60
    protected_boxes: list[list[list[float]]] = field(default_factory=list)
    nozzle_mm: float = 0.4
    layer_height_mm: float = 0.12
    infill_density: str = "25%"
    auto_split_kobra3: bool = True
    export_mode: str = "integral"  # "integral" | "split_for_printer"
    printer_profile_name: str = "Anycubic Kobra 3"
    custom_printer_bed_xyz_mm: list[float] = field(default_factory=lambda: [255.0, 255.0, 260.0])
    custom_printer_border_mm: float = 2.5
    resolution_mm_per_px: float = 1.5
    max_grid_cells: int | None = None
    ram_budget_mb: int = 2048
    decor_regions: list[DecorRegionProjectConfig] = field(default_factory=list)
    region_overlap_policy: str = "reject"  # "reject" | "priority"
    selection_workflow_mode: str = "selected_surfaces"  # "selected_surfaces" | "legacy_axis"
    compute_backend: str = "gpu_auto"  # "gpu_auto" | "cpu_only"
    ram_preview_budget_gb: float = 8.0
    ram_final_budget_gb: float = 16.0
    ram_min_free_gb: float = 6.0
    vram_budget_gb: float = 6.0
    roi_regions: list[dict[str, Any]] = field(default_factory=list)
    roi_coord_space: str = "image"  # "image" | "uv_grid"
    smart_hybrid_profile: str = "SMART_QUALITY"
    smart_hybrid_swap_weight: float = 1.2
    smart_hybrid_bg_max_top_layers: int = 2
    output_dir: str = "evidence/studio_exports"
    filaments: list[FilamentSlotConfig] = field(default_factory=list)
    notes: str = ""
    last_metrics: dict[str, Any] = field(default_factory=dict)
    last_collision_audit: dict[str, Any] = field(default_factory=dict)
    last_thickness_audit: dict[str, Any] = field(default_factory=dict)
    last_slicer_report: dict[str, Any] = field(default_factory=dict)
    last_pareto_report: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def default_vice_city_8slot(cls) -> "StudioProject":
        from engine.optics.multifilament import default_vice_city_8_palette

        fils = [
            FilamentSlotConfig(
                slot=i + 1,
                name=f.name,
                rgb=list(f.rgb),
                td_mm=f.td_mm,
                material="PLA",
                brand="Generic/Unmeasured",
                calibration_source="simulated",
            )
            for i, f in enumerate(default_vice_city_8_palette())
        ]
        return cls(
            name="SurfaceForge Curved Shell Demo (Non-Destructive 8-Slot)",
            model_path="examples/shell_with_clips_fixture.stl",
            image_path="examples/demo_sunset_geometric_artwork.png",
            decorable_axis="+Z",
            quality_preset="BALANCED",
            use_nondestructive_engine=True,
            min_structural_wall_mm=1.60,
            selection_workflow_mode="legacy_axis",
            export_mode="split_for_printer",
            filaments=fils,
            notes="Demo SurfaceForge Studio v0.2 Beta Candidate. Motore booleano non-distruttivo attivo; parametri filamenti simulated fino a misura reale Coupon V1/V2.",
        )

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        compact_regions: list[dict[str, Any]] = []
        for r in data.get("decor_regions", []) or []:
            rc = dict(r)
            fids = [int(f) for f in (rc.get("face_ids") or [])]
            rc["face_ids_rle"] = encode_face_ids_rle(fids)
            if len(fids) > 5000:
                rc["face_ids"] = []
            compact_regions.append(rc)
        data["decor_regions"] = compact_regions
        return data

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "StudioProject":
        data = dict(raw)
        valid_f = FilamentSlotConfig.__dataclass_fields__
        fils = [
            FilamentSlotConfig(**{k: v for k, v in f.items() if k in valid_f})
            for f in data.pop("filaments", [])
        ]
        valid_r = DecorRegionProjectConfig.__dataclass_fields__
        regs = []
        for r in data.pop("decor_regions", []):
            rc = dict(r)
            rle = rc.get("face_ids_rle")
            if not rc.get("face_ids") and rle:
                rc["face_ids"] = decode_face_ids_rle(rle)
            regs.append(DecorRegionProjectConfig(**{k: v for k, v in rc.items() if k in valid_r}))
        return cls(filaments=fils, decor_regions=regs, **{k: v for k, v in data.items() if k in cls.__dataclass_fields__})

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: str | Path) -> "StudioProject":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(raw)
