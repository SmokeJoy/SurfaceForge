"""Project serialization (.sfproj.json) for SurfaceForge Studio v0.2 Beta Candidate (0.7.1b1)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any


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
class StudioProject:
    name: str = "Untitled SurfaceForge Project"
    version: str = "0.7.1b1"
    model_path: str = ""
    image_path: str = ""
    decorable_axis: str = "+Z"  # "+Z" | "+X" | "-Z" | "-X" | "+Y" | "-Y" | "cylindrical_radial"
    image_offset_xy: list[float] = field(default_factory=lambda: [0.0, 0.0])
    image_scale: float = 1.0
    image_rotation_deg: float = 0.0
    quality_preset: str = "BALANCED"  # FAST | BALANCED | ULTRA_DETAIL
    optical_mode: str = "hybrid_adaptive_roi"  # direct | optical_conformal | hybrid | hybrid_adaptive_roi | direct_bg_optical_roi
    use_nondestructive_engine: bool = True
    allow_destructive_preview_fallback: bool = False
    preserve_physical_ace_slots: bool = True
    min_structural_wall_mm: float = 1.60
    protected_boxes: list[list[list[float]]] = field(default_factory=list)
    nozzle_mm: float = 0.4
    layer_height_mm: float = 0.12
    infill_density: str = "25%"
    auto_split_kobra3: bool = True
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
            filaments=fils,
            notes="Demo SurfaceForge Studio v0.2 Beta Candidate. Motore booleano non-distruttivo attivo; parametri filamenti simulated fino a misura reale Coupon V1/V2.",
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "StudioProject":
        data = dict(raw)
        valid_f = FilamentSlotConfig.__dataclass_fields__
        fils = [
            FilamentSlotConfig(**{k: v for k, v in f.items() if k in valid_f})
            for f in data.pop("filaments", [])
        ]
        return cls(filaments=fils, **{k: v for k, v in data.items() if k in cls.__dataclass_fields__})

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return out

    @classmethod
    def load(cls, path: str | Path) -> "StudioProject":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(raw)
