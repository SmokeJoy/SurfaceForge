"""Real quality presets (FAST, BALANCED, ULTRA_DETAIL) with measurable slicer/optical tradeoffs."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any


@dataclass(frozen=True)
class QualityPreset:
    name: str
    label: str
    layer_height_mm: float
    nozzle_mm: float
    infill_density: str
    optical_mode: str         # direct | optical_conformal | hybrid | hybrid_adaptive_roi | direct_bg_optical_roi
    max_top_layers: int
    selective_dither_de: float
    bg_max_top_layers: int
    max_bg_active_states: int
    prune_unused_module_slots: bool
    grid_pitch_target_mm: float
    description: str

    def with_overrides(self, **kwargs: Any) -> "QualityPreset":
        valid = {k: v for k, v in kwargs.items() if k in self.__dataclass_fields__}
        return replace(self, **valid)


PRESET_FAST = QualityPreset(
    name="FAST",
    label="FAST (Tempo ridotto, direct bg + ROI ottica)",
    layer_height_mm=0.16,
    nozzle_mm=0.40,
    infill_density="15%",
    optical_mode="direct_bg_optical_roi",
    max_top_layers=3,
    selective_dither_de=0.0,
    bg_max_top_layers=1,
    max_bg_active_states=16,
    prune_unused_module_slots=True,
    grid_pitch_target_mm=1.30,
    description="Priorità al tempo di stampa: sfondo a colori diretti, stratificazione ottica selettiva sulla ROI, infill 15% e rimozione slot superflui.",
)

PRESET_BALANCED = QualityPreset(
    name="BALANCED",
    label="BALANCED (Equilibrio qualità/tempi)",
    layer_height_mm=0.12,
    nozzle_mm=0.40,
    infill_density="25%",
    optical_mode="hybrid_adaptive_roi",
    max_top_layers=5,
    selective_dither_de=4.0,
    bg_max_top_layers=3,
    max_bg_active_states=28,
    prune_unused_module_slots=True,
    grid_pitch_target_mm=1.10,
    description="Equilibrio tra fedeltà cromatica Kubelka-Munk, tempi e materiale; protegge volti/ROI con sfondo adattivo.",
)

PRESET_ULTRA_DETAIL = QualityPreset(
    name="ULTRA_DETAIL",
    label="ULTRA DETAIL (Massima fedeltà 0.08 mm)",
    layer_height_mm=0.08,
    nozzle_mm=0.40,
    infill_density="25%",
    optical_mode="hybrid",
    max_top_layers=8,
    selective_dither_de=2.5,
    bg_max_top_layers=8,
    max_bg_active_states=64,
    prune_unused_module_slots=False,
    grid_pitch_target_mm=0.80,
    description="Massima risoluzione verticale 0.08 mm, dithering selettivo fine e stratificazione completa su tutta la superficie.",
)

QUALITY_PRESETS: dict[str, QualityPreset] = {
    "FAST": PRESET_FAST,
    "BALANCED": PRESET_BALANCED,
    "ULTRA_DETAIL": PRESET_ULTRA_DETAIL,
}


def get_quality_preset(name: str) -> QualityPreset:
    key = name.strip().upper().replace(" ", "_")
    if key not in QUALITY_PRESETS:
        raise KeyError(f"Unknown quality preset {name!r}; expected one of {list(QUALITY_PRESETS)}")
    return QUALITY_PRESETS[key]
