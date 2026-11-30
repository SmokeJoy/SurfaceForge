"""Configurable printer build-volume profiles (never hardcoded as authoring limits)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class PrinterProfile:
    """Configurable 3D printer build plate & margin parameters for optional Plate Preparation."""

    name: str
    bed_x_mm: float
    bed_y_mm: float
    max_z_mm: float
    exclude_border_mm: float = 2.5
    default_brim_mm: float = 5.0
    prime_tower_xy_mm: tuple[float, float] = (35.0, 35.0)
    max_slots: int = 8

    def __post_init__(self) -> None:
        if self.bed_x_mm <= 2.0 * self.exclude_border_mm or self.bed_y_mm <= 2.0 * self.exclude_border_mm:
            raise ValueError(f"Invalid printer bed dimensions {self.bed_x_mm}x{self.bed_y_mm} vs border {self.exclude_border_mm}.")
        if self.max_z_mm <= 1.0:
            raise ValueError(f"Invalid max_z_mm={self.max_z_mm}.")
        if self.max_slots < 1 or self.max_slots > 16:
            raise ValueError(f"Invalid max_slots={self.max_slots}.")

    @property
    def usable_min_x_mm(self) -> float:
        return float(self.exclude_border_mm)

    @property
    def usable_max_x_mm(self) -> float:
        return float(self.bed_x_mm - self.exclude_border_mm)

    @property
    def usable_min_y_mm(self) -> float:
        return float(self.exclude_border_mm)

    @property
    def usable_max_y_mm(self) -> float:
        return float(self.bed_y_mm - self.exclude_border_mm)

    @property
    def usable_span_x_mm(self) -> float:
        return float(self.bed_x_mm - 2.0 * self.exclude_border_mm)

    @property
    def usable_span_y_mm(self) -> float:
        return float(self.bed_y_mm - 2.0 * self.exclude_border_mm)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "bed_x_mm": self.bed_x_mm,
            "bed_y_mm": self.bed_y_mm,
            "max_z_mm": self.max_z_mm,
            "exclude_border_mm": self.exclude_border_mm,
            "default_brim_mm": self.default_brim_mm,
            "prime_tower_xy_mm": list(self.prime_tower_xy_mm),
            "max_slots": self.max_slots,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "PrinterProfile":
        pt = raw.get("prime_tower_xy_mm") or [35.0, 35.0]
        return cls(
            name=str(raw.get("name", "Custom Printer")),
            bed_x_mm=float(raw["bed_x_mm"]),
            bed_y_mm=float(raw["bed_y_mm"]),
            max_z_mm=float(raw["max_z_mm"]),
            exclude_border_mm=float(raw.get("exclude_border_mm", 2.5)),
            default_brim_mm=float(raw.get("default_brim_mm", 5.0)),
            prime_tower_xy_mm=(float(pt[0]), float(pt[1])),
            max_slots=int(raw.get("max_slots", 8)),
        )


DEFAULT_KOBRA3_PROFILE = PrinterProfile(
    name="Anycubic Kobra 3",
    bed_x_mm=255.0,
    bed_y_mm=255.0,
    max_z_mm=260.0,
    exclude_border_mm=2.5,
    default_brim_mm=5.0,
    prime_tower_xy_mm=(35.0, 35.0),
    max_slots=8,
)

BUILTIN_PRINTER_PROFILES: dict[str, PrinterProfile] = {
    "Anycubic Kobra 3": DEFAULT_KOBRA3_PROFILE,
    "Bambu Lab 256": PrinterProfile(
        name="Bambu Lab 256",
        bed_x_mm=256.0,
        bed_y_mm=256.0,
        max_z_mm=256.0,
        exclude_border_mm=3.0,
        default_brim_mm=5.0,
        prime_tower_xy_mm=(35.0, 35.0),
        max_slots=8,
    ),
    "Large Format 350": PrinterProfile(
        name="Large Format 350",
        bed_x_mm=350.0,
        bed_y_mm=350.0,
        max_z_mm=350.0,
        exclude_border_mm=5.0,
        default_brim_mm=5.0,
        prime_tower_xy_mm=(35.0, 35.0),
        max_slots=8,
    ),
    "Large Format 400": PrinterProfile(
        name="Large Format 400",
        bed_x_mm=400.0,
        bed_y_mm=400.0,
        max_z_mm=450.0,
        exclude_border_mm=5.0,
        default_brim_mm=5.0,
        prime_tower_xy_mm=(35.0, 35.0),
        max_slots=8,
    ),
}


def get_printer_profile(name_or_profile: str | dict[str, Any] | PrinterProfile | None) -> PrinterProfile:
    """Resolve a built-in profile name, dict, or PrinterProfile instance cleanly."""
    if name_or_profile is None:
        return DEFAULT_KOBRA3_PROFILE
    if isinstance(name_or_profile, PrinterProfile):
        return name_or_profile
    if isinstance(name_or_profile, dict):
        return PrinterProfile.from_dict(name_or_profile)
    key = str(name_or_profile).strip()
    if key in BUILTIN_PRINTER_PROFILES:
        return BUILTIN_PRINTER_PROFILES[key]
    for pname, prof in BUILTIN_PRINTER_PROFILES.items():
        if pname.lower() == key.lower():
            return prof
    raise KeyError(f"Unknown printer profile: {name_or_profile!r}")
