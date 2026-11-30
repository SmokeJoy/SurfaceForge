"""Hardware monitoring, memory guards, and GPU OpenGL compute acceleration helpers."""

from engine.compute.gpu_backend import (
    detect_compute_devices,
    gpu_match_lab_to_gamut,
    resolve_compute_backend,
)
from engine.compute.resource_monitor import (
    MemoryBudgetExceededError,
    ResourceBudget,
    StageProfiler,
    read_gpu_memory_mb,
    read_process_memory_mb,
    read_system_memory_gb,
)

__all__ = [
    "MemoryBudgetExceededError",
    "ResourceBudget",
    "StageProfiler",
    "detect_compute_devices",
    "gpu_match_lab_to_gamut",
    "read_gpu_memory_mb",
    "read_process_memory_mb",
    "read_system_memory_gb",
    "resolve_compute_backend",
]
