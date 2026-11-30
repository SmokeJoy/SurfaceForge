"""Cross-platform process RAM, system RAM, GPU VRAM monitoring, and stage profiling."""

from __future__ import annotations

from dataclasses import dataclass, field
import os
import subprocess
import sys
import time
from typing import Any

_GPU_CACHE: dict[str, Any] = {"ts": 0.0, "data": None}


class MemoryBudgetExceededError(RuntimeError):
    """Raised fail-closed when process or system memory exceeds configured safety thresholds."""


def read_process_memory_mb() -> dict[str, float]:
    """Return actual OS process WorkingSet/RSS, Private bytes, and Peak WorkingSet in MiB."""
    if sys.platform == "win32":
        import ctypes

        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        psapi = ctypes.windll.psapi
        psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
        psapi.GetProcessMemoryInfo.restype = ctypes.c_int

        class _PMC(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
                ("PrivateUsage", ctypes.c_size_t),
            ]

        pmc = _PMC()
        pmc.cb = ctypes.sizeof(pmc)
        if psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
            mib = 1024.0 * 1024.0
            return {
                "working_set_mb": round(float(pmc.WorkingSetSize) / mib, 2),
                "private_mb": round(float(pmc.PrivateUsage) / mib, 2),
                "peak_working_set_mb": round(float(pmc.PeakWorkingSetSize) / mib, 2),
            }

    # Linux / POSIX fallback (/proc/self/status)
    ws_mb = 0.0
    priv_mb = 0.0
    peak_mb = 0.0
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    ws_mb = float(line.split()[1]) / 1024.0
                elif line.startswith("VmHWM:"):
                    peak_mb = float(line.split()[1]) / 1024.0
                elif line.startswith("RssAnon:"):
                    priv_mb = float(line.split()[1]) / 1024.0
    except OSError:
        pass
    return {
        "working_set_mb": round(ws_mb, 2),
        "private_mb": round(priv_mb or ws_mb, 2),
        "peak_working_set_mb": round(max(peak_mb, ws_mb), 2),
    }


def read_system_memory_gb() -> dict[str, float]:
    """Return total, available physical RAM in GiB and OS memory load percentage."""
    if sys.platform == "win32":
        import ctypes

        class _MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        ms = _MEMORYSTATUSEX()
        ms.dwLength = ctypes.sizeof(ms)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
            gib = 1024.0 ** 3
            return {
                "total_gb": round(float(ms.ullTotalPhys) / gib, 2),
                "available_gb": round(float(ms.ullAvailPhys) / gib, 2),
                "load_pct": float(ms.dwMemoryLoad),
            }

    tot_gb, avail_gb = 0.0, 0.0
    try:
        vals: dict[str, float] = {}
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                parts = line.split()
                if len(parts) >= 2:
                    vals[parts[0].rstrip(":")] = float(parts[1]) / (1024.0 * 1024.0)
        tot_gb = vals.get("MemTotal", 0.0)
        avail_gb = vals.get("MemAvailable", vals.get("MemFree", 0.0))
    except OSError:
        pass
    load_pct = round(100.0 * (1.0 - avail_gb / max(tot_gb, 1e-6)), 1) if tot_gb > 0 else 0.0
    return {"total_gb": round(tot_gb, 2), "available_gb": round(avail_gb, 2), "load_pct": load_pct}


def read_gpu_memory_mb(*, force: bool = False, min_interval_s: float = 1.5) -> dict[str, Any]:
    """Query NVIDIA GPU VRAM telemetry via cached nvidia-smi without flashing console windows."""
    now = time.monotonic()
    if not force and _GPU_CACHE["data"] is not None and (now - float(_GPU_CACHE["ts"])) < min_interval_s:
        return dict(_GPU_CACHE["data"])

    out: dict[str, Any] = {
        "available": False,
        "name": "CPU Only / None",
        "used_mb": 0.0,
        "total_mb": 0.0,
        "free_mb": 0.0,
        "util_pct": 0.0,
    }
    try:
        kwargs: dict[str, Any] = {"capture_output": True, "text": True, "timeout": 1.2}
        if sys.platform == "win32":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
        res = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total,memory.free,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            **kwargs,
        )
        if res.returncode == 0 and res.stdout.strip():
            line = res.stdout.strip().splitlines()[0]
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 5:
                out = {
                    "available": True,
                    "name": parts[0],
                    "used_mb": float(parts[1]),
                    "total_mb": float(parts[2]),
                    "free_mb": float(parts[3]),
                    "util_pct": float(parts[4]),
                }
    except Exception:
        pass

    _GPU_CACHE["ts"] = now
    _GPU_CACHE["data"] = out
    return dict(out)


@dataclass
class ResourceBudget:
    """Enforceable RAM & VRAM limits for dense meshes (default <=8 GB preview, <=16 GB final)."""

    preview_ram_limit_gb: float = 8.0
    final_ram_limit_gb: float = 16.0
    min_system_free_gb: float = 6.0
    vram_budget_gb: float = 6.0
    emergency_system_free_gb: float = 1.5
    warnings: list[str] = field(default_factory=list)

    def check_memory(self, stage: str, mode: str = "final") -> dict[str, Any]:
        """Measure live process & system RAM; raise MemoryBudgetExceededError before OOM pressure."""
        pm = read_process_memory_mb()
        sm = read_system_memory_gb()
        limit_gb = float(self.preview_ram_limit_gb if mode == "preview" else self.final_ram_limit_gb)
        proc_gb = max(pm["working_set_mb"], pm["private_mb"]) / 1024.0
        avail_gb = sm["available_gb"]

        if limit_gb > 0.0 and proc_gb > limit_gb:
            raise MemoryBudgetExceededError(
                f"Limite RAM processo superato alla fase '{stage}' ({mode}): "
                f"{proc_gb:.2f} GB > {limit_gb:.2f} GB (WorkingSet={pm['working_set_mb']:.0f} MB, Private={pm['private_mb']:.0f} MB)."
            )
        if sm["total_gb"] > 0.0 and avail_gb < float(self.emergency_system_free_gb):
            raise MemoryBudgetExceededError(
                f"RAM di sistema libera critica alla fase '{stage}': "
                f"{avail_gb:.2f} GB < {self.emergency_system_free_gb:.2f} GB (abort preventivo sicurezza workstation)."
            )
        if sm["total_gb"] > 0.0 and avail_gb < float(self.min_system_free_gb):
            msg = f"[{stage}] RAM sistema libera sotto riserva consigliata ({avail_gb:.2f} GB < {self.min_system_free_gb:.1f} GB)."
            if msg not in self.warnings:
                self.warnings.append(msg)

        return {"stage": stage, "mode": mode, **pm, **sm, "proc_gb": round(proc_gb, 3)}


class StageProfiler:
    """Measure per-stage wall times, process WorkingSet/Private RAM, system RAM and VRAM."""

    def __init__(self) -> None:
        self._active: dict[str, tuple[float, str]] = {}
        self.stages: list[dict[str, Any]] = []
        self.t_init = time.perf_counter()

    def record(self, stage: str, dt_s: float = 0.0, *, backend: str = "cpu", notes: str = "") -> dict[str, Any]:
        pm = read_process_memory_mb()
        sm = read_system_memory_gb()
        gm = read_gpu_memory_mb()
        entry = {
            "stage": stage,
            "dt_s": round(float(dt_s), 4),
            "backend": str(backend),
            "working_set_mb": pm["working_set_mb"],
            "private_mb": pm["private_mb"],
            "peak_working_set_mb": pm["peak_working_set_mb"],
            "sys_avail_gb": sm["available_gb"],
            "vram_used_mb": gm["used_mb"],
            "vram_total_mb": gm["total_mb"],
            "notes": notes,
        }
        self.stages.append(entry)
        return entry

    def begin(self, stage: str, *, backend: str = "cpu") -> None:
        self._active[stage] = (time.perf_counter(), backend)

    def end(self, stage: str, *, backend: str | None = None, notes: str = "") -> dict[str, Any]:
        t0, prev_b = self._active.pop(stage, (time.perf_counter(), "cpu"))
        return self.record(stage, time.perf_counter() - t0, backend=backend or prev_b, notes=notes)

    def summary(self) -> dict[str, Any]:
        pm = read_process_memory_mb()
        sm = read_system_memory_gb()
        gm = read_gpu_memory_mb()
        peak_ws = max([pm["peak_working_set_mb"], *(s["peak_working_set_mb"] for s in self.stages)], default=pm["peak_working_set_mb"])
        peak_priv = max([pm["private_mb"], *(s["private_mb"] for s in self.stages)], default=pm["private_mb"])
        min_avail = min([sm["available_gb"], *(s["sys_avail_gb"] for s in self.stages if s["sys_avail_gb"] > 0)], default=sm["available_gb"])
        peak_vram = max([gm["used_mb"], *(s["vram_used_mb"] for s in self.stages)], default=gm["used_mb"])
        return {
            "total_elapsed_s": round(time.perf_counter() - self.t_init, 3),
            "cpu_threads_logical": int(os.cpu_count() or 1),
            "peak_process_ws_mb": round(float(peak_ws), 2),
            "peak_process_private_mb": round(float(peak_priv), 2),
            "min_sys_avail_gb": round(float(min_avail), 2),
            "sys_total_gb": sm["total_gb"],
            "gpu_name": gm["name"],
            "peak_vram_used_mb": round(float(peak_vram), 1),
            "vram_total_mb": round(float(gm["total_mb"]), 1),
            "stages": list(self.stages),
        }
