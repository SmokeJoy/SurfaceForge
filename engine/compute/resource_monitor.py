"""Cross-platform process RAM, system RAM, GPU VRAM monitoring, and stage profiling."""

from __future__ import annotations

from dataclasses import dataclass, field
import os
import subprocess
import sys
import threading
import time
from typing import Any

_GPU_CACHE: dict[str, Any] = {"ts": 0.0, "data": None}
_WIN32_API_LOCK = threading.Lock()
_WIN32_APIS: dict[str, Any] | None = None


def _init_win32_apis() -> dict[str, Any]:
    """Configure thread-safe Win32 ctypes signatures once using explicit 64-bit c_void_p HANDLEs."""
    global _WIN32_APIS
    if _WIN32_APIS is not None:
        return _WIN32_APIS
    with _WIN32_API_LOCK:
        if _WIN32_APIS is not None:
            return _WIN32_APIS
        import ctypes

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

        class _PE32(ctypes.Structure):
            _fields_ = [
                ("dwSize", ctypes.c_ulong),
                ("cntUsage", ctypes.c_ulong),
                ("th32ProcessID", ctypes.c_ulong),
                ("th32DefaultHeapID", ctypes.c_size_t),
                ("th32ModuleID", ctypes.c_ulong),
                ("cntThreads", ctypes.c_ulong),
                ("th32ParentProcessID", ctypes.c_ulong),
                ("pcPriClassBase", ctypes.c_long),
                ("dwFlags", ctypes.c_ulong),
                ("szExeFile", ctypes.c_wchar * 260),
            ]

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

        k32 = ctypes.windll.kernel32
        psapi = ctypes.windll.psapi

        k32.GetCurrentProcess.argtypes = []
        k32.GetCurrentProcess.restype = ctypes.c_void_p

        k32.CreateToolhelp32Snapshot.argtypes = [ctypes.c_ulong, ctypes.c_ulong]
        k32.CreateToolhelp32Snapshot.restype = ctypes.c_void_p

        k32.Process32FirstW.argtypes = [ctypes.c_void_p, ctypes.POINTER(_PE32)]
        k32.Process32FirstW.restype = ctypes.c_int

        k32.Process32NextW.argtypes = [ctypes.c_void_p, ctypes.POINTER(_PE32)]
        k32.Process32NextW.restype = ctypes.c_int

        k32.OpenProcess.argtypes = [ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong]
        k32.OpenProcess.restype = ctypes.c_void_p

        k32.CloseHandle.argtypes = [ctypes.c_void_p]
        k32.CloseHandle.restype = ctypes.c_int

        k32.GlobalMemoryStatusEx.argtypes = [ctypes.POINTER(_MEMORYSTATUSEX)]
        k32.GlobalMemoryStatusEx.restype = ctypes.c_int

        psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(_PMC), ctypes.c_ulong]
        psapi.GetProcessMemoryInfo.restype = ctypes.c_int

        _WIN32_APIS = {
            "k32": k32,
            "psapi": psapi,
            "PMC": _PMC,
            "PE32": _PE32,
            "MEMORYSTATUSEX": _MEMORYSTATUSEX,
            "INVALID_HANDLE": ctypes.c_void_p(-1).value,
        }
        return _WIN32_APIS


class MemoryBudgetExceededError(RuntimeError):
    """Raised fail-closed when process or system memory exceeds configured safety thresholds."""


def read_process_memory_mb() -> dict[str, float]:
    """Return actual OS process WorkingSet/RSS, Private bytes, and Peak WorkingSet in MiB."""
    if sys.platform == "win32":
        import ctypes

        apis = _init_win32_apis()
        pmc = apis["PMC"]()
        pmc.cb = ctypes.sizeof(pmc)
        if apis["psapi"].GetProcessMemoryInfo(apis["k32"].GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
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


def _find_child_pids(root_pid: int) -> list[int]:
    """Enumerate transitive descendant PIDs cleanly on Windows/Linux (best-effort)."""
    children_map: dict[int, list[int]] = {}
    if sys.platform == "win32":
        try:
            import ctypes

            apis = _init_win32_apis()
            k32 = apis["k32"]
            TH32CS_SNAPPROCESS = 0x00000002
            snap = k32.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
            if snap and snap != apis["INVALID_HANDLE"]:
                try:
                    pe = apis["PE32"]()
                    pe.dwSize = ctypes.sizeof(pe)
                    ok = k32.Process32FirstW(snap, ctypes.byref(pe))
                    while ok:
                        children_map.setdefault(int(pe.th32ParentProcessID), []).append(int(pe.th32ProcessID))
                        ok = k32.Process32NextW(snap, ctypes.byref(pe))
                finally:
                    k32.CloseHandle(snap)
        except Exception:
            return []
    else:
        try:
            for name in os.listdir("/proc"):
                if not name.isdigit():
                    continue
                pid = int(name)
                try:
                    with open(f"/proc/{pid}/stat", "r", encoding="utf-8", errors="ignore") as fh:
                        txt = fh.read()
                    rparen = txt.rfind(")")
                    if rparen >= 0:
                        ppid = int(txt[rparen + 2 :].split()[1])
                        children_map.setdefault(ppid, []).append(pid)
                except OSError:
                    continue
        except OSError:
            return []

    desc: list[int] = []
    stack = [int(root_pid)]
    seen = {int(root_pid)}
    while stack:
        cur = stack.pop()
        for ch in children_map.get(cur, ()):
            if ch not in seen:
                seen.add(ch)
                desc.append(ch)
                stack.append(ch)
    return desc


def read_process_tree_memory_mb() -> dict[str, Any]:
    """Return WorkingSet and Private MiB for the current process plus any active child processes."""
    self_mem = read_process_memory_mb()
    tot_ws = float(self_mem["working_set_mb"])
    tot_priv = float(self_mem["private_mb"])
    child_pids = _find_child_pids(os.getpid())
    child_count = 0

    if sys.platform == "win32" and child_pids:
        import ctypes

        apis = _init_win32_apis()
        k32 = apis["k32"]
        psapi = apis["psapi"]
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        PROCESS_VM_READ = 0x0010
        mib = 1024.0 * 1024.0
        for pid in child_pids:
            h = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_VM_READ, False, int(pid))
            if not h or h == apis["INVALID_HANDLE"]:
                continue
            try:
                pmc = apis["PMC"]()
                pmc.cb = ctypes.sizeof(pmc)
                if psapi.GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb):
                    tot_ws += float(pmc.WorkingSetSize) / mib
                    tot_priv += float(pmc.PrivateUsage) / mib
                    child_count += 1
            finally:
                k32.CloseHandle(h)
    elif child_pids:
        for pid in child_pids:
            try:
                ws_c, priv_c = 0.0, 0.0
                with open(f"/proc/{pid}/status", "r", encoding="utf-8") as fh:
                    for line in fh:
                        if line.startswith("VmRSS:"):
                            ws_c = float(line.split()[1]) / 1024.0
                        elif line.startswith("RssAnon:"):
                            priv_c = float(line.split()[1]) / 1024.0
                tot_ws += ws_c
                tot_priv += priv_c or ws_c
                child_count += 1
            except OSError:
                continue

    return {
        "self_working_set_mb": self_mem["working_set_mb"],
        "self_private_mb": self_mem["private_mb"],
        "tree_working_set_mb": round(tot_ws, 2),
        "tree_private_mb": round(tot_priv, 2),
        "child_process_count": child_count,
    }


def read_system_memory_gb() -> dict[str, float]:
    """Return total, available physical RAM in GiB and OS memory load percentage."""
    if sys.platform == "win32":
        import ctypes

        apis = _init_win32_apis()
        ms = apis["MEMORYSTATUSEX"]()
        ms.dwLength = ctypes.sizeof(ms)
        if apis["k32"].GlobalMemoryStatusEx(ctypes.byref(ms)):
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
    """Enforceable RAM & VRAM limits distinguishing advisory reserve vs hard preflight safety guard."""

    preview_ram_limit_gb: float = 8.0
    final_ram_limit_gb: float = 16.0
    min_system_free_gb: float = 6.0
    vram_budget_gb: float = 6.0
    emergency_system_free_gb: float = 1.5
    warnings: list[str] = field(default_factory=list)
    hard_blocks: list[str] = field(default_factory=list)
    low_memory_mode: bool = False

    def recommended_ray_chunk_size(self, normal: int = 1024) -> int:
        return max(128, normal // 4) if self.low_memory_mode else int(normal)

    def recommended_optical_chunk_px(self, normal: int = 65536) -> int:
        return max(4096, normal // 4) if self.low_memory_mode else int(normal)

    def preflight_check(
        self,
        stage: str,
        *,
        estimated_mb: float = 0.0,
        mode: str = "final",
    ) -> dict[str, Any]:
        """Run preflight RAM guard BEFORE heavy allocations; fail-closed if safety reserve would be breached."""
        pm = read_process_memory_mb()
        sm = read_system_memory_gb()
        limit_gb = float(self.preview_ram_limit_gb if mode == "preview" else self.final_ram_limit_gb)
        proc_gb = max(pm["working_set_mb"], pm["private_mb"]) / 1024.0
        est_gb = max(0.0, float(estimated_mb)) / 1024.0
        avail_gb = sm["available_gb"]

        if sm["total_gb"] > 0.0 and avail_gb < float(self.emergency_system_free_gb):
            msg = (
                f"RAM sistema insufficiente alla fase '{stage}': "
                f"{avail_gb:.2f} GB liberi < soglia minima di sicurezza {self.emergency_system_free_gb:.2f} GB "
                "(caricamento/elaborazione bloccata per proteggere il sistema)."
            )
            self.hard_blocks.append(msg)
            raise MemoryBudgetExceededError(msg)

        if sm["total_gb"] > 0.0 and est_gb > 0.0 and (avail_gb - est_gb) < float(self.emergency_system_free_gb):
            msg = (
                f"Preflight RAM insufficiente prima di '{stage}': servono ~{est_gb:.2f} GB, "
                f"disponibili {avail_gb:.2f} GB (margine sicurezza {self.emergency_system_free_gb:.2f} GB)."
            )
            self.hard_blocks.append(msg)
            raise MemoryBudgetExceededError(msg)

        if limit_gb > 0.0 and (proc_gb + est_gb) > limit_gb:
            msg = (
                f"Budget RAM app superato al preflight '{stage}' ({mode}): "
                f"{proc_gb:.2f} + ~{est_gb:.2f} GB > {limit_gb:.2f} GB."
            )
            self.hard_blocks.append(msg)
            raise MemoryBudgetExceededError(msg)

        return self.check_memory(stage, mode=mode)

    def check_memory(self, stage: str, mode: str = "final") -> dict[str, Any]:
        """Measure live process & system RAM; raise MemoryBudgetExceededError before OOM pressure."""
        pm = read_process_memory_mb()
        sm = read_system_memory_gb()
        limit_gb = float(self.preview_ram_limit_gb if mode == "preview" else self.final_ram_limit_gb)
        proc_gb = max(pm["working_set_mb"], pm["private_mb"]) / 1024.0
        avail_gb = sm["available_gb"]

        if limit_gb > 0.0 and proc_gb > limit_gb:
            msg = (
                f"Limite RAM processo superato alla fase '{stage}' ({mode}): "
                f"{proc_gb:.2f} GB > {limit_gb:.2f} GB (WorkingSet={pm['working_set_mb']:.0f} MB, Private={pm['private_mb']:.0f} MB)."
            )
            self.hard_blocks.append(msg)
            raise MemoryBudgetExceededError(msg)
        if sm["total_gb"] > 0.0 and avail_gb < float(self.emergency_system_free_gb):
            msg = (
                f"RAM di sistema libera critica alla fase '{stage}': "
                f"{avail_gb:.2f} GB < {self.emergency_system_free_gb:.2f} GB (abort preventivo sicurezza workstation)."
            )
            self.hard_blocks.append(msg)
            raise MemoryBudgetExceededError(msg)
        if sm["total_gb"] > 0.0 and avail_gb < float(self.min_system_free_gb):
            self.low_memory_mode = True
            msg = f"[{stage}] Modalita low-memory adattiva attiva: RAM libera {avail_gb:.2f} GB < riserva consigliata {self.min_system_free_gb:.1f} GB."
            if msg not in self.warnings:
                self.warnings.append(msg)
        elif limit_gb > 0.0 and proc_gb > 0.75 * limit_gb:
            self.low_memory_mode = True

        return {
            "stage": stage,
            "mode": mode,
            **pm,
            **sm,
            "proc_gb": round(proc_gb, 3),
            "low_memory_mode": self.low_memory_mode,
            "guard_kind": "advisory_warning" if self.low_memory_mode else "within_budget",
        }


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
        tree_pm = read_process_tree_memory_mb()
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
            "process_tree_ws_mb": tree_pm["tree_working_set_mb"],
            "process_tree_private_mb": tree_pm["tree_private_mb"],
            "child_process_count": tree_pm["child_process_count"],
            "sampling_note": "sampled_at_stage_boundaries_plus_os_peak_ws",
            "per_stage_backends": {s["stage"]: s["backend"] for s in self.stages},
            "min_sys_avail_gb": round(float(min_avail), 2),
            "sys_total_gb": sm["total_gb"],
            "gpu_name": gm["name"],
            "peak_vram_used_mb": round(float(peak_vram), 1),
            "vram_total_mb": round(float(gm["total_mb"]), 1),
            "stages": list(self.stages),
        }
