"""Asynchronous QThread workers for SurfaceForge Studio v0.2 Alpha (Non-Destructive Engine + offline slicer)."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
import datetime as dt
import gc
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import queue
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import uuid
import xml.etree.ElementTree as ET
import zipfile
import numpy as np
from PIL import Image
from PySide6.QtCore import QThread, Signal
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import distance_transform_edt
import trimesh

from desktop import STUDIO_VERSION, __version__
from desktop.build_info import get_build_metadata
from desktop.project_io import StudioProject
from desktop.runtime_paths import get_user_data_dir, is_frozen, resolve_output_dir, resolve_resource_path
from engine.compute.gpu_backend import cleanup_thread_gl_resources, resolve_compute_backend
from engine.compute.resource_monitor import (
    MemoryBudgetExceededError,
    ResourceBudget,
    StageProfiler,
    estimate_nondestructive_run_memory_mb,
    read_gpu_memory_mb,
    read_process_memory_mb,
    read_process_tree_memory_mb,
    read_system_memory_gb,
    trim_process_working_set_best_effort,
)
from engine.export.threemf import MaterialSpec, export_multimaterial_3mf, validate_3mf_archive
from engine.geometry.conformal_layers import _build_cell_mask_solid, _cell_thickness_to_nodal, compute_surface_normals
from engine.geometry.nondestructive_engine import (
    DecorRegionSpec,
    GeometryGateError,
    PaintableSurfaceMask,
    ProtectedGeometryMask,
    apply_nondestructive_multi_region_painting,
    apply_nondestructive_surface_painting,
    export_nondestructive_integral_3mf,
    split_nondestructive_assembly_to_bed,
    trimesh_to_manifold,
    validate_ace_physical_slots,
)
from engine.geometry.raycast_accel import SharedMeshRaycaster, get_rtree_lock
from engine.geometry.surface_selection import compute_mesh_identity, get_mesh_selection_index, validate_selection_for_mesh
from engine.geometry.wavy_fixture import WavySurfaceSpec
from engine.optics.beer_lambert import Filament
from engine.optics.metrics import evaluate_image_metrics
from engine.optics.multifilament import (
    build_multifilament_gamut,
    get_last_optical_backend_info,
    match_image_adaptive_swap_budget,
    match_image_to_gamut,
)
from engine.optics.quality_presets import get_quality_preset
from engine.optics.roi import rasterize_roi_regions, transform_artwork_and_roi_to_grid
from engine.optics.smart_hybrid import SMART_HYBRID_CANDIDATES, SmartHybridConfig, run_smart_hybrid_pareto_benchmark
from engine.printability.plate_splitter import evaluate_plate_fit, find_optimal_split_lines
from engine.printability.printer_profile import PrinterProfile, get_printer_profile
from engine.slicer.anycubic_profiles import slice_with_versioned_profile, verify_gcode_model_slots
from prototypes.phase5_print_optimization import analyze_gcode_breakdown


LOGGER = logging.getLogger("surfaceforge.studio.workers")


@dataclass(frozen=True)
class MeshSurfaceSpec(WavySurfaceSpec):
    """Arbitrary STL/OBJ/3MF surface sampled along user-selected axis (+Z or +X)."""

    _z_top_grid: np.ndarray | None = None
    _z_bot_grid: np.ndarray | None = None
    _top_interp: RegularGridInterpolator | None = None
    _bot_interp: RegularGridInterpolator | None = None

    def eval_z_top(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        assert self._top_interp is not None
        pts = np.column_stack([np.clip(y.ravel(), 0.0, self.height_mm), np.clip(x.ravel(), 0.0, self.width_mm)])
        return self._top_interp(pts).reshape(x.shape)

    def eval_z_bottom(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        assert self._bot_interp is not None
        pts = np.column_stack([np.clip(y.ravel(), 0.0, self.height_mm), np.clip(x.ravel(), 0.0, self.width_mm)])
        return self._bot_interp(pts).reshape(x.shape)


def sample_arbitrary_mesh_to_grid(
    mesh_path: Path,
    axis: str = "+Z",
    nx: int = 120,
    ny: int = 160,
) -> tuple[MeshSurfaceSpec, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load STL/OBJ/3MF and sample outer/inner shell along '+Z' or '+X' into bed coords."""
    loaded = trimesh.load(mesh_path, force="mesh")
    bmin, bmax = loaded.bounds

    if axis == "+X":
        ys = np.linspace(float(bmin[1]), float(bmax[1]), nx, dtype=np.float64)
        zs = np.linspace(float(bmin[2]), float(bmax[2]), ny, dtype=np.float64)
        u_grid, v_grid = np.meshgrid(ys, zs)
        origins = np.column_stack([np.full(u_grid.size, float(bmax[0]) + 15.0), u_grid.ravel(), v_grid.ravel()])
        dirs = np.tile([-1.0, 0.0, 0.0], (u_grid.size, 1))
        width = float(bmax[1] - bmin[1])
        height = float(bmax[2] - bmin[2])
        depth_idx = 0
    else:
        xs = np.linspace(float(bmin[0]), float(bmax[0]), nx, dtype=np.float64)
        ys = np.linspace(float(bmin[1]), float(bmax[1]), ny, dtype=np.float64)
        u_grid, v_grid = np.meshgrid(xs, ys)
        origins = np.column_stack([u_grid.ravel(), v_grid.ravel(), np.full(u_grid.size, float(bmax[2]) + 15.0)])
        dirs = np.tile([0.0, 0.0, -1.0], (u_grid.size, 1))
        width = float(bmax[0] - bmin[0])
        height = float(bmax[1] - bmin[1])
        depth_idx = 2

    with get_rtree_lock():
        locs, rids, _ = loaded.ray.intersects_location(origins, dirs, multiple_hits=True)
    buckets: dict[int, list[float]] = defaultdict(list)
    for loc, rid in zip(locs, rids):
        buckets[int(rid)].append(float(loc[depth_idx]))

    d_top = np.full(u_grid.size, np.nan)
    d_bot = np.full(u_grid.size, np.nan)
    for rid, hits in buckets.items():
        hs = sorted(hits, reverse=True)
        d_top[rid] = hs[0]
        d_bot[rid] = hs[1] if len(hs) >= 2 else (hs[0] - 2.6)

    valid = np.isfinite(d_top).reshape(ny, nx)
    d_top_g = d_top.reshape(ny, nx)
    d_bot_g = d_bot.reshape(ny, nx)
    if not np.all(valid) and np.any(valid):
        _, idx = distance_transform_edt(~valid, return_indices=True)
        d_top_f = d_top_g[tuple(idx)]
        d_bot_f = d_bot_g[tuple(idx)]
    else:
        d_top_f = np.nan_to_num(d_top_g, nan=2.6)
        d_bot_f = np.nan_to_num(d_bot_g, nan=0.0)

    wall = np.clip(d_top_f - d_bot_f, 1.8, 12.0)
    xs_p = np.linspace(0.0, width, nx, dtype=np.float64)
    ys_p = np.linspace(0.0, height, ny, dtype=np.float64)
    xp_g, yp_g = np.meshgrid(xs_p, ys_p)
    A = np.column_stack([xp_g[valid], yp_g[valid], np.ones(int(valid.sum()))])
    coef, _, _, _ = np.linalg.lstsq(A, d_top_f[valid], rcond=None)
    curv = d_top_f - (coef[0] * xp_g + coef[1] * yp_g + coef[2])
    z_bot_raw = curv - wall
    z_shift = -float(np.min(z_bot_raw[valid])) if np.any(valid) else 0.0
    z_top_g = curv + z_shift
    z_bot_g = z_top_g - wall

    top_i = RegularGridInterpolator((ys_p, xs_p), z_top_g, bounds_error=False, fill_value=None)
    bot_i = RegularGridInterpolator((ys_p, xs_p), z_bot_g, bounds_error=False, fill_value=None)
    spec = MeshSurfaceSpec(
        width_mm=width,
        height_mm=height,
        base_thickness_mm=float(np.median(wall[valid])) if np.any(valid) else 2.6,
        amp_x_mm=0.0,
        amp_y_mm=0.0,
        nx=nx,
        ny=ny,
        _z_top_grid=z_top_g,
        _z_bot_grid=z_bot_g,
        _top_interp=top_i,
        _bot_interp=bot_i,
    )
    return spec, xp_g, yp_g, z_top_g, valid


def apply_image_transform_to_grid(
    img_path: Path,
    nx: int,
    ny: int,
    offset_xy: tuple[float, float] = (0.0, 0.0),
    scale: float = 1.0,
    rotation_deg: float = 0.0,
) -> np.ndarray:
    """Place, scale, and rotate PNG/JPEG artwork onto (ny, nx) nodal array preserving aspect ratio."""
    art_nodal, _, _ = transform_artwork_and_roi_to_grid(
        img_path,
        nx,
        ny,
        offset_xy=offset_xy,
        scale=scale,
        rotation_deg=rotation_deg,
        roi_regions=None,
    )
    return art_nodal


def _sample_parts_for_viewport(
    parts: list[tuple[str, trimesh.Trimesh, MaterialSpec]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    """Create per-material & combined point clouds for interactive Studio 3D viewport filtering."""
    all_p, all_c, all_n = [], [], []
    layers: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for pname, mesh, spec in parts:
        if len(mesh.faces) == 0:
            continue
        if len(mesh.faces) > 30000:
            v_step = max(1, len(mesh.vertices) // 6000)
            pts = np.asarray(mesh.vertices, dtype=np.float64)[::v_step]
            nrms = np.asarray(mesh.vertex_normals, dtype=np.float64)[::v_step]
        else:
            n_samp = max(1200, min(8000, len(mesh.faces) * 2))
            pts, f_idx = mesh.sample(n_samp, return_index=True)
            nrms = mesh.face_normals[f_idx]
        rgb01 = np.array([spec.rgb[0] / 255.0, spec.rgb[1] / 255.0, spec.rgb[2] / 255.0], dtype=np.float64)
        cols = np.tile(rgb01, (len(pts), 1))
        layers[pname] = (pts, cols, nrms)
        all_p.append(pts)
        all_c.append(cols)
        all_n.append(nrms)
    if not all_p:
        return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 3)), {}
    return np.vstack(all_p), np.vstack(all_c), np.vstack(all_n), layers


def resolve_project_printer_profile(project: StudioProject) -> PrinterProfile:
    """Resolve active PrinterProfile from built-in name or Custom dimensions."""
    prof_name = str(getattr(project, "printer_profile_name", "Anycubic Kobra 3") or "Anycubic Kobra 3")
    if prof_name.strip().lower() == "custom":
        bed_xyz = getattr(project, "custom_printer_bed_xyz_mm", [250.0, 250.0, 250.0]) or [250.0, 250.0, 250.0]
        border = float(getattr(project, "custom_printer_border_mm", 2.5))
        return PrinterProfile(
            name="Custom",
            bed_x_mm=max(50.0, float(bed_xyz[0])),
            bed_y_mm=max(50.0, float(bed_xyz[1])),
            max_z_mm=max(50.0, float(bed_xyz[2])),
            exclude_border_mm=max(0.0, border),
            default_brim_mm=5.0,
            prime_tower_xy_mm=(35.0, 35.0),
            max_slots=8,
        )
    return get_printer_profile(prof_name)


class MeshPrepWorker(QThread):
    """Load dense CAD mesh, compute SHA-256, CSR selection index & shared raycaster off the GUI thread."""

    progress = Signal(int, str)
    finished_ok = Signal(dict)
    failed = Signal(str)

    def __init__(
        self,
        model_path: str | Path,
        *,
        ram_limit_gb: float = 8.0,
        min_free_gb: float = 6.0,
        emergency_free_gb: float = 1.5,
    ) -> None:
        super().__init__()
        self.model_path = Path(model_path)
        self.ram_limit_gb = float(ram_limit_gb)
        self.min_free_gb = float(min_free_gb)
        self.emergency_free_gb = float(emergency_free_gb)
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    def run(self) -> None:
        try:
            profiler = StageProfiler()
            budget = ResourceBudget(
                preview_ram_limit_gb=self.ram_limit_gb,
                final_ram_limit_gb=max(self.ram_limit_gb * 2.0, 16.0),
                min_system_free_gb=self.min_free_gb,
                emergency_system_free_gb=self.emergency_free_gb,
            )
            if not self.model_path.is_file():
                raise FileNotFoundError(f"Modello 3D non trovato: {self.model_path}")

            file_mb = self.model_path.stat().st_size / (1024.0 * 1024.0)
            est_load_mb = max(32.0, file_mb * 3.5)
            gc.collect()
            budget.preflight_check("mesh_load_preflight", estimated_mb=est_load_mb, mode="preview")

            profiler.begin("mesh_load", backend="cpu_trimesh_lazy")
            self.progress.emit(15, f"Caricamento progressivo modello {self.model_path.name} ({file_mb:.1f} MB)...")
            loaded = trimesh.load(self.model_path, force="mesh")
            if isinstance(loaded, trimesh.Scene):
                parts = [g for g in loaded.geometry.values() if len(g.vertices) > 0]
                loaded = trimesh.util.concatenate(parts) if parts else trimesh.Trimesh()
            if len(loaded.faces) == 0:
                raise ValueError(f"La mesh {self.model_path} non contiene triangoli.")
            # Release non-essential intermediate trimesh caches immediately
            loaded._cache.clear()
            profiler.end("mesh_load")
            budget.check_memory("mesh_load", mode="preview")
            if self._cancelled:
                return

            profiler.begin("mesh_identity_sha256", backend="cpu_chunked_hash")
            self.progress.emit(65, f"Calcolo identita SHA256 a blocchi ({len(loaded.faces):,} facce)...")
            sha = str(compute_mesh_identity(loaded)["mesh_sha256"])
            profiler.end("mesh_identity_sha256")
            if self._cancelled:
                return

            # Lazy strategy: CSR adjacency builds on first patch pick; BVH builds only on demand for CPU pick/engine
            raycaster = SharedMeshRaycaster(loaded, default_chunk_size=budget.recommended_ray_chunk_size())
            gc.collect()

            self.progress.emit(100, "Modello pronto (indice CSR & BVH on-demand).")
            self.finished_ok.emit(
                {
                    "mesh": loaded,
                    "raycaster": raycaster,
                    "mesh_sha256": sha,
                    "model_path": str(self.model_path),
                    "low_memory_mode": budget.low_memory_mode,
                    "budget_warnings": list(budget.warnings),
                    "stage_profile": profiler.summary(),
                }
            )
        except Exception as exc:
            self.failed.emit(str(exc))


def write_crash_diagnostic(
    *,
    run_id: str,
    worker_name: str,
    last_stage: str,
    exc: BaseException | str,
    traceback_text: str,
    project: StudioProject | None = None,
    worker_pid: int | None = None,
    isolate_process: bool = False,
    native_state_tainted: bool = False,
    extra: dict[str, object] | None = None,
) -> Path:
    """Persist a run-specific timestamped crash diagnostic JSON without overwriting GeometryGate diagnostics."""
    diag_dir = get_user_data_dir() / "diagnostics"
    diag_dir.mkdir(parents=True, exist_ok=True)
    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_p = diag_dir / f"crash_diagnostic_{ts}_{run_id}.json"
    bmeta = get_build_metadata()
    sel_fp: list[dict[str, object]] = []
    if project is not None:
        for r in list(getattr(project, "decor_regions", []) or []):
            fids = list(getattr(r, "face_ids", []) or [])
            if not fids:
                continue
            sel_fp.append({
                "region_name": str(getattr(r, "name", "Regione")),
                "face_ids_count": len(fids),
                "face_ids_sha256": hashlib.sha256(json.dumps(fids).encode("utf-8")).hexdigest()[:16],
            })
    payload: dict[str, object] = {
        "timestamp_local": dt.datetime.now().isoformat(),
        "run_id": str(run_id),
        "worker_name": str(worker_name),
        "parent_pid": os.getpid(),
        "worker_pid": worker_pid if worker_pid is not None else os.getpid(),
        "isolate_process": bool(isolate_process),
        "native_state_tainted": bool(native_state_tainted),
        "build_sha": bmeta.get("build_sha", "unknown"),
        "build_sha_full": bmeta.get("build_sha_full", "unknown"),
        "core_version": str(__version__),
        "studio_version": str(STUDIO_VERSION),
        "is_frozen": is_frozen(),
        "last_stage": str(last_stage),
        "exception_type": type(exc).__name__ if isinstance(exc, BaseException) else "ProcessCrash",
        "exception_message": str(exc),
        "traceback": str(traceback_text),
        "process_memory_mb": read_process_memory_mb(),
        "system_memory_gb": read_system_memory_gb(),
        "compute_backend_requested": str(getattr(project, "compute_backend", "gpu_auto")) if project else "unknown",
        "resolution_mm_per_px": getattr(project, "resolution_mm_per_px", None) if project else None,
        "selected_regions_fingerprint": sel_fp,
    }
    if extra:
        payload.update(extra)
    out_p.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return out_p


def _estimate_project_workload_dims(project: StudioProject) -> dict[str, int]:
    """Estimate mesh face_count, optical grid_cells, and streaming tile_count without full STL load."""
    raw_regions = [
        r for r in list(getattr(project, "decor_regions", []) or [])
        if bool(getattr(r, "enabled", True)) and list(getattr(r, "face_ids", []) or [])
    ]
    selected_faces = sum(len(list(getattr(r, "face_ids", []) or [])) for r in raw_regions)

    face_count = 0
    model_raw = str(getattr(project, "model_path", "") or "").strip()
    if model_raw:
        try:
            model_p = resolve_resource_path(model_raw)
            if model_p.is_file():
                fsize = int(model_p.stat().st_size)
                if model_p.suffix.lower() == ".stl" and fsize >= 84:
                    with model_p.open("rb") as fh:
                        hdr = fh.read(84)
                    n_tris = int(struct.unpack("<I", hdr[80:84])[0])
                    if fsize == 84 + 50 * n_tris:
                        face_count = n_tris
                    else:
                        face_count = max(1, fsize // 250)
                else:
                    face_count = max(1, fsize // 50)
        except Exception:
            face_count = 0

    if face_count <= 0:
        face_count = max(selected_faces * 2, 1000)

    raw_max_cells = getattr(project, "max_grid_cells", None)
    max_cells = int(raw_max_cells) if raw_max_cells is not None else 120000
    res_raw = getattr(project, "resolution_mm_per_px", None)
    if res_raw is not None and float(res_raw) > 0.0:
        ref_faces = max(selected_faces, min(face_count, max(selected_faces, face_count // 2)))
        est_area_mm2 = max(1200.0, float(ref_faces) * 0.16)
        grid_cells = max(256, min(max_cells, int(round(est_area_mm2 / max(0.09, float(res_raw) ** 2)))))
    else:
        grid_cells = min(max_cells, 84 * 64)

    tile_count = max(1, int(math.ceil(float(grid_cells) / 3200.0))) if grid_cells >= 24000 else 1
    return {
        "face_count": int(face_count),
        "selected_faces": int(selected_faces),
        "grid_cells": int(grid_cells),
        "tile_count": int(tile_count),
    }


def execute_engine_pipeline(
    project: StudioProject,
    *,
    preloaded_mesh: trimesh.Trimesh | None = None,
    preloaded_raycaster: SharedMeshRaycaster | None = None,
    conservative_extra_margin_mm: float = 0.0,
    progress_cb=None,
    cancel_cb=None,
    failed_diagnostic_cb=None,
    run_id: str | None = None,
    worker_pid: int | None = None,
    worker_isolated: bool = False,
    parent_pid: int | None = None,
) -> dict[str, object] | None:
    """Shared fail-closed CAD engine pipeline used by both in-process QThread and isolated child process."""
    rid = str(run_id or uuid.uuid4().hex[:10])
    wpid = int(worker_pid if worker_pid is not None else os.getpid())
    bmeta = get_build_metadata()

    def _emit_p(pct: int, msg: str) -> None:
        if progress_cb is not None:
            progress_cb(int(pct), str(msg))

    def _is_can() -> bool:
        return bool(cancel_cb is not None and cancel_cb())

    t0 = time.perf_counter()
    if _is_can():
        return None
    _emit_p(8, "Inizializzazione filamenti e preset qualità...")
    raw_fils = project.filaments[:8]
    filaments = [
        Filament(f.name, tuple(int(c) for c in f.rgb), td_mm=float(f.td_mm))
        for f in raw_fils
    ]
    if not filaments:
        raise ValueError("Selezionare almeno 1 filamento.")

    phys_slots = (
        validate_ace_physical_slots([f.slot for f in raw_fils])
        if getattr(project, "preserve_physical_ace_slots", True)
        else list(range(1, len(filaments) + 1))
    )

    preset = get_quality_preset(project.quality_preset or "BALANCED")
    model_p = resolve_resource_path(project.model_path)
    img_p = resolve_resource_path(project.image_path) if project.image_path else Path("")

    out_dir = resolve_output_dir(project.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_decor_regions = [
        r for r in list(getattr(project, "decor_regions", []) or [])
        if bool(getattr(r, "enabled", True)) and list(getattr(r, "face_ids", []) or [])
    ]
    workflow_mode = str(getattr(project, "selection_workflow_mode", "selected_surfaces") or "selected_surfaces")
    if project.use_nondestructive_engine and workflow_mode == "selected_surfaces" and not raw_decor_regions:
        raise GeometryGateError(
            "Nessuna superficie selezionata sulla mesh 3D (modalita 'selected_surfaces' attiva). "
            "Seleziona almeno una faccia/patch sulla mesh oppure aggiungi una regione prima di generare: "
            "il fallback automatico +Z e disabilitato."
        )

    budget = ResourceBudget(
        preview_ram_limit_gb=float(getattr(project, "ram_preview_budget_gb", 8.0)),
        final_ram_limit_gb=float(getattr(project, "ram_final_budget_gb", 16.0)),
        min_system_free_gb=float(getattr(project, "ram_min_free_gb", 6.0)),
        vram_budget_gb=float(getattr(project, "vram_budget_gb", 6.0)),
        process_tree_root_pid=parent_pid,
    )
    profiler = StageProfiler(process_tree_root_pid=parent_pid)
    requested_backend = str(getattr(project, "compute_backend", "gpu_auto") or "gpu_auto")
    resolved_backend = resolve_compute_backend(requested_backend)

    try:
        if project.use_nondestructive_engine:
            if not model_p.is_file() or model_p.suffix.lower() not in {".stl", ".obj", ".3mf"}:
                raise FileNotFoundError(
                    f"Modello CAD non trovato o formato non supportato per il motore non-distruttivo: {model_p}"
                )
            if not raw_decor_regions and not img_p.is_file():
                raise FileNotFoundError(f"Immagine non trovata: {img_p}")

            file_mb = model_p.stat().st_size / (1024.0 * 1024.0)
            est_need_mb = 32.0 if (preloaded_mesh is not None and len(preloaded_mesh.faces) > 0) else max(32.0, file_mb * 3.5)
            budget.preflight_check("pre_load", estimated_mb=est_need_mb, mode="final")
            profiler.begin("load_prep", backend="cpu_manifold3d_cpp")
            if preloaded_mesh is not None and len(preloaded_mesh.faces) > 0:
                orig_mesh = preloaded_mesh
                raycaster = preloaded_raycaster or SharedMeshRaycaster(
                    orig_mesh, default_chunk_size=budget.recommended_ray_chunk_size()
                )
            else:
                orig_mesh = trimesh.load(model_p, force="mesh")
                raycaster = SharedMeshRaycaster(orig_mesh, default_chunk_size=budget.recommended_ray_chunk_size())
            raycaster.default_chunk_size = budget.recommended_ray_chunk_size()
            budget.preflight_check(
                "pre_manifold",
                estimated_mb=max(16.0, float(len(orig_mesh.faces)) * 0.0004),
                mode="final",
            )
            orig_mf = trimesh_to_manifold(orig_mesh, allow_repair=True)
            profiler.end("load_prep")
            budget.check_memory("post_load", mode="final")

            if _is_can():
                return None

            _emit_p(28, "Analisi spessori locali & zone protette (Motore Non-Distruttivo)...")
            prot_boxes = [((float(b[0][0]), float(b[0][1]), float(b[0][2])), (float(b[1][0]), float(b[1][1]), float(b[1][2]))) for b in project.protected_boxes]
            prot_mask = ProtectedGeometryMask(
                protected_boxes_min_max=prot_boxes,
                min_structural_wall_mm=float(project.min_structural_wall_mm),
                protect_multi_hit_rear=True,
                protect_low_thickness_fallback="direct_color",
            )

            _emit_p(52, "Esecuzione booleane esatte manifold3d + ottica Kubelka-Munk + post-clamp...")
            prof_name = str(getattr(project, "smart_hybrid_profile", "SMART_QUALITY") or "SMART_QUALITY").upper()
            if prof_name in SMART_HYBRID_CANDIDATES:
                base_sh = SMART_HYBRID_CANDIDATES[prof_name]
                sh_cfg = SmartHybridConfig(
                    name=base_sh.name,
                    bg_max_top_layers=base_sh.bg_max_top_layers,
                    bg_swap_penalty_de=base_sh.bg_swap_penalty_de,
                    layer_prune_de_budget=base_sh.layer_prune_de_budget,
                    bg_max_active_slots=base_sh.bg_max_active_slots,
                    roi_dither_de=preset.selective_dither_de,
                    bg_direct_only=base_sh.bg_direct_only,
                )
            else:
                swap_w = float(getattr(project, "smart_hybrid_swap_weight", 1.2))
                sh_cfg = SmartHybridConfig(
                    name="STUDIO_SMART_HYBRID",
                    bg_max_top_layers=int(getattr(project, "smart_hybrid_bg_max_top_layers", 2)),
                    bg_swap_penalty_de=swap_w,
                    layer_prune_de_budget=max(0.5, swap_w),
                    roi_dither_de=preset.selective_dither_de,
                )

            res_mm_px = getattr(project, "resolution_mm_per_px", None)
            raw_max_cells = getattr(project, "max_grid_cells", None)
            max_cells = int(raw_max_cells) if raw_max_cells is not None else None
            ram_mb = int(getattr(project, "ram_budget_mb", 2048))

            if raw_decor_regions:
                expected_sha = str(getattr(project, "mesh_sha256", "") or "")
                region_specs: list[DecorRegionSpec] = []
                for r in raw_decor_regions:
                    ok_sel, msg_sel, valid_fids = validate_selection_for_mesh(
                        orig_mesh,
                        list(r.face_ids),
                        expected_sha256=expected_sha,
                    )
                    if not ok_sel:
                        raise GeometryGateError(f"Selezione 3D regione '{r.name}' non valida: {msg_sel}")
                    r_img_p = resolve_resource_path(r.image_path or project.image_path)
                    if not r_img_p.is_file():
                        raise FileNotFoundError(f"Immagine regione '{r.name}' non trovata: {r_img_p}")
                    with Image.open(r_img_p) as im_f:
                        pil_reg = im_f.convert("RGB")
                    crop_uv = tuple(float(v) for v in (getattr(r, "image_crop_uv", [0.0, 0.0, 1.0, 1.0]) or [0.0, 0.0, 1.0, 1.0]))
                    region_specs.append(
                        DecorRegionSpec(
                            name=str(r.name),
                            face_ids=valid_fids,
                            image=pil_reg,
                            offset_xy=(float(r.image_offset_xy[0]), float(r.image_offset_xy[1])),
                            scale=float(r.image_scale),
                            rotation_deg=float(r.image_rotation_deg),
                            fit_mode=str(getattr(r, "image_fit_mode", "contain") or "contain"),
                            crop_uv=(crop_uv[0], crop_uv[1], crop_uv[2], crop_uv[3]),
                            projection_mode=str(getattr(r, "projection_mode", "auto") or "auto"),
                            min_normal_cos=0.25,
                            roi_regions=list(getattr(project, "roi_regions", [])),
                            roi_coord_space=str(getattr(project, "roi_coord_space", "image")),
                            priority=int(getattr(r, "priority", 1)),
                            enabled=True,
                        )
                    )
                nd_res = apply_nondestructive_multi_region_painting(
                    orig_mesh,
                    region_specs,
                    filaments,
                    protected_mask=prot_mask,
                    optical_model="kubelka_munk",
                    matching_mode=project.optical_mode or preset.optical_mode,
                    layer_height_mm=float(project.layer_height_mm),
                    max_top_layers=preset.max_top_layers,
                    selective_dither_de=preset.selective_dither_de,
                    resolution_mm_per_px=float(res_mm_px) if res_mm_px is not None else None,
                    max_grid_cells=max_cells,
                    ram_budget_mb=ram_mb,
                    overlap_policy=str(getattr(project, "region_overlap_policy", "reject") or "reject"),
                    smart_hybrid_config=sh_cfg,
                    orig_manifold=orig_mf,
                    progress_cb=lambda pct, msg: _emit_p(min(76, 52 + int(0.24 * pct)), msg),
                    cancel_cb=_is_can,
                    raycaster=raycaster,
                    compute_backend=requested_backend,
                    memory_guard=budget,
                    profiler=profiler,
                    conservative_extra_margin_mm=float(conservative_extra_margin_mm),
                    build_trimesh_outputs=not bool(worker_isolated),
                )
            else:
                nx = 84
                ny = 64
                off_xy = (float(project.image_offset_xy[0]), float(project.image_offset_xy[1]))
                img_sc = float(project.image_scale)
                img_rot = float(project.image_rotation_deg)
                transformed, roi_nodes_aligned, roi_summary_aligned = transform_artwork_and_roi_to_grid(
                    img_p,
                    nx,
                    ny,
                    offset_xy=off_xy,
                    scale=img_sc,
                    rotation_deg=img_rot,
                    roi_regions=list(getattr(project, "roi_regions", [])),
                    default_coord_space=str(getattr(project, "roi_coord_space", "image")),
                )
                pil_img = Image.fromarray(np.round(np.flipud(transformed) * 255.0).astype(np.uint8))
                pmask = PaintableSurfaceMask(
                    mode=project.decorable_axis or "+Z",
                    min_normal_cos=0.25,
                    resolution_mm_per_px=float(res_mm_px) if res_mm_px is not None else None,
                    max_grid_cells=max_cells,
                    ram_budget_mb=ram_mb,
                )
                profiler.begin("projection_booleans", backend=resolved_backend["backend"])
                nd_res = apply_nondestructive_surface_painting(
                    orig_mesh,
                    pil_img,
                    filaments,
                    paint_mask=pmask,
                    protected_mask=prot_mask,
                    optical_model="kubelka_munk",
                    matching_mode=project.optical_mode or preset.optical_mode,
                    layer_height_mm=float(project.layer_height_mm),
                    max_top_layers=preset.max_top_layers,
                    selective_dither_de=preset.selective_dither_de,
                    nx=nx,
                    ny=ny,
                    roi_mask_nodes=roi_nodes_aligned,
                    roi_coord_space=str(getattr(project, "roi_coord_space", "image")),
                    roi_summary_override=roi_summary_aligned,
                    image_transform=(off_xy, img_sc, img_rot),
                    smart_hybrid_config=sh_cfg,
                    orig_manifold=orig_mf,
                    compute_backend=requested_backend,
                    raycaster=raycaster,
                    conservative_extra_margin_mm=float(conservative_extra_margin_mm),
                )
                profiler.end("projection_booleans")

            if _is_can():
                return None

            def _build_diag_payload(failures_list: list[str]) -> dict[str, object]:
                awr_fail = dict((nd_res.thickness_audit or {}).get("adaptive_wall_repair") or {})
                last_be = dict(get_last_optical_backend_info() or {})
                sel_fp = [
                    {
                        "region_name": str(rs.name),
                        "projection_mode": str(rs.projection_mode),
                        "face_ids_count": len(rs.face_ids),
                        "face_ids_sha256": hashlib.sha256(json.dumps(rs.face_ids).encode("utf-8")).hexdigest()[:16],
                    }
                    for rs in (region_specs if raw_decor_regions else [])
                ]
                return {
                    "run_id": rid,
                    "worker_pid": wpid,
                    "build_sha": bmeta.get("build_sha", "unknown"),
                    "failures": list(failures_list),
                    "compute_backend_requested": requested_backend,
                    "compute_backend_used": str(last_be.get("actual_backend") or resolved_backend.get("backend", "cpu")),
                    "compute_backend_details": last_be,
                    "selected_regions_fingerprint": sel_fp,
                    "collision_audit": dict(nd_res.collision_audit or {}),
                    "thickness_audit": dict(nd_res.thickness_audit or {}),
                    "region_audit": list(nd_res.region_audit or []) if isinstance(nd_res.region_audit, list) else nd_res.region_audit,
                    "stage_profile": profiler.summary(),
                    "adaptive_wall_repair": awr_fail,
                    "reduced_cells_world_xyz": list(awr_fail.get("reduced_cells_world_xyz") or []),
                    "excluded_cells_world_xyz": list(awr_fail.get("excluded_cells_world_xyz") or []),
                    "failed_cells_world_xyz": list(awr_fail.get("failed_cells_world_xyz") or []),
                }

            if not nd_res.gate_passed:
                if failed_diagnostic_cb is not None:
                    failed_diagnostic_cb(_build_diag_payload(list(nd_res.gate_failures)))
                raise GeometryGateError(
                    "Gate geometrico P0 FALLITO (export 3MF bloccato): " + "; ".join(nd_res.gate_failures)
                )

            export_mode = str(getattr(project, "export_mode", "integral") or "integral")
            use_bed_export = export_mode == "split_for_printer"
            if worker_isolated:
                try:
                    orig_mesh._cache.clear()
                except Exception:
                    pass
                try:
                    raycaster.release_bvh()
                except Exception:
                    pass
                gc.collect()
            profiler.begin("export_3mf", backend="cpu_streaming_xml")
            try:
                if use_bed_export:
                    printer_prof = resolve_project_printer_profile(project)
                    auto_split_flag = bool(project.auto_split_kobra3)
                    _emit_p(78, f"Preparazione piatti ({printer_prof.name}), splitting & roundtrip 3MF...")
                    split_info = split_nondestructive_assembly_to_bed(
                        nd_res,
                        filaments,
                        out_dir,
                        paint_axis=project.decorable_axis or "+Z",
                        protected_boxes=prot_boxes,
                        auto_split=auto_split_flag,
                        physical_slots=phys_slots,
                        brim_mm=5.0,
                        prime_tower_mm=printer_prof.prime_tower_xy_mm,
                        printer_profile=printer_prof,
                        run_id=rid,
                    )
                else:
                    _emit_p(78, "Export 3MF integrale a scala CAD originale (senza vincoli piatto)...")
                    split_info = export_nondestructive_integral_3mf(
                        nd_res,
                        filaments,
                        out_dir,
                        physical_slots=phys_slots,
                        run_id=rid,
                    )
            except GeometryGateError as exp_exc:
                if failed_diagnostic_cb is not None:
                    failed_diagnostic_cb(_build_diag_payload([str(exp_exc)]))
                raise
            profiler.end("export_3mf")
            budget.check_memory("post_export", mode="final")
            exported_3mfs = list(split_info["exported_paths"])

            parts_preview: list[tuple[str, trimesh.Trimesh, MaterialSpec]] = []
            final_meshes: dict[str, trimesh.Trimesh] = {}
            filament_colors_rgb01: dict[str, tuple[float, float, float]] = {}
            if nd_res.meshes:
                for mname, (mm, f_idx) in nd_res.meshes.items():
                    fil = filaments[f_idx]
                    final_meshes[mname] = mm
                    filament_colors_rgb01[mname] = (
                        fil.rgb[0] / 255.0,
                        fil.rgb[1] / 255.0,
                        fil.rgb[2] / 255.0,
                    )
                    parts_preview.append((mname, mm, MaterialSpec(fil.name, fil.rgb, int(phys_slots[f_idx]))))

                pts_3d, cols_3d, nrms_3d, layers = _sample_parts_for_viewport(parts_preview)
                core_m = nd_res.meshes.get("StructuralCore_F0", next(iter(nd_res.meshes.values())))[0]
                if len(core_m.vertices) > 0:
                    c_step = max(1, len(core_m.vertices) // 4000)
                    prot_pts = np.asarray(core_m.vertices, dtype=np.float64)[::c_step]
                    z_thresh = float(np.percentile(prot_pts[:, 2], 22))
                    prot_pts = prot_pts[prot_pts[:, 2] <= z_thresh]
                else:
                    prot_pts = np.zeros((0, 3), dtype=np.float64)
            else:
                # Isolated worker exports 3MF directly and skips redundant Trimesh viewport copies;
                # the GUI parent reloads final_meshes from the exported 3MF archive.
                pts_3d = np.zeros((0, 3), dtype=np.float64)
                cols_3d = np.zeros((0, 3), dtype=np.float64)
                nrms_3d = np.zeros((0, 3), dtype=np.float64)
                layers = {}
                prot_pts = np.zeros((0, 3), dtype=np.float64)

            if _is_can():
                return None

            raw_ra = getattr(nd_res, "region_audit", None)
            if isinstance(raw_ra, list):
                reg_list = [r for r in raw_ra if isinstance(r, dict)]
                reg_audit = raw_ra
            elif isinstance(raw_ra, dict):
                reg_list = [r for r in (raw_ra.get("regions") or []) if isinstance(r, dict)]
                reg_audit = raw_ra
            else:
                reg_list = []
                reg_audit = []
            grid_infos = [r.get("grid_info") for r in reg_list if isinstance(r.get("grid_info"), dict)]
            req_res = grid_infos[0].get("requested_mm_per_px") if grid_infos else getattr(project, "resolution_mm_per_px", None)
            eff_u = float(sum(float(g.get("effective_mm_per_px_u", 0.0)) for g in grid_infos) / len(grid_infos)) if grid_infos else None
            eff_v = float(sum(float(g.get("effective_mm_per_px_v", 0.0)) for g in grid_infos) / len(grid_infos)) if grid_infos else None
            clamped_any = any(bool(g.get("clamped_by_budget", False)) for g in grid_infos)
            coverage_summary = {
                "painted_coverage_pct": float(
                    sum(float(r.get("painted_coverage_pct", 0.0)) for r in reg_list) / max(len(reg_list), 1)
                ) if reg_list else 100.0,
                "coverage_metric_scope": "sampled_valid_grid_cells_not_exhaustive_triangles",
                "low_coverage_warning": any(bool(r.get("low_coverage_warning", False)) for r in reg_list),
                "unpaintable_cells": int(sum(int(r.get("unpaintable_cells", 0)) for r in reg_list)),
                "paint_cells_count": int(sum(int(r.get("paint_cells_count", r.get("paint_cells", 0))) for r in reg_list)),
                "requested_mm_per_px": req_res,
                "effective_mm_per_px_u": round(eff_u, 4) if eff_u is not None else None,
                "effective_mm_per_px_v": round(eff_v, 4) if eff_v is not None else None,
                "clamped_by_budget": clamped_any,
                "low_memory_mode": budget.low_memory_mode,
                "budget_warnings": list(budget.warnings),
            }

            del orig_mf
            gc.collect()

            _emit_p(100, "Completato (Motore Non-Distruttivo)!")
            return {
                "run_id": rid,
                "worker_pid": wpid,
                "worker_isolated": bool(worker_isolated),
                "build_sha": bmeta.get("build_sha", "unknown"),
                "cancellation_mode": "none",
                "elapsed_s": round(time.perf_counter() - t0, 2),
                "engine_used": "nondestructive_multi_region" if raw_decor_regions else "nondestructive_boolean",
                "is_functional_printable": True,
                "export_kind": str(split_info.get("export_kind", "plate_split" if use_bed_export else "integral_unsplit_design")),
                "machine_fit_certified": bool(split_info.get("machine_fit_certified", False)),
                "nd_result": nd_res,
                "metrics": nd_res.metrics,
                "post_clamp_optics": nd_res.post_clamp_optics,
                "layer_cost_estimate": nd_res.layer_cost_estimate,
                "roi_summary": nd_res.roi_summary,
                "smart_hybrid_stats": nd_res.smart_hybrid_stats,
                "collision_audit": nd_res.collision_audit,
                "thickness_audit": nd_res.thickness_audit,
                "adaptive_wall_repair": (nd_res.thickness_audit or {}).get("adaptive_wall_repair", {}),
                "pre_repair_audit": nd_res.pre_repair_audit,
                "region_audit": reg_audit,
                "coverage_audit": coverage_summary,
                "unselected_faces_intact": getattr(nd_res, "unselected_faces_intact", {}),
                "split_summary": split_info,
                "exported_3mf": exported_3mfs,
                "target_srgb": nd_res.target_srgb,
                "simulated_srgb": nd_res.simulated_srgb,
                "final_meshes": final_meshes,
                "filament_colors_rgb01": filament_colors_rgb01,
                "pts_3d": pts_3d,
                "cols_3d": cols_3d,
                "nrms_3d": nrms_3d,
                "material_layers": layers,
                "protected_pts": prot_pts,
                "compute_backend_used": str(get_last_optical_backend_info().get("actual_backend", resolved_backend["backend"])),
                "compute_backend_details": get_last_optical_backend_info(),
                "stage_profile": profiler.summary(),
            }

        if not img_p.is_file():
            raise FileNotFoundError(f"Immagine non trovata: {img_p}")

        if not getattr(project, "allow_destructive_preview_fallback", False):
            raise GeometryGateError(
                "Motore non-distruttivo disabilitato senza autorizzazione esplicita di anteprima non-funzionale."
            )

        _emit_p(22, "Anteprima ottica heightfield NON-FUNZIONALE (solo preview esplicita)...")
        if model_p.is_file() and model_p.suffix.lower() in {".stl", ".obj", ".3mf"}:
            spec, xp_g, yp_g, z_top_g, valid_nodes = sample_arbitrary_mesh_to_grid(
                model_p, axis=project.decorable_axis, nx=120, ny=160
            )
            z_bot_g = spec._z_bot_grid
        else:
            spec = WavySurfaceSpec(width_mm=130.0, height_mm=180.0, base_thickness_mm=2.8, amp_x_mm=2.2, amp_y_mm=1.2, nx=120, ny=160)
            xp_g, yp_g = spec.grid_xy()
            z_top_g = spec.eval_z_top(xp_g, yp_g)
            z_bot_g = spec.eval_z_bottom(xp_g, yp_g)
            valid_nodes = np.ones((spec.ny, spec.nx), dtype=bool)

        if _is_can():
            return None

        _emit_p(45, "Proiezione immagine e calcolo LUT ottica...")
        target_nodal = apply_image_transform_to_grid(
            img_p,
            spec.nx,
            spec.ny,
            offset_xy=(float(project.image_offset_xy[0]), float(project.image_offset_xy[1])),
            scale=float(project.image_scale),
            rotation_deg=float(project.image_rotation_deg),
        )
        target_cell = 0.25 * (target_nodal[:-1, :-1] + target_nodal[:-1, 1:] + target_nodal[1:, :-1] + target_nodal[1:, 1:])
        lh = float(project.layer_height_mm)
        gamut = build_multifilament_gamut(filaments, model="kubelka_munk", layer_height_mm=lh, max_top_layers=preset.max_top_layers)
        roi_nodes_prev, _ = rasterize_roi_regions(
            list(getattr(project, "roi_regions", [])),
            spec.ny,
            spec.nx,
            image_offset_xy=(float(project.image_offset_xy[0]), float(project.image_offset_xy[1])),
            image_scale=float(project.image_scale),
            image_rotation_deg=float(project.image_rotation_deg),
            coord_space=str(getattr(project, "roi_coord_space", "image")),
        )
        if np.any(roi_nodes_prev):
            roi_c = roi_nodes_prev[:-1, :-1] | roi_nodes_prev[1:, 1:]
            state_cell, sim_cell, _ = match_image_adaptive_swap_budget(target_cell, gamut, roi_mask=roi_c)
        else:
            state_cell, sim_cell = match_image_to_gamut(target_cell, gamut)

        sim_nodal = np.zeros_like(target_nodal)
        sim_nodal[:-1, :-1] = sim_cell
        sim_nodal[-1, :-1] = sim_cell[-1, :]
        sim_nodal[:-1, -1] = sim_cell[:, -1]
        sim_nodal[-1, -1] = sim_cell[-1, -1]

        v_cells = valid_nodes[:-1, :-1] & valid_nodes[:-1, 1:] & valid_nodes[1:, :-1] & valid_nodes[1:, 1:]
        xs_vec = xp_g[0, :-1]
        ys_vec = yp_g[:-1, 0]
        pts_xy = np.column_stack([xp_g[valid_nodes], yp_g[valid_nodes]])
        fit_single = evaluate_plate_fit(pts_xy, brim_mm=5.0, prime_tower_mm=(35.0, 35.0))
        if fit_single.fits or not project.auto_split_kobra3:
            split_info = {"module_count": 1, "all_modules_fit_kobra3": fit_single.fits}
            tile_ranges = [(1, (0, spec.nx - 1), (0, spec.ny - 1))]
        else:
            plans, split_info = find_optimal_split_lines(v_cells, xs_vec, ys_vec, brim_mm=5.0, prime_tower_mm=(35.0, 35.0))
            tile_ranges = [(p.module_id, p.y_idx_range, p.z_idx_range) for p in plans]

        normals = compute_surface_normals(xp_g, yp_g, z_top_g)
        nz_nodal = np.clip(normals[..., 2], 0.40, 1.0)
        nz_cell = 0.25 * (nz_nodal[:-1, :-1] + nz_nodal[:-1, 1:] + nz_nodal[1:, :-1] + nz_nodal[1:, 1:])
        b_cell = gamut.base_idx[state_cell]
        t_cell = gamut.top_idx[state_cell]
        mm_cell = gamut.top_mm[state_cell]

        prev_run_id = uuid.uuid4().hex[:10]
        prev_stage = out_dir / f".staging_preview_{prev_run_id}"
        prev_pub = out_dir / f"preview_{prev_run_id}"
        prev_stage.mkdir(parents=True, exist_ok=True)
        staged_prev_names: list[str] = []
        last_parts = []
        try:
            for mid, (i0, i1), (j0, j1) in tile_ranges:
                ni1, nj1 = min(i1 + 1, spec.nx), min(j1 + 1, spec.ny)
                xg_s, yg_s, zt_s, zb_s = xp_g[j0:nj1, i0:ni1], yp_g[j0:nj1, i0:ni1], z_top_g[j0:nj1, i0:ni1], z_bot_g[j0:nj1, i0:ni1]
                vc_s = v_cells[j0 : nj1 - 1, i0 : ni1 - 1]
                if not np.any(vc_s):
                    continue
                sc_t, sc_b, sc_mm, nz_s = t_cell[j0 : nj1 - 1, i0 : ni1 - 1], b_cell[j0 : nj1 - 1, i0 : ni1 - 1], mm_cell[j0 : nj1 - 1, i0 : ni1 - 1], nz_cell[j0 : nj1 - 1, i0 : ni1 - 1]
                max_shell_tz = max(float(min(4 * lh / 0.40, float(np.min(zt_s - zb_s)) - 1.0)), lh + 0.16)
                z_base_top = zt_s - max_shell_tz
                parts = [("Core_Structural", _build_cell_mask_solid(xg_s, yg_s, z_base_top, zb_s, vc_s), MaterialSpec(filaments[0].name, filaments[0].rgb, int(phys_slots[0])))]
                surf_fil = np.where(sc_t >= 0, sc_t, sc_b)
                tz_surf = np.where(sc_t >= 0, np.clip(sc_mm / nz_s, lh, max_shell_tz - 0.16), max_shell_tz)
                for f_idx, fil in enumerate(filaments):
                    sm = vc_s & (surf_fil == f_idx)
                    if np.any(sm):
                        tz_n = np.minimum(_cell_thickness_to_nodal(tz_surf, sm, lh), max_shell_tz)
                        m_s = _build_cell_mask_solid(xg_s, yg_s, zt_s, zt_s - tz_n, sm)
                        if len(m_s.vertices) > 0:
                            parts.append((f"Surface_F{f_idx}", m_s, MaterialSpec(fil.name, fil.rgb, int(phys_slots[f_idx]))))
                fname = f"studio_preview_mod_{mid}.3mf"
                out_3mf = prev_stage / fname
                span_x = float(xg_s.max() - xg_s.min())
                export_multimaterial_3mf(parts, out_3mf, bed_center_xy=(min(127.5, 10.0 + 0.5 * span_x), 127.5))
                validate_3mf_archive(out_3mf)
                staged_prev_names.append(fname)
                last_parts = parts

            if _is_can():
                shutil.rmtree(prev_stage, ignore_errors=True)
                return None
            shutil.move(str(prev_stage), str(prev_pub))
        except Exception:
            shutil.rmtree(prev_stage, ignore_errors=True)
            raise

        exported_paths = [str(prev_pub / fn) for fn in staged_prev_names]
        metrics = evaluate_image_metrics(target_nodal, sim_nodal, blur_sigma_px=1.5)
        pts_3d = np.stack([xp_g[valid_nodes], yp_g[valid_nodes], z_top_g[valid_nodes]], axis=-1)
        cols_3d = sim_nodal[valid_nodes]
        nrms_3d = normals[valid_nodes]
        _, _, _, layers = _sample_parts_for_viewport(last_parts) if last_parts else (None, None, None, {})
        _emit_p(100, "Anteprima ottica non-funzionale completata.")
        return {
            "run_id": rid,
            "worker_pid": wpid,
            "worker_isolated": bool(worker_isolated),
            "build_sha": bmeta.get("build_sha", "unknown"),
            "cancellation_mode": "none",
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "engine_used": "conformal_grid_non_functional_preview",
            "is_functional_printable": False,
            "metrics": {k: round(v, 4) for k, v in metrics.items()},
            "collision_audit": {"note": "Non-functional heightfield preview only; rear geometry NOT preserved"},
            "thickness_audit": {},
            "split_summary": split_info,
            "exported_3mf": exported_paths,
            "target_srgb": target_nodal,
            "simulated_srgb": sim_nodal,
            "pts_3d": pts_3d,
            "cols_3d": cols_3d,
            "nrms_3d": nrms_3d,
            "material_layers": layers,
            "protected_pts": None,
        }
    finally:
        cleanup_thread_gl_resources()


def _terminate_and_reap_child(proc: subprocess.Popen[str] | None) -> bool:
    """Ensure any live child subprocess is terminated, killed if needed, and reaped safely."""
    if proc is None:
        return False
    killed_or_terminated = False
    try:
        if proc.poll() is None:
            killed_or_terminated = True
            try:
                proc.terminate()
            except Exception:
                pass
            try:
                proc.wait(timeout=1.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
                try:
                    proc.wait(timeout=2.0)
                except Exception:
                    pass
    finally:
        if proc.stdout is not None:
            try:
                proc.stdout.close()
            except Exception:
                pass
    return killed_or_terminated


class EngineRunWorker(QThread):
    """Run SurfaceForge Non-Destructive or Conformal engine, splitting, and multi-part 3MF export off GUI thread."""

    progress = Signal(int, str)
    finished_ok = Signal(dict)
    failed = Signal(str)
    failed_diagnostic = Signal(dict)
    cancelled = Signal()

    def __init__(
        self,
        project: StudioProject,
        *,
        preloaded_mesh: trimesh.Trimesh | None = None,
        preloaded_raycaster: SharedMeshRaycaster | None = None,
        conservative_extra_margin_mm: float = 0.0,
        isolate_process: bool = False,
        force_terminate_grace_s: float = 1.2,
        watchdog_interval_s: float = 0.25,
        inject_fault_mode: str = "",
    ) -> None:
        super().__init__()
        self.project = project
        self._preloaded_mesh = preloaded_mesh
        self._preloaded_raycaster = preloaded_raycaster
        self._conservative_extra_margin_mm = float(conservative_extra_margin_mm)
        self.isolate_process = bool(isolate_process)
        self.force_terminate_grace_s = max(0.1, float(force_terminate_grace_s))
        self.watchdog_interval_s = max(0.02, float(watchdog_interval_s))
        self.inject_fault_mode = str(inject_fault_mode or "").strip()
        self._cancelled = False
        self._cancel_flag_path: Path | None = None
        self.run_id: str = uuid.uuid4().hex[:10]
        self.last_crash_diagnostic_path: Path | None = None
        self.last_cancellation_mode: str = "none"
        self.native_state_tainted: bool = False

    def cancel(self) -> None:
        self._cancelled = True
        if self._cancel_flag_path is not None:
            try:
                self._cancel_flag_path.parent.mkdir(parents=True, exist_ok=True)
                self._cancel_flag_path.write_text("cancel\n", encoding="utf-8")
            except Exception:
                pass

    def _run_isolated_subprocess(self) -> None:
        from desktop.isolated_engine_worker import (
            EXIT_CANCELLED,
            EXIT_GEOMETRY_GATE,
            _cleanup_staging_dirs,
            load_3mf_parts_for_studio,
        )

        out_dir = resolve_output_dir(self.project.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        work_dir = Path(tempfile.mkdtemp(prefix=f"sf_iso_{self.run_id}_"))
        req_json = work_dir / "job_request.json"
        res_json = work_dir / "job_result.json"
        diag_json = work_dir / "job_diagnostic.json"
        preview_npz = work_dir / "job_preview.npz"
        cancel_flag = work_dir / "cancel.flag"
        fh_log = get_user_data_dir() / "diagnostics" / f"faulthandler_worker_{self.run_id}.log"
        self._cancel_flag_path = cancel_flag

        last_stage = "spawning_isolated_worker"
        tail_lines: deque[str] = deque(maxlen=80)
        proc: subprocess.Popen[str] | None = None

        try:
            req_payload = {
                "run_id": self.run_id,
                "parent_pid": os.getpid(),
                "project_dict": self.project.to_dict(),
                "output_dir": str(out_dir),
                "conservative_extra_margin_mm": float(self._conservative_extra_margin_mm),
                "result_json_path": str(res_json),
                "diagnostic_json_path": str(diag_json),
                "preview_npz_path": str(preview_npz),
                "cancel_flag_path": str(cancel_flag),
                "faulthandler_log_path": str(fh_log),
                "inject_fault_mode": self.inject_fault_mode,
            }
            req_json.write_text(json.dumps(req_payload, indent=2), encoding="utf-8")

            parent_budget = ResourceBudget(
                preview_ram_limit_gb=float(getattr(self.project, "ram_preview_budget_gb", 8.0)),
                final_ram_limit_gb=float(getattr(self.project, "ram_final_budget_gb", 16.0)),
                min_system_free_gb=float(getattr(self.project, "ram_min_free_gb", 6.0)),
                vram_budget_gb=float(getattr(self.project, "vram_budget_gb", 6.0)),
                emergency_system_free_gb=1.5,
                process_tree_root_pid=os.getpid(),
            )
            trim_process_working_set_best_effort()
            mem_start_pm = read_process_memory_mb()
            mem_start_sys = read_system_memory_gb()
            mem_start_gpu = read_gpu_memory_mb(force=True)
            memory_at_start: dict[str, object] = {
                "parent_memory_mb": mem_start_pm,
                "system_memory_gb": mem_start_sys,
                "gpu_memory_mb": mem_start_gpu,
            }
            wdims = _estimate_project_workload_dims(self.project)
            memory_plan = estimate_nondestructive_run_memory_mb(
                wdims["face_count"],
                wdims["grid_cells"],
                wdims["tile_count"],
                is_isolated_gui=True,
                parent_private_mb=float(mem_start_pm.get("private_mb", 0.0)),
                emergency_reserve_gb=float(parent_budget.emergency_system_free_gb),
                available_gb=float(mem_start_sys.get("available_gb", 0.0)),
                commit_avail_gb=float(mem_start_sys.get("commit_avail_gb", mem_start_sys.get("available_gb", 0.0))),
            )
            if not bool(memory_plan.get("feasible", True)):
                guidance_s = str(memory_plan.get("guidance_it", "") or "").strip()
                raise MemoryBudgetExceededError(
                    "Preflight memoria insufficiente prima dello spawn worker isolato: "
                    + str(memory_plan.get("reason", "host_memory_shortfall"))
                    + (f" — {guidance_s}" if guidance_s else "")
                )
            parent_budget.preflight_check(
                "parent_before_spawn",
                estimated_mb=float(memory_plan.get("estimated_incremental_ram_mb", 32.0)),
                mode="final",
            )

            if is_frozen():
                cmd = [sys.executable, "--engine-worker-job", str(req_json)]
            else:
                cmd = [sys.executable, "-m", "desktop.app", "--engine-worker-job", str(req_json)]

            env = os.environ.copy()
            env["SURFACEFORGE_USER_DATA_DIR"] = str(get_user_data_dir())
            env["SURFACEFORGE_NO_DIALOGS"] = "1"
            env["PYTHONFAULTHANDLER"] = "1"

            popen_kw: dict[str, object] = {
                "stdout": subprocess.PIPE,
                "stderr": subprocess.STDOUT,
                "text": True,
                "encoding": "utf-8",
                "errors": "replace",
                "bufsize": 1,
                "env": env,
            }
            if sys.platform == "win32":
                popen_kw["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)

            self.progress.emit(5, f"Avvio worker nativo isolato (run {self.run_id})...")
            proc = subprocess.Popen(cmd, **popen_kw)  # type: ignore[arg-type]
            worker_pid = int(proc.pid)

            q_lines: queue.Queue[str | None] = queue.Queue()

            def _reader() -> None:
                assert proc is not None and proc.stdout is not None
                try:
                    for raw_ln in proc.stdout:
                        q_lines.put(raw_ln)
                except Exception:
                    pass
                finally:
                    q_lines.put(None)

            t_read = threading.Thread(target=_reader, daemon=True)
            t_read.start()

            saw_eof = False
            cancel_sent_t: float | None = None
            forced_kill = False
            last_wd_t = 0.0
            watchdog_stats: dict[str, object] = {
                "samples": 0,
                "interval_s": float(self.watchdog_interval_s),
                "peak_tree_ws_mb": 0.0,
                "peak_tree_private_mb": 0.0,
                "min_sys_avail_gb": None,
                "min_commit_avail_gb": None,
                "peak_vram_used_mb": float(mem_start_gpu.get("used_mb", 0.0)),
                "triggered": False,
                "trigger_reason": None,
            }

            while True:
                while True:
                    try:
                        ln = q_lines.get_nowait()
                    except queue.Empty:
                        break
                    if ln is None:
                        saw_eof = True
                        break
                    s = ln.strip()
                    if not s:
                        continue
                    if s.startswith("__SF_EVT__:"):
                        try:
                            ev = json.loads(s[len("__SF_EVT__:") :])
                            if isinstance(ev, dict):
                                pct = int(ev.get("pct", 0))
                                msg = str(ev.get("msg", ""))
                                last_stage = str(ev.get("stage", msg or last_stage))
                                self.progress.emit(pct, msg)
                        except Exception:
                            pass
                    else:
                        tail_lines.append(s)

                now_t = time.perf_counter()
                if (now_t - last_wd_t) >= float(self.watchdog_interval_s):
                    last_wd_t = now_t
                    try:
                        chk_wd = parent_budget.check_memory(f"parent_watchdog:{last_stage}", mode="final")
                        watchdog_stats["samples"] = int(watchdog_stats["samples"]) + 1
                        watchdog_stats["peak_tree_ws_mb"] = round(
                            max(float(watchdog_stats["peak_tree_ws_mb"]), float(chk_wd.get("tree_working_set_mb", 0.0))),
                            2,
                        )
                        watchdog_stats["peak_tree_private_mb"] = round(
                            max(float(watchdog_stats["peak_tree_private_mb"]), float(chk_wd.get("tree_private_mb", 0.0))),
                            2,
                        )
                        avail_w = float(chk_wd.get("available_gb", 0.0))
                        if avail_w > 0.0:
                            prev_min = watchdog_stats["min_sys_avail_gb"]
                            watchdog_stats["min_sys_avail_gb"] = round(
                                avail_w if prev_min is None else min(float(prev_min), avail_w), 2
                            )
                        comm_w = float(chk_wd.get("commit_avail_gb", avail_w))
                        if comm_w > 0.0:
                            prev_cmin = watchdog_stats["min_commit_avail_gb"]
                            watchdog_stats["min_commit_avail_gb"] = round(
                                comm_w if prev_cmin is None else min(float(prev_cmin), comm_w), 2
                            )
                        gm_w = read_gpu_memory_mb(min_interval_s=1.0)
                        watchdog_stats["peak_vram_used_mb"] = round(
                            max(float(watchdog_stats["peak_vram_used_mb"]), float(gm_w.get("used_mb", 0.0))),
                            1,
                        )
                    except MemoryBudgetExceededError as wd_exc:
                        watchdog_stats["samples"] = int(watchdog_stats["samples"]) + 1
                        watchdog_stats["triggered"] = True
                        watchdog_stats["trigger_reason"] = str(wd_exc)
                        try:
                            cancel_flag.write_text("cancel\n", encoding="utf-8")
                        except Exception:
                            pass
                        _terminate_and_reap_child(proc)
                        _cleanup_staging_dirs(out_dir, run_id=self.run_id)
                        post_reap_memory: dict[str, object] = {
                            "parent_memory_mb": read_process_memory_mb(),
                            "process_tree_mb": read_process_tree_memory_mb(root_pid=os.getpid()),
                            "system_memory_gb": read_system_memory_gb(),
                            "gpu_memory_mb": read_gpu_memory_mb(force=True),
                        }
                        crash_p = write_crash_diagnostic(
                            run_id=self.run_id,
                            worker_name="EngineRunWorker[isolated_watchdog]",
                            last_stage=last_stage,
                            exc=wd_exc,
                            traceback_text=traceback.format_exc(),
                            project=self.project,
                            worker_pid=worker_pid,
                            isolate_process=True,
                            native_state_tainted=False,
                            extra={
                                "watchdog_triggered": True,
                                "parent_watchdog": watchdog_stats,
                                "memory_at_start": memory_at_start,
                                "memory_plan": memory_plan,
                                "post_reap_memory": post_reap_memory,
                            },
                        )
                        self.last_crash_diagnostic_path = crash_p
                        LOGGER.error(
                            "Watchdog RAM padre attivato (run_id=%s, pid=%d, stage=%s, diag=%s): %s",
                            self.run_id,
                            worker_pid,
                            last_stage,
                            crash_p,
                            wd_exc,
                        )
                        self.failed.emit(f"{wd_exc} [diag: {crash_p.name}]")
                        return

                if self._cancelled:
                    if not cancel_flag.is_file():
                        try:
                            cancel_flag.write_text("cancel\n", encoding="utf-8")
                        except Exception:
                            pass
                    if cancel_sent_t is None:
                        cancel_sent_t = time.perf_counter()
                    if proc.poll() is None and (time.perf_counter() - cancel_sent_t) >= self.force_terminate_grace_s:
                        forced_kill = _terminate_and_reap_child(proc) or True

                if proc.poll() is not None and (saw_eof or self._cancelled):
                    break
                time.sleep(0.03)

            t_read.join(timeout=1.0)
            rc = int(proc.returncode if proc.returncode is not None else -1)

            if self._cancelled or rc == EXIT_CANCELLED:
                _terminate_and_reap_child(proc)
                _cleanup_staging_dirs(out_dir, run_id=self.run_id)
                self.last_cancellation_mode = "isolated_process_terminated" if forced_kill else "cooperative"
                LOGGER.info(
                    "Worker isolato annullato (run_id=%s, pid=%d, rc=%d, mode=%s)",
                    self.run_id,
                    worker_pid,
                    rc,
                    self.last_cancellation_mode,
                )
                self.cancelled.emit()
                return

            if rc == 0 and res_json.is_file():
                res = json.loads(res_json.read_text(encoding="utf-8"))
                if res.get("status") == "ok":
                    npz_raw = str(res.pop("preview_npz_path", "") or "")
                    npz_p = Path(npz_raw) if npz_raw else Path("")
                    exp_list = list(res.get("exported_3mf") or [])
                    est_reload_mb = 0.0
                    if npz_raw and npz_p.is_file():
                        est_reload_mb += float(npz_p.stat().st_size) / (1024.0 * 1024.0) * 2.0
                    if res.get("is_functional_printable") and exp_list and Path(exp_list[0]).is_file():
                        try:
                            with zipfile.ZipFile(exp_list[0], "r") as zf:
                                uncomp_mb = sum(float(zi.file_size) for zi in zf.infolist()) / (1024.0 * 1024.0)
                        except Exception:
                            uncomp_mb = float(Path(exp_list[0]).stat().st_size) / (1024.0 * 1024.0) * 4.0
                        est_reload_mb += max(32.0, uncomp_mb * 2.2)

                    last_stage = "parent_result_reload"
                    pre_reload_tree = read_process_tree_memory_mb(root_pid=os.getpid())
                    pre_reload_sys = read_system_memory_gb()
                    parent_budget.preflight_check("parent_result_reload", estimated_mb=est_reload_mb, mode="final")

                    if npz_raw and npz_p.is_file():
                        with np.load(npz_p) as npz_d:
                            res["target_srgb"] = np.array(npz_d["target_srgb"])
                            res["simulated_srgb"] = np.array(npz_d["simulated_srgb"])
                            res["pts_3d"] = np.array(npz_d["pts_3d"])
                            res["cols_3d"] = np.array(npz_d["cols_3d"])
                            res["nrms_3d"] = np.array(npz_d["nrms_3d"])
                            prot_a = np.array(npz_d["protected_pts"])
                            res["protected_pts"] = prot_a if len(prot_a) > 0 else None

                    if res.get("is_functional_printable") and exp_list and Path(exp_list[0]).is_file():
                        raw_fils = self.project.filaments[:8]
                        fils = [Filament(f.name, tuple(int(c) for c in f.rgb), td_mm=float(f.td_mm)) for f in raw_fils]
                        pslots = (
                            validate_ace_physical_slots([f.slot for f in raw_fils])
                            if getattr(self.project, "preserve_physical_ace_slots", True)
                            else list(range(1, len(fils) + 1))
                        )
                        fm, fc, _ = load_3mf_parts_for_studio(exp_list[0], fils, physical_slots=pslots)
                        res["final_meshes"] = fm
                        res["filament_colors_rgb01"] = fc

                    parent_budget.check_memory("post_parent_result_reload", mode="final")
                    post_reload_tree = read_process_tree_memory_mb(root_pid=os.getpid())
                    post_reload_sys = read_system_memory_gb()
                    sp = res.get("stage_profile")
                    if not isinstance(sp, dict):
                        sp = {}
                        res["stage_profile"] = sp
                    sp["memory_at_start"] = memory_at_start
                    sp["memory_plan"] = memory_plan
                    sp["parent_watchdog"] = dict(watchdog_stats)
                    sp["post_reap_memory"] = {
                        "pre_reload_tree_mb": pre_reload_tree,
                        "pre_reload_sys_gb": pre_reload_sys,
                    }
                    sp["parent_reload_memory"] = {
                        "estimated_reload_mb": round(float(est_reload_mb), 2),
                        "pre_reload_tree_mb": pre_reload_tree,
                        "pre_reload_sys_gb": pre_reload_sys,
                        "post_reload_tree_mb": post_reload_tree,
                        "post_reload_sys_gb": post_reload_sys,
                    }
                    sp["peak_process_tree_ws_mb"] = round(
                        max(
                            float(sp.get("peak_process_tree_ws_mb") or sp.get("process_tree_ws_mb") or 0.0),
                            float(watchdog_stats["peak_tree_ws_mb"]),
                            float(post_reload_tree["tree_working_set_mb"]),
                        ),
                        2,
                    )
                    sp["peak_process_tree_private_mb"] = round(
                        max(
                            float(sp.get("peak_process_tree_private_mb") or sp.get("process_tree_private_mb") or 0.0),
                            float(watchdog_stats["peak_tree_private_mb"]),
                            float(post_reload_tree["tree_private_mb"]),
                        ),
                        2,
                    )
                    res["nd_result"] = None
                    res["cancellation_mode"] = "none"
                    self.finished_ok.emit(res)
                    return

            _cleanup_staging_dirs(out_dir, run_id=self.run_id)
            diag_data: dict[str, object] = {}
            if diag_json.is_file():
                try:
                    diag_data = json.loads(diag_json.read_text(encoding="utf-8"))
                except Exception:
                    diag_data = {}

            res_data: dict[str, object] = {}
            if res_json.is_file():
                try:
                    res_data = json.loads(res_json.read_text(encoding="utf-8"))
                except Exception:
                    res_data = {}

            if rc == EXIT_GEOMETRY_GATE or res_data.get("status") == "geometry_gate_failed":
                if diag_data:
                    self.failed_diagnostic.emit(diag_data)
                msg = str(res_data.get("error") or (diag_data.get("failures") or ["Gate geometrico P0 fallito."])[0])
                self.failed.emit(msg)
                return

            fh_tail = ""
            if fh_log.is_file():
                try:
                    fh_tail = fh_log.read_text(encoding="utf-8", errors="replace")[-4000:]
                except Exception:
                    fh_tail = ""

            err_msg = str(diag_data.get("exception_message") or res_data.get("error") or "")
            if not err_msg:
                err_msg = f"Processo nativo isolato terminato in modo anomalo (exit code {rc} / 0x{rc & 0xFFFFFFFF:08X}) alla fase '{last_stage}'."
            tb_text = str(diag_data.get("traceback") or fh_tail or "\n".join(tail_lines))
            crash_p = write_crash_diagnostic(
                run_id=self.run_id,
                worker_name="EngineRunWorker[isolated]",
                last_stage=str(diag_data.get("last_stage") or last_stage),
                exc=err_msg,
                traceback_text=tb_text,
                project=self.project,
                worker_pid=worker_pid,
                isolate_process=True,
                native_state_tainted=False,
                extra={
                    "child_exit_code": rc,
                    "child_exit_hex": f"0x{rc & 0xFFFFFFFF:08X}",
                    "faulthandler_tail": fh_tail,
                    "stdout_tail": list(tail_lines),
                    "parent_watchdog": watchdog_stats,
                },
            )
            self.last_crash_diagnostic_path = crash_p
            LOGGER.error(
                "Errore processo isolato (run_id=%s, pid=%d, rc=%d, stage=%s, diag=%s): %s",
                self.run_id,
                worker_pid,
                rc,
                last_stage,
                crash_p,
                err_msg,
            )
            self.failed.emit(f"{err_msg} [diag: {crash_p.name}]")
        except Exception as exc:
            _terminate_and_reap_child(proc)
            _cleanup_staging_dirs(out_dir, run_id=self.run_id)
            tb = traceback.format_exc()
            extra_sup: dict[str, object] = {}
            if "memory_at_start" in locals():
                extra_sup["memory_at_start"] = locals()["memory_at_start"]
            if "memory_plan" in locals():
                extra_sup["memory_plan"] = locals()["memory_plan"]
            extra_sup["post_reap_memory"] = {
                "parent_memory_mb": read_process_memory_mb(),
                "process_tree_mb": read_process_tree_memory_mb(root_pid=os.getpid()),
                "system_memory_gb": read_system_memory_gb(),
                "gpu_memory_mb": read_gpu_memory_mb(force=True),
            }
            crash_p = write_crash_diagnostic(
                run_id=self.run_id,
                worker_name="EngineRunWorker[isolated_supervisor]",
                last_stage=last_stage,
                exc=exc,
                traceback_text=tb,
                project=self.project,
                isolate_process=True,
                native_state_tainted=False,
                extra=extra_sup,
            )
            self.last_crash_diagnostic_path = crash_p
            LOGGER.exception("Errore supervisore worker isolato (run_id=%s, stage=%s, diag=%s)", self.run_id, last_stage, crash_p)
            self.failed.emit(f"{exc} [diag: {crash_p.name}]")
        finally:
            _terminate_and_reap_child(proc)
            self._cancel_flag_path = None
            shutil.rmtree(work_dir, ignore_errors=True)

    def run(self) -> None:
        if self.isolate_process:
            self._run_isolated_subprocess()
            return

        last_stage = {"stage": "inproc_startup"}
        try:
            if self.inject_fault_mode == "memory_abort":
                raise MemoryBudgetExceededError("Simulated memory abort (UAT-R10 fault injection)")
            if self.inject_fault_mode == "access_violation":
                raise OSError("exception: access violation reading 0xFFFFFFFFFFFFFFFF")

            def _on_prog(pct: int, msg: str) -> None:
                last_stage["stage"] = str(msg)
                self.progress.emit(int(pct), str(msg))

            res = execute_engine_pipeline(
                self.project,
                preloaded_mesh=self._preloaded_mesh,
                preloaded_raycaster=self._preloaded_raycaster,
                conservative_extra_margin_mm=self._conservative_extra_margin_mm,
                progress_cb=_on_prog,
                cancel_cb=lambda: bool(self._cancelled),
                failed_diagnostic_cb=self.failed_diagnostic.emit,
                run_id=self.run_id,
                worker_pid=os.getpid(),
                worker_isolated=False,
            )
            if res is None:
                self.last_cancellation_mode = "cooperative"
                self.cancelled.emit()
                return
            self.finished_ok.emit(res)
        except GeometryGateError as gate_exc:
            LOGGER.error("GeometryGateError in-process (run_id=%s): %s", self.run_id, gate_exc)
            self.failed.emit(str(gate_exc))
        except Exception as exc:
            tb = traceback.format_exc()
            is_av = ("access violation" in str(exc).lower()) or isinstance(exc, OSError and type(exc)) and ("access violation" in str(exc).lower())
            if is_av:
                self.native_state_tainted = True
            crash_p = write_crash_diagnostic(
                run_id=self.run_id,
                worker_name="EngineRunWorker[inproc]",
                last_stage=last_stage["stage"],
                exc=exc,
                traceback_text=tb,
                project=self.project,
                worker_pid=os.getpid(),
                isolate_process=False,
                native_state_tainted=is_av,
            )
            self.last_crash_diagnostic_path = crash_p
            LOGGER.exception("Eccezione EngineRunWorker (run_id=%s, stage=%s, diag=%s)", self.run_id, last_stage["stage"], crash_p)
            self.failed.emit(f"{exc} [diag: {crash_p.name}]")


def _infer_verified_tower_xy_from_3mf(threemf_path: Path) -> tuple[float, float]:
    """Compute a verified collision-free prime-tower origin from the actual bed-space geometry inside a 3MF."""
    ns = {"m": "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"}
    with zipfile.ZipFile(threemf_path, "r") as zf:
        root = ET.fromstring(zf.read("3D/3dmodel.model"))
    pts_list: list[np.ndarray] = []
    zs_list: list[np.ndarray] = []
    tx, ty = 0.0, 0.0
    item = root.find("./m:build/m:item", ns)
    if item is not None and "transform" in item.attrib:
        vals = [float(x) for x in item.attrib["transform"].split()]
        if len(vals) == 12:
            tx, ty = vals[9], vals[10]
    for v in root.findall(".//m:vertex", ns):
        pts_list.append([float(v.attrib["x"]) + tx, float(v.attrib["y"]) + ty])
        zs_list.append(float(v.attrib["z"]))
    if not pts_list:
        raise GeometryGateError(f"3MF {threemf_path.name} has zero vertices for prime tower inference.")
    pts = np.asarray(pts_list, dtype=np.float64)
    z_span = float(max(zs_list) - min(zs_list))
    from scipy.spatial import ConvexHull
    from engine.printability.plate_splitter import _find_prime_tower_slot
    hull = ConvexHull(pts)
    slot = _find_prime_tower_slot(pts[hull.vertices], brim_mm=5.0, prime_tower_mm=(35.0, 35.0))
    if slot is None:
        fit = evaluate_plate_fit(pts, z_height_mm=z_span, brim_mm=5.0, prime_tower_mm=(35.0, 35.0))
        if not fit.fits or fit.prime_tower_origin_xy_mm is None:
            raise GeometryGateError(f"Cannot infer collision-free prime tower for {threemf_path.name}: {fit.reason}")
        return float(fit.prime_tower_origin_xy_mm[0]), float(fit.prime_tower_origin_xy_mm[1])
    return float(slot[0]), float(slot[1])


def _parse_slicer_duration_seconds(raw: object) -> int | None:
    """Parse slicer estimated duration string (e.g. '1d 2h 3m 4s') into seconds, or None if missing/invalid."""
    if raw is None:
        return None
    text = str(raw).strip()
    if not text or text.upper() == "UNKNOWN":
        return None
    matches = re.findall(r"(\d+)\s*([dhms])", text.lower())
    if not matches:
        return None
    unit_mult = {"d": 86400, "h": 3600, "m": 60, "s": 1}
    return sum(int(val) * unit_mult[unit] for val, unit in matches)


def _format_duration_hms(seconds: int) -> str:
    """Format non-negative seconds compactly in slicer notation ('2h 06m 10s', '1d 02h 03m 04s', etc.)."""
    sec = max(0, int(seconds))
    days, rem = divmod(sec, 86400)
    hours, rem = divmod(rem, 3600)
    mins, secs = divmod(rem, 60)
    if days > 0:
        return f"{days}d {hours}h {mins:02d}m {secs:02d}s"
    if hours > 0:
        return f"{hours}h {mins:02d}m {secs:02d}s"
    if mins > 0:
        return f"{mins}m {secs:02d}s"
    return f"{secs}s"


class OfflineSlicerWorker(QThread):
    """Run AnycubicSlicerNext offline 8-slot batch slicing across all modules without dispatching any print job."""

    progress = Signal(int, str)
    finished_ok = Signal(dict)
    failed = Signal(str)
    cancelled = Signal()

    def __init__(
        self,
        threemf_targets: Path | list[Path | tuple[Path, dict | None]],
        project: StudioProject,
        source_kind: str = "external_diagnostic_3mf",
    ) -> None:
        super().__init__()
        if isinstance(threemf_targets, (str, Path)):
            self.targets: list[tuple[Path, dict | None]] = [(Path(threemf_targets), None)]
        else:
            self.targets = [
                (Path(t[0]), t[1]) if isinstance(t, tuple) else (Path(t), None)
                for t in threemf_targets
            ]
        if source_kind not in {"verified_session_export", "external_diagnostic_3mf"}:
            raise ValueError(f"Unsupported source_kind={source_kind!r}")
        self.project = project
        self.source_kind = source_kind
        self._cancelled = False

    def cancel(self) -> None:
        """Request cooperative cancellation (worker checks before/after each step & subprocess)."""
        self._cancelled = True

    def run(self) -> None:
        work_root = Path(tempfile.mkdtemp(prefix="sf_studio_slice_"))
        try:
            if self._cancelled:
                self.cancelled.emit()
                return
            if not self.targets:
                raise ValueError("Nessun file .3mf selezionato per lo slicing offline.")
            configured_slots = validate_ace_physical_slots([f.slot for f in self.project.filaments[:8]])
            bay_capacity = max(configured_slots)
            mod_reports: list[dict[str, object]] = []

            for idx, (t_path, mod_meta) in enumerate(self.targets):
                if self._cancelled:
                    self.cancelled.emit()
                    return
                pct = int(15 + (75 * idx) / max(1, len(self.targets)))
                self.progress.emit(pct, f"Slicing offline ({idx + 1}/{len(self.targets)}): {t_path.name}...")

                if mod_meta and "wipe_tower_xy" in mod_meta and mod_meta["wipe_tower_xy"] is not None:
                    wt_raw = mod_meta["wipe_tower_xy"]
                    wt_xy = (float(wt_raw[0]), float(wt_raw[1]))
                else:
                    wt_xy = _infer_verified_tower_xy_from_3mf(t_path)

                mod_work = work_root / f"mod_{idx + 1}"
                mod_work.mkdir(parents=True, exist_ok=True)
                ok, gcode, info = slice_with_versioned_profile(
                    t_path,
                    nozzle_mm=float(self.project.nozzle_mm),
                    layer_height_mm=float(self.project.layer_height_mm),
                    n_active_colors=len(configured_slots),
                    physical_slots=configured_slots,
                    bay_capacity=bay_capacity,
                    sparse_infill_density=self.project.infill_density,
                    enable_support=1,
                    wipe_tower_xy=wt_xy,
                    arrange=0,
                    work_dir=mod_work,
                )
                if self._cancelled:
                    self.cancelled.emit()
                    return
                if not ok or gcode is None:
                    self.failed.emit(f"Slicing fallito su {t_path.name}: {info}")
                    return

                bd = analyze_gcode_breakdown(gcode)
                if self._cancelled:
                    self.cancelled.emit()
                    return

                expected_slots = list(info.get("used_physical_slots") or [])
                slot_check = verify_gcode_model_slots(bd, expected_slots, configured_slots)
                if not slot_check["passed"]:
                    self.failed.emit(
                        f"Mismatch slot estrusione modello G-code su {t_path.name}: " + "; ".join(slot_check["errors"])
                    )
                    return

                est_sec = _parse_slicer_duration_seconds(bd.get("time_normal"))
                bd["estimated_time_seconds"] = est_sec
                bd["estimated_time_status"] = "ESTIMATED_SLICER_OFFLINE" if est_sec is not None else "UNKNOWN"
                if est_sec is None:
                    bd["time_normal"] = "UNKNOWN"

                bd["module_index"] = idx + 1
                bd["threemf"] = str(t_path)
                bd["wipe_tower_xy"] = list(wt_xy)
                bd["active_color_count"] = info.get("active_color_count")
                bd["used_physical_slots"] = expected_slots
                bd["configured_physical_slots"] = configured_slots
                bd["actual_model_extruded_slots"] = slot_check["actual_model_extruded_slots"]
                bd["slot_verification"] = slot_check
                bd["loaded_bay_count"] = info.get("loaded_bay_count")
                bd["offline_only_note"] = "Slicing locale offline completato; nessuna stampa fisica avviata."
                mod_reports.append(bd)

            if self._cancelled:
                self.cancelled.emit()
                return

            per_module_times = [
                {
                    "module_index": int(m["module_index"]),
                    "threemf_name": Path(str(m["threemf"])).name,
                    "time_normal": m["time_normal"],
                    "estimated_time_seconds": m["estimated_time_seconds"],
                    "estimated_time_status": m["estimated_time_status"],
                }
                for m in mod_reports
            ]
            if all(m["estimated_time_seconds"] is not None for m in mod_reports):
                total_time_seconds: int | None = sum(int(m["estimated_time_seconds"]) for m in mod_reports)
                total_time_formatted = _format_duration_hms(total_time_seconds)
                time_estimate_status = "ESTIMATED_SLICER_OFFLINE"
            else:
                total_time_seconds = None
                total_time_formatted = "UNKNOWN"
                time_estimate_status = "UNKNOWN"

            self.progress.emit(100, f"Slicing offline completato ({len(mod_reports)} moduli)!")
            total_g = round(sum(float(m.get("total_slicer_filament_g", 0.0)) for m in mod_reports), 2)
            total_swaps = sum(int(m.get("tool_changes", 0)) for m in mod_reports)
            if self._cancelled:
                self.cancelled.emit()
                return
            self.finished_ok.emit({
                "module_count": len(mod_reports),
                "modules": mod_reports,
                "threemf": mod_reports[0]["threemf"],
                "time_normal": total_time_formatted,
                "total_time_normal": total_time_formatted,
                "total_time_seconds": total_time_seconds,
                "time_estimate_status": time_estimate_status,
                "time_source_note": "Tempo stimato dallo slicer offline (NON misurato fisicamente)",
                "per_module_times": per_module_times,
                "total_slicer_filament_g": total_g,
                "tool_changes": total_swaps,
                "source_kind": self.source_kind,
                "is_verified_session_export": self.source_kind == "verified_session_export",
                "cancellation_mode": "cooperative",
                "offline_only_note": "Slicing locale offline completato su tutti i moduli; nessun G-code inviato alla macchina e nessuna stampa fisica avviata.",
            })
        except Exception as exc:
            self.failed.emit(str(exc))
        finally:
            shutil.rmtree(work_root, ignore_errors=True)


class ParetoBenchmarkWorker(QThread):
    """Compare P0_BASELINE and SMART HYBRID profiles on identical CAD/artwork/ROI without mutating exports."""

    progress = Signal(int, str)
    finished_ok = Signal(dict)
    failed = Signal(str)
    cancelled = Signal()

    def __init__(self, project: StudioProject, nx: int = 64, ny: int = 48) -> None:
        super().__init__()
        self.project = project
        self.nx = int(nx)
        self.ny = int(ny)
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    def run(self) -> None:
        try:
            if self._cancelled:
                self.cancelled.emit()
                return
            self.progress.emit(10, "Inizializzazione confronto Pareto SMART HYBRID vs Baseline P0...")
            raw_fils = self.project.filaments[:8]
            if not raw_fils:
                raise ValueError("Selezionare almeno 1 filamento.")
            validate_ace_physical_slots([f.slot for f in raw_fils])
            filaments = [Filament(f.name, tuple(int(c) for c in f.rgb), td_mm=float(f.td_mm)) for f in raw_fils]

            model_p = resolve_resource_path(self.project.model_path)
            img_p = resolve_resource_path(self.project.image_path)
            if not model_p.is_file() or not img_p.is_file():
                raise FileNotFoundError("Modello CAD o immagine non trovati per confronto Pareto.")

            orig_mesh = trimesh.load(model_p, force="mesh")
            orig_mf = trimesh_to_manifold(orig_mesh, allow_repair=True)
            off_xy = (float(self.project.image_offset_xy[0]), float(self.project.image_offset_xy[1]))
            img_sc = float(self.project.image_scale)
            img_rot = float(self.project.image_rotation_deg)
            transformed, roi_nodes_aligned, roi_summary_aligned = transform_artwork_and_roi_to_grid(
                img_p,
                self.nx,
                self.ny,
                offset_xy=off_xy,
                scale=img_sc,
                rotation_deg=img_rot,
                roi_regions=list(getattr(self.project, "roi_regions", [])),
                default_coord_space=str(getattr(self.project, "roi_coord_space", "image")),
            )
            pil_img = Image.fromarray(np.round(np.flipud(transformed) * 255.0).astype(np.uint8))
            prot_boxes = [
                ((float(b[0][0]), float(b[0][1]), float(b[0][2])), (float(b[1][0]), float(b[1][1]), float(b[1][2])))
                for b in self.project.protected_boxes
            ]
            pmask = PaintableSurfaceMask(mode=self.project.decorable_axis or "+Z", min_normal_cos=0.25)
            prot_mask = ProtectedGeometryMask(
                protected_boxes_min_max=prot_boxes,
                min_structural_wall_mm=float(self.project.min_structural_wall_mm),
                protect_multi_hit_rear=True,
                protect_low_thickness_fallback="direct_color",
            )
            self.progress.emit(45, "Esecuzione profili SMART HYBRID e calcolo sezioni layer Z...")
            report = run_smart_hybrid_pareto_benchmark(
                orig_mesh,
                pil_img,
                filaments,
                paint_mask=pmask,
                protected_mask=prot_mask,
                roi_mask_nodes=roi_nodes_aligned,
                roi_summary_override=roi_summary_aligned,
                roi_coord_space=str(getattr(self.project, "roi_coord_space", "image")),
                image_transform=(off_xy, img_sc, img_rot),
                layer_height_mm=float(self.project.layer_height_mm),
                nx=self.nx,
                ny=self.ny,
                orig_manifold=orig_mf,
            )
            if self._cancelled:
                self.cancelled.emit()
                return
            self.progress.emit(100, "Confronto Pareto vs Baseline P0 completato.")
            self.finished_ok.emit(report)
        except Exception as exc:
            self.failed.emit(str(exc))


class OptionalPlateSplitWorker(QThread):
    """Run optional Plate Preparation / splitting against a configurable printer profile on demand."""

    progress = Signal(int, str)
    finished_ok = Signal(dict)
    failed = Signal(str)
    cancelled = Signal()

    def __init__(
        self,
        nd_result,
        project: StudioProject,
        out_dir: Path | str | None = None,
        *,
        integral_3mf_path: Path | str | None = None,
        part_tolerances: dict[str, float] | None = None,
    ) -> None:
        super().__init__()
        self.nd_result = nd_result
        self.project = project
        self.out_dir = out_dir
        self.integral_3mf_path = Path(integral_3mf_path) if integral_3mf_path is not None else None
        self.part_tolerances = dict(part_tolerances) if part_tolerances else None
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    def run(self) -> None:
        try:
            t0 = time.perf_counter()
            if self._cancelled:
                self.cancelled.emit()
                return
            raw_fils = self.project.filaments[:8]
            filaments = [Filament(f.name, tuple(int(c) for c in f.rgb), td_mm=float(f.td_mm)) for f in raw_fils]
            phys_slots = (
                validate_ace_physical_slots([f.slot for f in raw_fils])
                if getattr(self.project, "preserve_physical_ace_slots", True)
                else list(range(1, len(filaments) + 1))
            )
            nd_res = self.nd_result
            if (nd_res is None or not getattr(nd_res, "gate_passed", False)) and self.integral_3mf_path is not None and self.integral_3mf_path.is_file():
                from desktop.isolated_engine_worker import reconstruct_nd_result_from_3mf

                self.progress.emit(12, f"Ricostruzione solidi esatti da '{self.integral_3mf_path.name}'...")
                nd_res = reconstruct_nd_result_from_3mf(
                    self.integral_3mf_path,
                    self.project.model_path,
                    filaments,
                    physical_slots=phys_slots,
                    part_tolerances=self.part_tolerances,
                )
            if nd_res is None or not getattr(nd_res, "gate_passed", False):
                raise GeometryGateError("Eseguire prima una decorazione non-distruttiva valida (Gate PASS) prima dello split piatti.")
            printer_prof = resolve_project_printer_profile(self.project)
            out_dir = resolve_output_dir(self.out_dir if self.out_dir is not None else self.project.output_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            prot_boxes = [
                ((float(b[0][0]), float(b[0][1]), float(b[0][2])), (float(b[1][0]), float(b[1][1]), float(b[1][2])))
                for b in self.project.protected_boxes
            ]

            self.progress.emit(30, f"Preparazione piatti per '{printer_prof.name}' ({printer_prof.bed_x_mm:.0f}x{printer_prof.bed_y_mm:.0f} mm)...")
            split_info = split_nondestructive_assembly_to_bed(
                nd_res,
                filaments,
                out_dir,
                paint_axis=self.project.decorable_axis or "+Z",
                protected_boxes=prot_boxes,
                auto_split=True,
                physical_slots=phys_slots,
                brim_mm=5.0,
                prime_tower_mm=printer_prof.prime_tower_xy_mm,
                printer_profile=printer_prof,
            )
            if self._cancelled:
                self.cancelled.emit()
                return
            self.progress.emit(100, f"Preparazione piatti completata ({len(split_info['exported_paths'])} 3MF).")
            self.finished_ok.emit({
                "elapsed_s": round(time.perf_counter() - t0, 2),
                "printer_profile": printer_prof.name,
                "all_modules_fit_bed": bool(split_info.get("all_modules_fit_kobra3", False)),
                "machine_fit_certified": bool(split_info.get("machine_fit_certified", False)),
                "split_summary": split_info,
                "exported_3mf": list(split_info["exported_paths"]),
            })
        except Exception as exc:
            self.failed.emit(str(exc))

