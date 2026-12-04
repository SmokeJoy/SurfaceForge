"""Isolated subprocess runner & 3MF reload helpers for crash-resilient native CAD execution."""

from __future__ import annotations

import datetime as dt
import faulthandler
import json
import logging
import os
from pathlib import Path
import shutil
import sys
import traceback
from typing import Any
import xml.etree.ElementTree as ET
import zipfile

import manifold3d as m3d
import numpy as np
import trimesh

from desktop import STUDIO_VERSION, __version__
from desktop.build_info import get_build_metadata
from desktop.logging_utils import setup_studio_logging
from desktop.project_io import StudioProject
from desktop.runtime_paths import is_frozen, resolve_output_dir, resolve_resource_path
from engine.compute.gpu_backend import cleanup_thread_gl_resources
from engine.compute.resource_monitor import MemoryBudgetExceededError, read_process_memory_mb, read_system_memory_gb
from engine.export.threemf import MaterialSpec, stream_parse_3mf_model
from engine.geometry.nondestructive_engine import (
    GeometryGateError,
    NonDestructiveResult,
    _parse_3mf_affine_4x4,
    manifold_to_trimesh,
    trimesh_to_manifold,
    validate_ace_physical_slots,
)
from engine.optics.beer_lambert import Filament

LOGGER = logging.getLogger("surfaceforge.studio.isolated")

EXIT_OK = 0
EXIT_GEOMETRY_GATE = 21
EXIT_CANCELLED = 22
EXIT_RUNTIME_ERROR = 23


def _emit_evt(kind: str, **payload: Any) -> None:
    msg = {"kind": kind, **payload}
    try:
        print("__SF_EVT__:" + json.dumps(msg, ensure_ascii=False), flush=True)
    except Exception:
        pass


def _infer_filament_index_from_name(part_name: str, slot_i: int, slot_to_fidx: dict[int, int]) -> int:
    if part_name == "StructuralCore_F0":
        return 0
    for marker in ("_F",):
        if marker in part_name:
            tail = part_name.split(marker)[-1]
            digits = ""
            for ch in tail:
                if ch.isdigit():
                    digits += ch
                else:
                    break
            if digits:
                idx = int(digits)
                if idx >= 0:
                    return idx
    return int(slot_to_fidx.get(int(slot_i), max(0, int(slot_i) - 1)))


def load_3mf_parts_for_studio(
    threemf_path: str | Path,
    filaments: list[Filament],
    physical_slots: list[int] | None = None,
) -> tuple[dict[str, trimesh.Trimesh], dict[str, tuple[float, float, float]], list[tuple[str, trimesh.Trimesh, int]]]:
    """Load named meshes and filament assignments from a verified SurfaceForge 3MF without recomputing booleans."""
    p = Path(threemf_path)
    parsed_model = stream_parse_3mf_model(p)
    obj_map: dict[str, dict[str, object]] = parsed_model["objects"]  # type: ignore[assignment]
    build_items: list[dict[str, str | None]] = parsed_model["build_items"]  # type: ignore[assignment]

    part_slot_by_id: dict[str, int] = {}
    part_name_by_id: dict[str, str] = {}
    with zipfile.ZipFile(p, "r") as zf:
        if "Metadata/model_settings.config" in zf.namelist():
            cfg_root = ET.fromstring(zf.read("Metadata/model_settings.config"))
            for part in cfg_root.findall(".//part"):
                pid_attr = part.attrib.get("id")
                if not pid_attr:
                    continue
                ext_el = part.find("./metadata[@key='extruder']")
                name_el = part.find("./metadata[@key='name']")
                if ext_el is not None:
                    try:
                        part_slot_by_id[pid_attr] = int(str(ext_el.attrib.get("value", "-1")).strip())
                    except ValueError:
                        pass
                if name_el is not None:
                    part_name_by_id[pid_attr] = str(name_el.attrib.get("value", f"part_{pid_attr}"))

    slots = list(physical_slots) if physical_slots is not None else list(range(1, len(filaments) + 1))
    slot_to_fidx = {int(s): idx for idx, s in enumerate(slots)}

    resolved_instances: list[tuple[str, int, dict[str, object], np.ndarray]] = []
    for item in build_items:
        oid = item.get("objectid")
        if not oid or oid not in obj_map:
            continue
        m_item = _parse_3mf_affine_4x4(item.get("transform"))
        root_obj = obj_map[oid]
        if root_obj.get("has_components"):
            for comp in list(root_obj.get("components") or []):
                c_oid = comp.get("objectid")
                if not c_oid or c_oid not in obj_map:
                    continue
                c_obj = obj_map[c_oid]
                if not c_obj.get("has_mesh"):
                    continue
                m_comp = _parse_3mf_affine_4x4(comp.get("transform"))
                m_tot = m_comp @ m_item
                pname = part_name_by_id.get(c_oid, str(c_obj.get("name", f"obj_{c_oid}")))
                slot_i = part_slot_by_id.get(c_oid, 1)
                resolved_instances.append((pname, slot_i, c_obj, m_tot))
        elif root_obj.get("has_mesh"):
            pname = part_name_by_id.get(oid, str(root_obj.get("name", f"obj_{oid}")))
            slot_i = part_slot_by_id.get(oid, 1)
            resolved_instances.append((pname, slot_i, root_obj, m_item))

    by_name_parts: dict[str, list[trimesh.Trimesh]] = {}
    name_fidx: dict[str, int] = {}
    export_mesh_parts: list[tuple[str, trimesh.Trimesh, int]] = []
    for pname, slot_i, obj_rec, m_tot in resolved_instances:
        vs_raw = obj_rec.get("vertices")
        fs_raw = obj_rec.get("faces")
        vs = np.asarray(vs_raw, dtype=np.float64) if vs_raw is not None else np.zeros((0, 3), dtype=np.float64)
        fs = np.asarray(fs_raw, dtype=np.int64) if fs_raw is not None else np.zeros((0, 3), dtype=np.int64)
        if len(vs) == 0 or len(fs) == 0:
            continue
        vs_tx = vs if np.allclose(m_tot, np.eye(4), atol=1e-13) else (vs @ m_tot[:3, :3] + m_tot[3, :3])
        tm = trimesh.Trimesh(vertices=vs_tx, faces=fs, process=False)
        f_idx = _infer_filament_index_from_name(pname, slot_i, slot_to_fidx)
        f_idx = max(0, min(len(filaments) - 1, int(f_idx)))
        export_mesh_parts.append((pname, tm, f_idx))
        disp_name = "StructuralCore_F0" if pname == "StructuralCore_F0" else f"Decor_F{f_idx}"
        by_name_parts.setdefault(disp_name, []).append(tm)
        name_fidx[disp_name] = f_idx

    final_meshes: dict[str, trimesh.Trimesh] = {}
    filament_colors_rgb01: dict[str, tuple[float, float, float]] = {}
    for dname, tms in by_name_parts.items():
        merged = tms[0] if len(tms) == 1 else trimesh.util.concatenate(tms)
        f_idx = name_fidx[dname]
        fil = filaments[f_idx]
        final_meshes[dname] = merged
        filament_colors_rgb01[dname] = (fil.rgb[0] / 255.0, fil.rgb[1] / 255.0, fil.rgb[2] / 255.0)
    return final_meshes, filament_colors_rgb01, export_mesh_parts


def reconstruct_nd_result_from_3mf(
    threemf_path: str | Path,
    model_path: str | Path,
    filaments: list[Filament],
    physical_slots: list[int] | None = None,
    part_tolerances: dict[str, float] | None = None,
) -> NonDestructiveResult:
    """Reconstruct exact Manifolds from a verified integral 3MF for downstream Plate Prep splitting."""
    orig_mesh = trimesh.load(resolve_resource_path(model_path), force="mesh")
    orig_mf = trimesh_to_manifold(orig_mesh, allow_repair=True)
    final_meshes, _, export_mesh_parts = load_3mf_parts_for_studio(
        threemf_path, filaments, physical_slots=physical_slots
    )

    core_mf = m3d.Manifold()
    material_export_parts: list[tuple[str, m3d.Manifold, int]] = []
    by_fidx: dict[int, list[m3d.Manifold]] = {}
    tol_map = {str(k): float(v) for k, v in (part_tolerances or {}).items()}
    for pname, tm, f_idx in export_mesh_parts:
        mf = trimesh_to_manifold(tm, allow_repair=False)
        req_tol = tol_map.get(str(pname))
        if (
            req_tol is not None
            and np.isfinite(req_tol)
            and req_tol > 0.0
            and hasattr(mf, "set_tolerance")
            and hasattr(mf, "get_tolerance")
            and req_tol > float(mf.get_tolerance())
        ):
            mf = mf.set_tolerance(float(req_tol))
        if pname == "StructuralCore_F0":
            core_mf = mf if core_mf.is_empty() else (core_mf + mf)
        else:
            material_export_parts.append((pname, mf, int(f_idx)))
            by_fidx.setdefault(int(f_idx), []).append(mf)

    material_manifolds: dict[int, m3d.Manifold] = {}
    for f_idx, mlist in sorted(by_fidx.items()):
        material_manifolds[f_idx] = m3d.Manifold.batch_boolean(mlist, m3d.OpType.Add) if len(mlist) > 1 else mlist[0]

    meshes_map: dict[str, tuple[trimesh.Trimesh, int]] = {}
    for dname, tm in final_meshes.items():
        if dname == "StructuralCore_F0":
            meshes_map[dname] = (tm, 0)
        elif dname.startswith("Decor_F"):
            meshes_map[dname] = (tm, int(dname.split("Decor_F", 1)[1]))

    return NonDestructiveResult(
        original_manifold=orig_mf,
        core_manifold=core_mf,
        material_manifolds=material_manifolds,
        meshes=meshes_map,
        simulated_srgb=np.zeros((1, 1, 3), dtype=np.float64),
        target_srgb=np.zeros((1, 1, 3), dtype=np.float64),
        metrics={},
        collision_audit={},
        thickness_audit={},
        used_filament_indices=sorted({0, *material_manifolds.keys()}),
        solve_time_s=0.0,
        gate_passed=True,
        gate_failures=[],
        material_export_parts=material_export_parts,
    )


def _cleanup_staging_dirs(out_dir: Path, run_id: str | None = None) -> list[str]:
    removed: list[str] = []
    if not out_dir.is_dir():
        return removed
    rid = str(run_id).strip() if run_id else ""
    for cand in out_dir.iterdir():
        if not cand.is_dir() or not cand.name.startswith(".staging"):
            continue
        if rid and not (cand.name == f".staging_{rid}" or cand.name.startswith(f".staging_{rid}_")):
            continue
        try:
            shutil.rmtree(cand, ignore_errors=True)
            removed.append(cand.name)
        except Exception:
            pass
    return removed


def _sanitize_json_value(val: Any) -> Any:
    if isinstance(val, dict):
        return {str(k): _sanitize_json_value(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_sanitize_json_value(v) for v in val]
    if isinstance(val, Path):
        return str(val)
    if isinstance(val, np.ndarray):
        return val.tolist()
    if isinstance(val, (np.integer,)):
        return int(val)
    if isinstance(val, (np.floating,)):
        return float(val)
    if isinstance(val, (np.bool_,)):
        return bool(val)
    return val


def run_isolated_engine_job(job_request_path: Path) -> int:
    """Execute one EngineRunWorker job inside an isolated OS process with faulthandler & full diagnostics."""
    req = json.loads(Path(job_request_path).read_text(encoding="utf-8-sig"))
    run_id = str(req.get("run_id") or "run")
    fh_log_path = Path(req["faulthandler_log_path"])
    fh_log_path.parent.mkdir(parents=True, exist_ok=True)
    result_json_path = Path(req["result_json_path"])
    diag_json_path = Path(req["diagnostic_json_path"])
    preview_npz_path = Path(req["preview_npz_path"])
    cancel_flag_path = Path(req["cancel_flag_path"])
    out_dir = resolve_output_dir(req.get("output_dir") or "outputs/studio_exports")

    logger = setup_studio_logging()
    bmeta = get_build_metadata()
    pid = os.getpid()
    project = StudioProject.from_dict(dict(req["project_dict"]))
    conservative_extra_margin_mm = float(req.get("conservative_extra_margin_mm", 0.0))
    inject_fault_mode = str(req.get("inject_fault_mode", "") or "").strip().lower()
    raw_ppid = req.get("parent_pid")
    parent_pid = int(raw_ppid) if raw_ppid is not None and int(raw_ppid) > 0 else None

    last_stage = {"stage": "child_startup"}
    qt_app = None
    fh_stream = open(fh_log_path, "a", encoding="utf-8", errors="replace")
    faulthandler.enable(file=fh_stream, all_threads=True)

    logger.info(
        "Avvio worker isolato SurfaceForge (run_id=%s, pid=%d, build_sha=%s, frozen=%s, backend=%s, res=%s, fault=%s)",
        run_id,
        pid,
        bmeta.get("build_sha", "unknown"),
        is_frozen(),
        getattr(project, "compute_backend", "gpu_auto"),
        getattr(project, "resolution_mm_per_px", None),
        inject_fault_mode or "none",
    )
    _emit_evt("stage", pct=2, msg=f"Avvio processo isolato (PID {pid}, build {bmeta.get('build_sha', 'unknown')})...", stage="child_startup", pid=pid)

    from desktop.workers import execute_engine_pipeline

    try:
        # Ensure Qt QApplication exists on main thread of child process for RTX 4060 OpenGL 4.3 Compute
        qpa = os.environ.get("QT_QPA_PLATFORM", "").strip().lower()
        req_b = str(getattr(project, "compute_backend", "gpu_auto") or "gpu_auto").strip().lower()
        if qpa not in {"offscreen", "minimal"} and req_b not in {"cpu", "cpu_numpy", "cpu_only"}:
            try:
                from PySide6.QtWidgets import QApplication

                qt_app = QApplication.instance() or QApplication([])
            except Exception as qexc:
                logger.warning("QApplication child init non riuscita (fallback CPU sicuro): %s", qexc)

        if inject_fault_mode == "memory_abort":
            raise MemoryBudgetExceededError("Simulated memory abort (UAT-R10 fault injection)")
        if inject_fault_mode == "access_violation":
            raise OSError("exception: access violation reading 0xFFFFFFFFFFFFFFFF")
        if inject_fault_mode == "native_abort":
            fh_stream.write(f"[{dt.datetime.now().isoformat()}] Simulated native crash 0xC0000005 in pid={pid}\n")
            fh_stream.flush()
            os._exit(-1073741819)
        if inject_fault_mode == "slow_block":
            import time

            _emit_evt("stage", pct=65, msg="Elaborazione bloccata simulata (in attesa cancellazione)...", stage="slow_block", pid=pid)
            time.sleep(20.0)
            return EXIT_OK

        def _on_prog(pct: int, msg: str) -> None:
            last_stage["stage"] = str(msg)
            _emit_evt("stage", pct=int(pct), msg=str(msg), stage=str(msg), pid=pid)

        def _is_cancelled() -> bool:
            return cancel_flag_path.is_file()

        def _on_failed_diag(diag: dict[str, object]) -> None:
            payload = {
                "run_id": run_id,
                "worker_pid": pid,
                "build_sha": bmeta.get("build_sha", "unknown"),
                "core_version": str(__version__),
                "studio_version": str(STUDIO_VERSION),
                "is_frozen": is_frozen(),
                "last_stage": last_stage["stage"],
                "process_memory_mb": read_process_memory_mb(),
                "system_memory_gb": read_system_memory_gb(),
                **_sanitize_json_value(diag),
            }
            diag_json_path.parent.mkdir(parents=True, exist_ok=True)
            diag_json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        res = execute_engine_pipeline(
            project,
            conservative_extra_margin_mm=conservative_extra_margin_mm,
            progress_cb=_on_prog,
            cancel_cb=_is_cancelled,
            failed_diagnostic_cb=_on_failed_diag,
            run_id=run_id,
            worker_pid=pid,
            worker_isolated=True,
            parent_pid=parent_pid,
        )
        if res is None:
            removed = _cleanup_staging_dirs(out_dir, run_id=run_id)
            result_json_path.write_text(
                json.dumps(
                    {
                        "status": "cancelled",
                        "cancellation_mode": "cooperative",
                        "run_id": run_id,
                        "worker_pid": pid,
                        "cleaned_staging_dirs": removed,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            return EXIT_CANCELLED

        np.savez(
            preview_npz_path,
            target_srgb=np.asarray(res["target_srgb"]),
            simulated_srgb=np.asarray(res["simulated_srgb"]),
            pts_3d=np.asarray(res["pts_3d"]),
            cols_3d=np.asarray(res["cols_3d"]),
            nrms_3d=np.asarray(res["nrms_3d"]),
            protected_pts=np.asarray(res["protected_pts"]) if res.get("protected_pts") is not None else np.zeros((0, 3), dtype=np.float64),
        )
        part_tolerances: dict[str, float] = {}
        nd_obj = res.get("nd_result")
        if nd_obj is not None:
            core_mf = getattr(nd_obj, "core_manifold", None)
            if core_mf is not None and not core_mf.is_empty() and hasattr(core_mf, "get_tolerance"):
                part_tolerances["StructuralCore_F0"] = float(core_mf.get_tolerance())
            for ep_name, ep_mf, _ in list(getattr(nd_obj, "material_export_parts", []) or []):
                if ep_mf is not None and not ep_mf.is_empty() and hasattr(ep_mf, "get_tolerance"):
                    part_tolerances[str(ep_name)] = float(ep_mf.get_tolerance())
        serializable = {
            k: v
            for k, v in res.items()
            if k not in {"nd_result", "target_srgb", "simulated_srgb", "pts_3d", "cols_3d", "nrms_3d", "protected_pts", "final_meshes", "material_layers"}
        }
        serializable["part_tolerances"] = part_tolerances
        serializable["status"] = "ok"
        serializable["preview_npz_path"] = str(preview_npz_path)
        serializable["worker_isolated"] = True
        serializable["worker_pid"] = pid
        serializable["run_id"] = run_id
        serializable["build_sha"] = bmeta.get("build_sha", "unknown")
        serializable["cancellation_mode"] = "none"
        result_json_path.write_text(json.dumps(_sanitize_json_value(serializable), indent=2), encoding="utf-8")
        logger.info("Worker isolato completato con successo (run_id=%s, pid=%d, 3mf=%s)", run_id, pid, serializable.get("exported_3mf"))
        return EXIT_OK

    except GeometryGateError as gate_exc:
        _cleanup_staging_dirs(out_dir, run_id=run_id)
        tb = traceback.format_exc()
        logger.error("Worker isolato GeometryGateError (run_id=%s, pid=%d): %s\n%s", run_id, pid, gate_exc, tb)
        if not diag_json_path.is_file():
            diag_json_path.write_text(
                json.dumps(
                    {
                        "run_id": run_id,
                        "worker_pid": pid,
                        "build_sha": bmeta.get("build_sha", "unknown"),
                        "is_frozen": is_frozen(),
                        "exception_type": type(gate_exc).__name__,
                        "exception_message": str(gate_exc),
                        "traceback": tb,
                        "last_stage": last_stage["stage"],
                        "failures": [str(gate_exc)],
                        "process_memory_mb": read_process_memory_mb(),
                        "system_memory_gb": read_system_memory_gb(),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
        result_json_path.write_text(
            json.dumps(
                {
                    "status": "geometry_gate_failed",
                    "run_id": run_id,
                    "worker_pid": pid,
                    "error": str(gate_exc),
                    "diagnostic_json_path": str(diag_json_path),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return EXIT_GEOMETRY_GATE

    except Exception as exc:
        _cleanup_staging_dirs(out_dir, run_id=run_id)
        tb = traceback.format_exc()
        logger.exception("Worker isolato Runtime/Native Exception (run_id=%s, pid=%d, stage=%s): %s", run_id, pid, last_stage["stage"], exc)
        err_payload = {
            "run_id": run_id,
            "worker_pid": pid,
            "build_sha": bmeta.get("build_sha", "unknown"),
            "core_version": str(__version__),
            "studio_version": str(STUDIO_VERSION),
            "is_frozen": is_frozen(),
            "last_stage": last_stage["stage"],
            "exception_type": type(exc).__name__,
            "exception_message": str(exc),
            "traceback": tb,
            "process_memory_mb": read_process_memory_mb(),
            "system_memory_gb": read_system_memory_gb(),
            "compute_backend_requested": str(getattr(project, "compute_backend", "gpu_auto")),
            "resolution_mm_per_px": getattr(project, "resolution_mm_per_px", None),
        }
        diag_json_path.parent.mkdir(parents=True, exist_ok=True)
        diag_json_path.write_text(json.dumps(_sanitize_json_value(err_payload), indent=2), encoding="utf-8")
        result_json_path.write_text(
            json.dumps(
                {
                    "status": "error",
                    "run_id": run_id,
                    "worker_pid": pid,
                    "exception_type": type(exc).__name__,
                    "error": str(exc),
                    "diagnostic_json_path": str(diag_json_path),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return EXIT_RUNTIME_ERROR
    finally:
        cleanup_thread_gl_resources()
        try:
            faulthandler.disable()
        except Exception:
            pass
        try:
            fh_stream.flush()
            fh_stream.close()
        except Exception:
            pass
        _ = qt_app
