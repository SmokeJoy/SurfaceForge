"""GPU device capability discovery and OpenGL 4.3 Compute Shader acceleration with safe CPU fallback."""

from __future__ import annotations

import logging
import math
import os
import threading
from typing import Any

import numpy as np

from engine.compute.resource_monitor import read_gpu_memory_mb, read_system_memory_gb

LOGGER = logging.getLogger("surfaceforge.compute.gpu")

_GL_SHADER_STORAGE_BUFFER = 0x90D2
_GL_SHADER_STORAGE_BARRIER_BIT = 0x00002000

_DEVICE_CAP_CACHE: dict[str, Any] | None = None
_THREAD_GL = threading.local()

_LAB_TOPK_COMPUTE_SRC = """#version 430 core
layout(local_size_x = 128) in;

layout(std430, binding = 0) readonly buffer TargetBuf { vec4 targets[]; };
layout(std430, binding = 1) readonly buffer GamutBuf { vec4 gamut[]; };
layout(std430, binding = 2) writeonly buffer OutIdxBuf { uint out_idx[]; };

uniform int u_count;
uniform int u_gamut_len;
uniform int u_top_k;

void main() {
    int gid = int(gl_GlobalInvocationID.x);
    if (gid >= u_count) {
        return;
    }
    vec3 t = targets[gid].xyz;
    int k = min(u_top_k, min(16, u_gamut_len));

    float best_d[16];
    uint best_i[16];
    for (int s = 0; s < 16; ++s) {
        best_d[s] = 1e30;
        best_i[s] = 0u;
    }

    for (int m = 0; m < u_gamut_len; ++m) {
        vec3 d = t - gamut[m].xyz;
        float dist2 = dot(d, d);
        if (dist2 < best_d[k - 1]) {
            int pos = k - 1;
            while (pos > 0 && dist2 < best_d[pos - 1]) {
                best_d[pos] = best_d[pos - 1];
                best_i[pos] = best_i[pos - 1];
                pos--;
            }
            best_d[pos] = dist2;
            best_i[pos] = uint(m);
        }
    }

    int base_off = gid * u_top_k;
    for (int s = 0; s < u_top_k; ++s) {
        out_idx[base_off + s] = best_i[min(s, k - 1)];
    }
}
"""


def _is_headless_offscreen() -> bool:
    return os.environ.get("QT_QPA_PLATFORM", "").strip().lower() in {"offscreen", "minimal"}


def _probe_opengl_compute() -> dict[str, Any]:
    """Probe whether PySide6 can instantiate a real OpenGL 3.3 Core & 4.3 Compute context."""
    info: dict[str, Any] = {
        "gl33_available": False,
        "gl43_compute_available": False,
        "gl_vendor": "",
        "gl_renderer": "",
        "gl_version": "",
        "reason": "",
    }
    if _is_headless_offscreen():
        info["reason"] = "QT_QPA_PLATFORM=offscreen attivo (fallback CPU sicuro)"
        return info

    try:
        from PySide6.QtGui import QOffscreenSurface, QOpenGLContext, QSurfaceFormat
        from PySide6.QtOpenGL import QOpenGLFunctions_4_3_Core, QOpenGLShader, QOpenGLShaderProgram
        from PySide6.QtWidgets import QApplication
    except Exception as exc:
        info["reason"] = f"QtOpenGL non disponibile: {exc}"
        return info

    app = QApplication.instance()
    if app is None:
        if threading.current_thread() is not threading.main_thread():
            info["reason"] = "QApplication non inizializzata"
            return info
        try:
            app = QApplication([])
        except Exception as exc:
            info["reason"] = f"QApplication fallback error: {exc}"
            return info

    # Probe GL 4.3 Compute
    fmt = QSurfaceFormat()
    fmt.setVersion(4, 3)
    fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
    ctx = QOpenGLContext()
    ctx.setFormat(fmt)
    if not ctx.create():
        info["reason"] = "Contesto OpenGL 4.3 non creato"
        return info
    surf = QOffscreenSurface()
    surf.setFormat(fmt)
    surf.create()
    if not ctx.makeCurrent(surf):
        info["reason"] = "makeCurrent OpenGL 4.3 fallito"
        return info
    try:
        gl = QOpenGLFunctions_4_3_Core()
        if not gl.initializeOpenGLFunctions():
            info["reason"] = "initializeOpenGLFunctions(4.3) fallito"
            return info
        info["gl33_available"] = True
        info["gl_vendor"] = str(gl.glGetString(0x1F00) or "")
        info["gl_renderer"] = str(gl.glGetString(0x1F01) or "")
        info["gl_version"] = str(gl.glGetString(0x1F02) or "")
        prog = QOpenGLShaderProgram()
        ok_sh = prog.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Compute, _LAB_TOPK_COMPUTE_SRC)
        ok_lk = ok_sh and prog.link()
        info["gl43_compute_available"] = bool(ok_lk)
        if not ok_lk:
            info["reason"] = f"Compute shader link fallito: {prog.log()}"
    finally:
        ctx.doneCurrent()
    return info


def detect_compute_devices(*, force_refresh: bool = False) -> dict[str, Any]:
    """Detect actual CPU, RAM, NVIDIA GPU VRAM, and Qt OpenGL 3.3 / 4.3 Compute capabilities."""
    global _DEVICE_CAP_CACHE
    if not force_refresh and _DEVICE_CAP_CACHE is not None:
        return dict(_DEVICE_CAP_CACHE)

    sm = read_system_memory_gb()
    gm = read_gpu_memory_mb(force=force_refresh)
    gl_info = _probe_opengl_compute()
    gpu_renderer = gl_info.get("gl_renderer") or (gm["name"] if gm["available"] else "Software/Headless")
    is_real_gpu = bool(gm["available"]) or (
        gl_info["gl43_compute_available"] and "llvmpipe" not in gpu_renderer.lower() and "gdi generic" not in gpu_renderer.lower()
    )

    data = {
        "cpu_threads": int(os.cpu_count() or 1),
        "ram_total_gb": sm["total_gb"],
        "ram_available_gb": sm["available_gb"],
        "gpu_detected": bool(is_real_gpu),
        "gpu_name": str(gm["name"] if gm["available"] else gpu_renderer),
        "vram_total_mb": float(gm["total_mb"]),
        "vram_free_mb": float(gm["free_mb"]),
        "gl33_available": bool(gl_info["gl33_available"]),
        "gl43_compute_available": bool(gl_info["gl43_compute_available"]),
        "gl_version": str(gl_info["gl_version"]),
        "fallback_reason": str(gl_info["reason"]),
    }
    _DEVICE_CAP_CACHE = data
    return dict(data)


def resolve_compute_backend(requested: str = "gpu_auto") -> dict[str, str]:
    """Choose active optical/image matching compute backend cleanly with explicit reason."""
    req = str(requested or "gpu_auto").strip().lower()
    if req in {"cpu", "cpu_numpy"}:
        return {"requested": req, "backend": "cpu_numpy", "reason": "Selezionato manualmente CPU NumPy"}

    caps = detect_compute_devices()
    if caps["gl43_compute_available"] and caps["gpu_detected"]:
        return {
            "requested": req,
            "backend": "gpu_opengl_compute",
            "reason": f"OpenGL 4.3 Compute attivo su {caps['gpu_name']}",
        }
    return {
        "requested": req,
        "backend": "cpu_numpy",
        "reason": caps["fallback_reason"] or "OpenGL 4.3 Compute non disponibile (fallback CPU sicuro)",
    }


def _get_thread_compute_runner():
    """Return a cached thread-local (ctx, surf, gl, prog) tuple for OpenGL 4.3 Compute."""
    runner = getattr(_THREAD_GL, "runner", None)
    if runner is not None:
        return runner

    from PySide6.QtGui import QOffscreenSurface, QOpenGLContext, QSurfaceFormat
    from PySide6.QtOpenGL import QOpenGLFunctions_4_3_Core, QOpenGLShader, QOpenGLShaderProgram
    from PySide6.QtWidgets import QApplication

    if _is_headless_offscreen():
        raise RuntimeError("Headless offscreen platform active")
    if QApplication.instance() is None:
        raise RuntimeError("QApplication not initialized")

    fmt = QSurfaceFormat()
    fmt.setVersion(4, 3)
    fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
    ctx = QOpenGLContext()
    ctx.setFormat(fmt)
    if not ctx.create():
        raise RuntimeError("Failed to create OpenGL 4.3 Compute context")
    surf = QOffscreenSurface()
    surf.setFormat(fmt)
    surf.create()
    if not ctx.makeCurrent(surf):
        raise RuntimeError("Failed makeCurrent on QOffscreenSurface")

    gl = QOpenGLFunctions_4_3_Core()
    if not gl.initializeOpenGLFunctions():
        ctx.doneCurrent()
        raise RuntimeError("Failed to initialize OpenGL 4.3 Core functions")

    prog = QOpenGLShaderProgram()
    if not prog.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Compute, _LAB_TOPK_COMPUTE_SRC) or not prog.link():
        log_msg = prog.log()
        ctx.doneCurrent()
        raise RuntimeError(f"Compute shader link error: {log_msg}")

    ctx.doneCurrent()
    runner = (ctx, surf, gl, prog)
    _THREAD_GL.runner = runner
    return runner


def gpu_match_lab_to_gamut(
    target_lab_flat: np.ndarray,
    gamut_lab: np.ndarray,
    *,
    top_k: int = 8,
    vram_budget_mb: float = 4096.0,
    prefer_gpu: bool = True,
) -> tuple[np.ndarray, str, dict[str, Any]]:
    """Find top-K closest CIELAB gamut indices per pixel using RTX 4060 OpenGL 4.3 Compute (chunked)
    or safe chunked CPU fallback when GPU compute is unavailable or over VRAM budget.
    """
    n_pts = int(len(target_lab_flat))
    m_gam = int(len(gamut_lab))
    k = max(1, min(16, int(top_k), m_gam))
    if n_pts == 0:
        return np.zeros((0, k), dtype=np.int64), "cpu_numpy", {"chunk_count": 0, "est_vram_mb": 0.0}

    if prefer_gpu and not _is_headless_offscreen():
        try:
            from PySide6.QtOpenGL import QOpenGLBuffer

            gm = read_gpu_memory_mb()
            free_vram = float(gm["free_mb"]) if gm["available"] else float(vram_budget_mb)
            effective_vram_mb = max(64.0, min(float(vram_budget_mb), free_vram * 0.70))
            bytes_per_px = 16 + 4 * k
            max_chunk_px = max(16384, min(131072, int((effective_vram_mb * 1024.0 * 1024.0 * 0.25) // bytes_per_px)))

            ctx, surf, gl, prog = _get_thread_compute_runner()
            if not ctx.makeCurrent(surf):
                raise RuntimeError("makeCurrent failed on compute context")
            try:
                gam4 = np.zeros((m_gam, 4), dtype=np.float32)
                gam4[:, :3] = np.asarray(gamut_lab, dtype=np.float32)
                b_gam = QOpenGLBuffer(QOpenGLBuffer.Type.VertexBuffer)
                b_gam.create()
                b_gam.bind()
                b_gam.allocate(gam4.tobytes(), gam4.nbytes)

                out_indices = np.empty((n_pts, k), dtype=np.int64)
                chunks = max(1, int(math.ceil(n_pts / max_chunk_px)))
                try:
                    for c_i in range(chunks):
                        s0 = c_i * max_chunk_px
                        s1 = min(n_pts, s0 + max_chunk_px)
                        cnt = s1 - s0

                        t4 = np.zeros((cnt, 4), dtype=np.float32)
                        t4[:, :3] = np.asarray(target_lab_flat[s0:s1], dtype=np.float32)
                        res_u32 = np.empty((cnt, k), dtype=np.uint32)

                        b_tgt = QOpenGLBuffer(QOpenGLBuffer.Type.VertexBuffer)
                        b_out = QOpenGLBuffer(QOpenGLBuffer.Type.VertexBuffer)
                        try:
                            b_tgt.create()
                            b_tgt.bind()
                            b_tgt.allocate(t4.tobytes(), t4.nbytes)

                            b_out.create()
                            b_out.bind()
                            b_out.allocate(res_u32.nbytes)

                            prog.bind()
                            gl.glUniform1i(prog.uniformLocation("u_count"), int(cnt))
                            gl.glUniform1i(prog.uniformLocation("u_gamut_len"), int(m_gam))
                            gl.glUniform1i(prog.uniformLocation("u_top_k"), int(k))

                            gl.glBindBufferBase(_GL_SHADER_STORAGE_BUFFER, 0, b_tgt.bufferId())
                            gl.glBindBufferBase(_GL_SHADER_STORAGE_BUFFER, 1, b_gam.bufferId())
                            gl.glBindBufferBase(_GL_SHADER_STORAGE_BUFFER, 2, b_out.bufferId())

                            groups = (cnt + 127) // 128
                            gl.glDispatchCompute(groups, 1, 1)
                            gl.glMemoryBarrier(_GL_SHADER_STORAGE_BARRIER_BIT)
                            gl.glFinish()

                            b_out.bind()
                            if not b_out.read(0, res_u32.data, res_u32.nbytes):
                                raise RuntimeError("SSBO readback failed")
                            out_indices[s0:s1] = res_u32.astype(np.int64)
                        finally:
                            b_tgt.destroy()
                            b_out.destroy()
                finally:
                    b_gam.destroy()

                est_vram_mb = round((m_gam * 16 + min(n_pts, max_chunk_px) * bytes_per_px) / (1024.0 * 1024.0), 2)
                return out_indices, "gpu_opengl_compute", {"chunk_count": chunks, "est_vram_mb": est_vram_mb}
            finally:
                ctx.doneCurrent()
        except Exception as exc:
            LOGGER.warning("GPU OpenGL 4.3 Compute fallback a CPU (%s): %s", type(exc).__name__, exc)

    # Chunked vectorized CPU fallback (low peak memory)
    chunk_px = 65536
    gam_f64 = np.asarray(gamut_lab, dtype=np.float64)
    out_cpu = np.empty((n_pts, k), dtype=np.int64)
    for s0 in range(0, n_pts, chunk_px):
        s1 = min(n_pts, s0 + chunk_px)
        t_chunk = np.asarray(target_lab_flat[s0:s1], dtype=np.float64)
        diff = t_chunk[:, None, :] - gam_f64[None, :, :]
        d2 = np.einsum("ijk,ijk->ij", diff, diff)
        if k >= m_gam:
            out_cpu[s0:s1] = np.argsort(d2, axis=1)[:, :k]
        else:
            part = np.argpartition(d2, kth=k - 1, axis=1)[:, :k]
            row_idx = np.arange(s1 - s0)[:, None]
            part_d2 = d2[row_idx, part]
            ord_k = np.argsort(part_d2, axis=1)
            out_cpu[s0:s1] = part[row_idx, ord_k]
    return out_cpu, "cpu_numpy", {"chunk_count": max(1, int(math.ceil(n_pts / chunk_px))), "est_vram_mb": 0.0}
