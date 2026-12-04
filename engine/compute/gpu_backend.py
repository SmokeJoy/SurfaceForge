"""GPU device capability discovery and OpenGL 4.3 Compute Shader acceleration with safe CPU fallback."""

from __future__ import annotations

import logging
import math
import os
import sys
import threading
from typing import Any

import numpy as np

from engine.compute.resource_monitor import read_gpu_memory_mb, read_system_memory_gb

LOGGER = logging.getLogger("surfaceforge.compute.gpu")

_GL_SHADER_STORAGE_BUFFER = 0x90D2
_GL_SHADER_STORAGE_BARRIER_BIT = 0x00002000

AUTO_GPU_OPTICS_CROSSOVER_OPS = 500_000  # calibrated on RTX 4060 vs NumPy CPU (7.1ms GPU vs 781ms CPU @ 65k px)
AUTO_GPU_MESH_CROSSOVER_FACES = 250_000  # 111ms GPU vs 205ms CPU @ 1.62M tris

_DEVICE_CAP_CACHE: dict[str, Any] | None = None
_THREAD_GL = threading.local()

_SRGB_TO_GAMUT_CIEDE2000_COMPUTE_SRC = """#version 430 core
layout(local_size_x = 128) in;

layout(std430, binding = 0) readonly buffer TargetRgbBuf { vec4 targets_rgb[]; };
layout(std430, binding = 1) readonly buffer GamutLabBuf { vec4 gamut[]; };
layout(std430, binding = 2) writeonly buffer OutBestBuf { uint out_best[]; };

uniform int u_count;
uniform int u_gamut_len;
uniform int u_top_k;

float srgb_ch_to_lin(float c) {
    float x = clamp(c, 0.0, 1.0);
    return (x <= 0.04045) ? (x / 12.92) : pow((x + 0.055) / 1.055, 2.4);
}

float lab_f(float t) {
    const float delta = 6.0 / 29.0;
    const float delta3 = delta * delta * delta;
    return (t > delta3) ? pow(max(t, 0.0), 1.0 / 3.0) : (t / (3.0 * delta * delta) + 4.0 / 29.0);
}

vec3 srgb_to_lab_d65(vec3 srgb) {
    float r = srgb_ch_to_lin(srgb.x);
    float g = srgb_ch_to_lin(srgb.y);
    float b = srgb_ch_to_lin(srgb.z);

    float X = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047;
    float Y = (0.2126729 * r + 0.7151522 * g + 0.0721750 * b) / 1.00000;
    float Z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883;

    float fx = lab_f(X);
    float fy = lab_f(Y);
    float fz = lab_f(Z);
    return vec3(116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz));
}

float ciede2000(vec3 lab1, vec3 lab2) {
    float l1 = lab1.x, a1 = lab1.y, b1 = lab1.z;
    float l2 = lab2.x, a2 = lab2.y, b2 = lab2.z;

    float c1 = length(vec2(a1, b1));
    float c2 = length(vec2(a2, b2));
    float c_bar = 0.5 * (c1 + c2);
    float cr = pow(c_bar / 25.0, 7.0);
    float g = 0.5 * (1.0 - sqrt(cr / (cr + 1.0)));

    float a1p = (1.0 + g) * a1;
    float a2p = (1.0 + g) * a2;
    float c1p = length(vec2(a1p, b1));
    float c2p = length(vec2(a2p, b2));

    float h1p = (c1p < 1e-7) ? 0.0 : mod(degrees(atan(b1, a1p)) + 360.0, 360.0);
    float h2p = (c2p < 1e-7) ? 0.0 : mod(degrees(atan(b2, a2p)) + 360.0, 360.0);

    float dl_p = l2 - l1;
    float dc_p = c2p - c1p;

    float c_prod = c1p * c2p;
    float dh_raw = h2p - h1p;
    float dh_p = 0.0;
    if (c_prod > 0.0) {
        if (abs(dh_raw) <= 180.0) {
            dh_p = dh_raw;
        } else if (dh_raw > 180.0) {
            dh_p = dh_raw - 360.0;
        } else {
            dh_p = dh_raw + 360.0;
        }
    }
    float dH_p = 2.0 * sqrt(max(c_prod, 0.0)) * sin(radians(0.5 * dh_p));

    float l_bar_p = 0.5 * (l1 + l2);
    float c_bar_p = 0.5 * (c1p + c2p);

    float h_sum = h1p + h2p;
    float h_bar_p = h_sum;
    if (c_prod > 0.0) {
        if (abs(h1p - h2p) <= 180.0) {
            h_bar_p = 0.5 * h_sum;
        } else if (h_sum < 360.0) {
            h_bar_p = 0.5 * (h_sum + 360.0);
        } else {
            h_bar_p = 0.5 * (h_sum - 360.0);
        }
    }

    float T = 1.0
        - 0.17 * cos(radians(h_bar_p - 30.0))
        + 0.24 * cos(radians(2.0 * h_bar_p))
        + 0.32 * cos(radians(3.0 * h_bar_p + 6.0))
        - 0.20 * cos(radians(4.0 * h_bar_p - 63.0));

    float d_theta_term = (h_bar_p - 275.0) / 25.0;
    float d_theta = 30.0 * exp(-(d_theta_term * d_theta_term));
    float cpr = pow(c_bar_p / 25.0, 7.0);
    float r_c = 2.0 * sqrt(cpr / (cpr + 1.0));

    float l_term = (l_bar_p - 50.0) * (l_bar_p - 50.0);
    float s_l = 1.0 + (0.015 * l_term) / sqrt(20.0 + l_term);
    float s_c = 1.0 + 0.045 * c_bar_p;
    float s_h = 1.0 + 0.015 * c_bar_p * T;
    float r_t = -sin(radians(2.0 * d_theta)) * r_c;

    float dl_s = dl_p / s_l;
    float dc_s = dc_p / s_c;
    float dh_s = dH_p / s_h;
    return sqrt(max(dl_s * dl_s + dc_s * dc_s + dh_s * dh_s + r_t * dc_s * dh_s, 0.0));
}

void main() {
    int gid = int(gl_GlobalInvocationID.x);
    if (gid >= u_count) {
        return;
    }
    vec3 t_lab = srgb_to_lab_d65(targets_rgb[gid].xyz);
    int k = min(u_top_k, min(16, u_gamut_len));

    float best_d[16];
    uint best_i[16];
    for (int s = 0; s < 16; ++s) {
        best_d[s] = 1e30;
        best_i[s] = 0u;
    }

    for (int m = 0; m < u_gamut_len; ++m) {
        vec3 d = t_lab - gamut[m].xyz;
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

    float best_de = 1e30;
    uint win_idx = best_i[0];
    for (int s = 0; s < k; ++s) {
        uint cid = best_i[s];
        float de = ciede2000(t_lab, gamut[cid].xyz);
        if (de < best_de) {
            best_de = de;
            win_idx = cid;
        }
    }
    out_best[gid] = win_idx;
}
"""

_MESH_FACE_METRICS_COMPUTE_SRC = """#version 430 core
layout(local_size_x = 256) in;

layout(std430, binding = 0) readonly buffer VertBuf { vec4 verts[]; };
layout(std430, binding = 1) readonly buffer FaceBuf { uvec4 faces[]; };
layout(std430, binding = 2) writeonly buffer OutMetricsBuf { vec4 out_metrics[]; };

uniform int u_face_count;

void main() {
    int gid = int(gl_GlobalInvocationID.x);
    if (gid >= u_face_count) {
        return;
    }
    uvec4 tri = faces[gid];
    vec3 v0 = verts[tri.x].xyz;
    vec3 v1 = verts[tri.y].xyz;
    vec3 v2 = verts[tri.z].xyz;
    vec3 cr = cross(v1 - v0, v2 - v0);
    float dbl = length(cr);
    vec3 n = (dbl > 1e-12) ? (cr / dbl) : vec3(0.0, 0.0, 1.0);
    out_metrics[gid] = vec4(n, 0.5 * dbl);
}
"""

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
    qpa = os.environ.get("QT_QPA_PLATFORM", "").strip().lower()
    if qpa in {"offscreen", "minimal"}:
        return True
    if sys.platform.startswith("linux") and not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
        return True
    return False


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


def resolve_compute_backend(
    requested: str = "gpu_auto",
    *,
    workload_ops: int | None = None,
    face_count: int | None = None,
) -> dict[str, Any]:
    """Choose active optical/geometry compute backend using measured crossover & explicit overrides."""
    req = str(requested or "gpu_auto").strip().lower()
    if req in {"cpu", "cpu_numpy", "cpu_only"}:
        return {
            "requested": req,
            "backend": "cpu_numpy",
            "actual_backend": "cpu_numpy",
            "fallback_triggered": False,
            "workload_ops": workload_ops,
            "crossover_ops": AUTO_GPU_OPTICS_CROSSOVER_OPS,
            "reason": "Selezionato manualmente CPU NumPy",
        }

    caps = detect_compute_devices()
    gpu_ready = bool(caps["gl43_compute_available"] and caps["gpu_detected"])

    if req in {"gpu_force", "gpu"}:
        if gpu_ready:
            return {
                "requested": req,
                "backend": "gpu_opengl_compute",
                "actual_backend": "gpu_opengl_compute",
                "fallback_triggered": False,
                "workload_ops": workload_ops,
                "crossover_ops": AUTO_GPU_OPTICS_CROSSOVER_OPS,
                "reason": f"GPU OpenGL 4.3 Compute forzata su {caps['gpu_name']}",
            }
        return {
            "requested": req,
            "backend": "cpu_numpy",
            "actual_backend": "cpu_numpy",
            "fallback_triggered": True,
            "workload_ops": workload_ops,
            "crossover_ops": AUTO_GPU_OPTICS_CROSSOVER_OPS,
            "reason": f"Fallback a CPU: {caps['fallback_reason'] or 'OpenGL 4.3 Compute non disponibile'}",
        }

    # gpu_auto: apply measured crossover unless caller explicitly asks GPU capability summary (workload_ops=None)
    if not gpu_ready:
        return {
            "requested": req,
            "backend": "cpu_numpy",
            "actual_backend": "cpu_numpy",
            "fallback_triggered": True,
            "workload_ops": workload_ops,
            "crossover_ops": AUTO_GPU_OPTICS_CROSSOVER_OPS,
            "reason": caps["fallback_reason"] or "OpenGL 4.3 Compute non disponibile (fallback CPU sicuro)",
        }

    if workload_ops is not None and int(workload_ops) < AUTO_GPU_OPTICS_CROSSOVER_OPS:
        return {
            "requested": req,
            "backend": "cpu_numpy",
            "actual_backend": "cpu_numpy",
            "fallback_triggered": False,
            "workload_ops": int(workload_ops),
            "crossover_ops": AUTO_GPU_OPTICS_CROSSOVER_OPS,
            "reason": (
                f"auto_crossover_cpu_faster_below_threshold ({int(workload_ops):,} ops < "
                f"{AUTO_GPU_OPTICS_CROSSOVER_OPS:,} ops)"
            ),
        }
    if face_count is not None and int(face_count) < AUTO_GPU_MESH_CROSSOVER_FACES:
        return {
            "requested": req,
            "backend": "cpu_numpy",
            "actual_backend": "cpu_numpy",
            "fallback_triggered": False,
            "workload_ops": int(face_count),
            "crossover_ops": AUTO_GPU_MESH_CROSSOVER_FACES,
            "reason": (
                f"auto_crossover_cpu_faster_below_threshold ({int(face_count):,} tris < "
                f"{AUTO_GPU_MESH_CROSSOVER_FACES:,} tris)"
            ),
        }

    return {
        "requested": req,
        "backend": "gpu_opengl_compute",
        "actual_backend": "gpu_opengl_compute",
        "fallback_triggered": False,
        "workload_ops": workload_ops if workload_ops is not None else face_count,
        "crossover_ops": AUTO_GPU_OPTICS_CROSSOVER_OPS,
        "reason": f"OpenGL 4.3 Compute attivo su {caps['gpu_name']}",
    }


def _get_thread_compute_runner(program_key: str = "topk"):
    """Return cached thread-local (ctx, surf, gl, prog) for OpenGL 4.3 Compute shader variants."""
    runners = getattr(_THREAD_GL, "runners", None)
    if runners is None:
        runners = {}
        _THREAD_GL.runners = runners
    if program_key in runners:
        return runners[program_key]

    from PySide6.QtGui import QOffscreenSurface, QOpenGLContext, QSurfaceFormat
    from PySide6.QtOpenGL import QOpenGLFunctions_4_3_Core, QOpenGLShader, QOpenGLShaderProgram
    from PySide6.QtWidgets import QApplication

    if _is_headless_offscreen():
        raise RuntimeError("Headless offscreen platform active")
    if QApplication.instance() is None:
        raise RuntimeError("QApplication not initialized")

    shared = getattr(_THREAD_GL, "shared_ctx_surf_gl", None)
    if shared is None:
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
        ctx.doneCurrent()
        shared = (ctx, surf, gl)
        _THREAD_GL.shared_ctx_surf_gl = shared

    ctx, surf, gl = shared
    src_map = {
        "topk": _LAB_TOPK_COMPUTE_SRC,
        "srgb_ciede2000": _SRGB_TO_GAMUT_CIEDE2000_COMPUTE_SRC,
        "mesh_metrics": _MESH_FACE_METRICS_COMPUTE_SRC,
    }
    src = src_map[program_key]
    if not ctx.makeCurrent(surf):
        raise RuntimeError("Failed makeCurrent for shader compilation")
    try:
        prog = QOpenGLShaderProgram()
        if not prog.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Compute, src) or not prog.link():
            raise RuntimeError(f"Compute shader ({program_key}) link error: {prog.log()}")
    finally:
        ctx.doneCurrent()

    runner = (ctx, surf, gl, prog)
    runners[program_key] = runner
    return runner


def cleanup_thread_gl_resources() -> None:
    """Explicitly release thread-local OpenGL compute buffers, shader programs, surface, and context."""
    cached = getattr(_THREAD_GL, "gamut_ssbo_cache", None)
    shared = getattr(_THREAD_GL, "shared_ctx_surf_gl", None)
    runners = getattr(_THREAD_GL, "runners", None)
    ctx = shared[0] if (shared is not None and len(shared) >= 2) else None
    surf = shared[1] if (shared is not None and len(shared) >= 2) else None

    if ctx is not None and surf is not None:
        try:
            if ctx.makeCurrent(surf):
                if cached is not None:
                    try:
                        cached[1].destroy()
                    except Exception:
                        pass
                if isinstance(runners, dict):
                    for r in runners.values():
                        try:
                            if len(r) >= 4 and r[3] is not None:
                                r[3].release()
                        except Exception:
                            pass
                try:
                    ctx.doneCurrent()
                except Exception:
                    pass
        except Exception:
            pass

    if surf is not None:
        try:
            surf.destroy()
        except Exception:
            pass

    for attr in ("gamut_ssbo_cache", "runners", "shared_ctx_surf_gl"):
        if hasattr(_THREAD_GL, attr):
            try:
                delattr(_THREAD_GL, attr)
            except Exception:
                setattr(_THREAD_GL, attr, None)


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


def _get_cached_gamut_ssbo(gamut_lab: np.ndarray):
    """Cache gamut_lab SSBO in GPU VRAM per thread to eliminate redundant PCIe uploads."""
    from PySide6.QtOpenGL import QOpenGLBuffer

    gam4 = np.zeros((len(gamut_lab), 4), dtype=np.float32)
    gam4[:, :3] = np.asarray(gamut_lab, dtype=np.float32)
    key = (len(gamut_lab), hash(gam4[: min(64, len(gam4))].tobytes()), hash(gam4[-min(16, len(gam4)) :].tobytes()))
    cached = getattr(_THREAD_GL, "gamut_ssbo_cache", None)
    if cached is not None and cached[0] == key:
        return cached[1], False
    if cached is not None:
        try:
            cached[1].destroy()
        except Exception:
            pass
    b_gam = QOpenGLBuffer(QOpenGLBuffer.Type.VertexBuffer)
    b_gam.create()
    b_gam.bind()
    b_gam.allocate(gam4.tobytes(), gam4.nbytes)
    _THREAD_GL.gamut_ssbo_cache = (key, b_gam)
    return b_gam, True


def gpu_match_srgb_to_gamut_ciede2000(
    target_srgb_flat: np.ndarray,
    gamut_lab: np.ndarray,
    *,
    top_k: int = 8,
    requested_backend: str = "gpu_auto",
    vram_budget_mb: float = 4096.0,
) -> tuple[np.ndarray, str, dict[str, Any]]:
    """Compute exact sRGB->CIELAB + Top-K + full CIEDE2000 best gamut index per pixel on GPU
    (OpenGL 4.3 Compute) or CPU NumPy according to measured crossover and explicit override.
    """
    n_px = int(len(target_srgb_flat))
    m_gam = int(len(gamut_lab))
    k = max(1, min(16, int(top_k), m_gam))
    workload_ops = n_px * m_gam
    decision = resolve_compute_backend(requested_backend, workload_ops=workload_ops)
    if n_px == 0:
        return np.zeros(0, dtype=np.int64), "cpu_numpy", {**decision, "chunk_count": 0, "est_vram_mb": 0.0}

    if decision["backend"] == "gpu_opengl_compute":
        try:
            from PySide6.QtOpenGL import QOpenGLBuffer

            gm = read_gpu_memory_mb()
            free_vram = float(gm["free_mb"]) if gm["available"] else float(vram_budget_mb)
            effective_vram_mb = max(64.0, min(float(vram_budget_mb), free_vram * 0.70))
            bytes_per_px = 16 + 4  # vec4 input + uint output
            max_chunk_px = max(32768, min(524288, int((effective_vram_mb * 1024.0 * 1024.0 * 0.25) // bytes_per_px)))

            ctx, surf, gl, prog = _get_thread_compute_runner("srgb_ciede2000")
            if not ctx.makeCurrent(surf):
                raise RuntimeError("makeCurrent failed on compute context")
            try:
                b_gam, _uploaded = _get_cached_gamut_ssbo(gamut_lab)
                out_best = np.empty(n_px, dtype=np.int64)
                chunks = max(1, int(math.ceil(n_px / max_chunk_px)))
                for c_i in range(chunks):
                    s0 = c_i * max_chunk_px
                    s1 = min(n_px, s0 + max_chunk_px)
                    cnt = s1 - s0

                    t4 = np.zeros((cnt, 4), dtype=np.float32)
                    t4[:, :3] = np.asarray(target_srgb_flat[s0:s1], dtype=np.float32)
                    res_u32 = np.empty(cnt, dtype=np.uint32)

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
                        out_best[s0:s1] = res_u32.astype(np.int64)
                    finally:
                        b_tgt.destroy()
                        b_out.destroy()

                est_vram_mb = round((m_gam * 16 + min(n_px, max_chunk_px) * bytes_per_px) / (1024.0 * 1024.0), 2)
                return out_best, "gpu_opengl_compute", {
                    **decision,
                    "actual_backend": "gpu_opengl_compute",
                    "chunk_count": chunks,
                    "est_vram_mb": est_vram_mb,
                }
            finally:
                ctx.doneCurrent()
        except Exception as exc:
            LOGGER.warning("GPU CIEDE2000 Compute fallback a CPU (%s): %s", type(exc).__name__, exc)
            decision = {
                **decision,
                "actual_backend": "cpu_numpy",
                "fallback_triggered": True,
                "reason": f"GPU runtime fallback: {exc}",
            }

    # Chunked vectorized CPU path (used either when cpu_numpy chosen below crossover or on fallback)
    from engine.optics.beer_lambert import linear_rgb_to_lab, srgb_to_linear
    from engine.optics.metrics import delta_e_2000

    chunk_px = 65536
    gam_f64 = np.asarray(gamut_lab, dtype=np.float64)
    out_cpu = np.empty(n_px, dtype=np.int64)
    for s0 in range(0, n_px, chunk_px):
        s1 = min(n_px, s0 + chunk_px)
        t_lab = linear_rgb_to_lab(srgb_to_linear(np.clip(target_srgb_flat[s0:s1], 0.0, 1.0)))
        diff = t_lab[:, None, :] - gam_f64[None, :, :]
        d2 = np.einsum("ijk,ijk->ij", diff, diff)
        if k >= m_gam:
            cand = np.argsort(d2, axis=1)[:, :k]
        else:
            cand = np.argpartition(d2, kth=k - 1, axis=1)[:, :k]
        de00 = delta_e_2000(t_lab[:, None, :], gam_f64[cand])
        out_cpu[s0:s1] = cand[np.arange(s1 - s0), np.argmin(de00, axis=1)]

    return out_cpu, "cpu_numpy", {
        **decision,
        "actual_backend": "cpu_numpy",
        "chunk_count": max(1, int(math.ceil(n_px / chunk_px))),
        "est_vram_mb": 0.0,
    }


def gpu_compute_face_normals_and_areas(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    axis_dir: np.ndarray | list[float] | tuple[float, float, float] | None = None,
    requested_backend: str = "gpu_auto",
    vram_budget_mb: float = 4096.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, str, dict[str, Any]]:
    """Compute per-triangle unit normals, areas & optional axis cosines via RTX OpenGL 4.3 Compute or CPU."""
    v = np.asarray(vertices, dtype=np.float32)
    f = np.asarray(faces, dtype=np.uint32)
    n_faces = int(len(f))
    n_verts = int(len(v))
    decision = resolve_compute_backend(requested_backend, face_count=n_faces)
    if n_faces == 0 or n_verts == 0:
        empty_n = np.zeros((0, 3), dtype=np.float32)
        empty_a = np.zeros(0, dtype=np.float32)
        empty_c = np.zeros(0, dtype=np.float32) if axis_dir is not None else None
        return empty_n, empty_a, empty_c, "cpu_numpy", {**decision, "chunk_count": 0, "est_vram_mb": 0.0}

    used_backend = "cpu_numpy"
    normals: np.ndarray | None = None
    areas: np.ndarray | None = None
    est_vram_mb = 0.0
    chunks = 1

    # Full vertices fit comfortably in <100 MB VRAM even at 5M verts (4 floats * 4B = 16B/vert)
    verts_mb = (n_verts * 16.0) / (1024.0 * 1024.0)
    if decision["backend"] == "gpu_opengl_compute" and verts_mb <= min(float(vram_budget_mb) * 0.45, 1024.0):
        try:
            from PySide6.QtOpenGL import QOpenGLBuffer

            ctx, surf, gl, prog = _get_thread_compute_runner("mesh_metrics")
            if not ctx.makeCurrent(surf):
                raise RuntimeError("makeCurrent failed on mesh metrics compute context")
            try:
                v4 = np.zeros((n_verts, 4), dtype=np.float32)
                v4[:, :3] = v
                b_v = QOpenGLBuffer(QOpenGLBuffer.Type.VertexBuffer)
                b_v.create()
                b_v.bind()
                b_v.allocate(v4.tobytes(), v4.nbytes)

                max_chunk_f = 524_288
                chunks = max(1, int(math.ceil(n_faces / max_chunk_f)))
                normals = np.empty((n_faces, 3), dtype=np.float32)
                areas = np.empty(n_faces, dtype=np.float32)
                try:
                    for c_i in range(chunks):
                        s0 = c_i * max_chunk_f
                        s1 = min(n_faces, s0 + max_chunk_f)
                        cnt = s1 - s0

                        f4 = np.zeros((cnt, 4), dtype=np.uint32)
                        f4[:, :3] = f[s0:s1]
                        out4 = np.empty((cnt, 4), dtype=np.float32)

                        b_f = QOpenGLBuffer(QOpenGLBuffer.Type.VertexBuffer)
                        b_out = QOpenGLBuffer(QOpenGLBuffer.Type.VertexBuffer)
                        try:
                            b_f.create()
                            b_f.bind()
                            b_f.allocate(f4.tobytes(), f4.nbytes)

                            b_out.create()
                            b_out.bind()
                            b_out.allocate(out4.nbytes)

                            prog.bind()
                            gl.glUniform1i(prog.uniformLocation("u_face_count"), int(cnt))
                            gl.glBindBufferBase(_GL_SHADER_STORAGE_BUFFER, 0, b_v.bufferId())
                            gl.glBindBufferBase(_GL_SHADER_STORAGE_BUFFER, 1, b_f.bufferId())
                            gl.glBindBufferBase(_GL_SHADER_STORAGE_BUFFER, 2, b_out.bufferId())

                            groups = (cnt + 255) // 256
                            gl.glDispatchCompute(groups, 1, 1)
                            gl.glMemoryBarrier(_GL_SHADER_STORAGE_BARRIER_BIT)
                            gl.glFinish()

                            b_out.bind()
                            if not b_out.read(0, out4.data, out4.nbytes):
                                raise RuntimeError("Mesh metrics SSBO readback failed")
                            normals[s0:s1] = out4[:, :3]
                            areas[s0:s1] = out4[:, 3]
                        finally:
                            b_f.destroy()
                            b_out.destroy()
                finally:
                    b_v.destroy()

                used_backend = "gpu_opengl_compute"
                est_vram_mb = round(verts_mb + (min(n_faces, max_chunk_f) * 32.0) / (1024.0 * 1024.0), 2)
            finally:
                ctx.doneCurrent()
        except Exception as exc:
            LOGGER.warning("GPU mesh metrics fallback a CPU (%s): %s", type(exc).__name__, exc)
            normals = None
            areas = None
            decision = {**decision, "fallback_triggered": True, "reason": f"GPU runtime fallback: {exc}"}

    if normals is None or areas is None:
        chunk_f = 262_144
        chunks = max(1, int(math.ceil(n_faces / chunk_f)))
        normals = np.empty((n_faces, 3), dtype=np.float32)
        areas = np.empty(n_faces, dtype=np.float32)
        for s0 in range(0, n_faces, chunk_f):
            s1 = min(n_faces, s0 + chunk_f)
            tris = v[f[s0:s1]]
            cr = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
            dbl = np.linalg.norm(cr, axis=1)
            areas[s0:s1] = 0.5 * dbl
            safe = np.where(dbl > 1e-12, dbl, 1.0)[:, None]
            n_c = cr / safe
            n_c[dbl <= 1e-12] = np.array([0.0, 0.0, 1.0], dtype=np.float32)
            normals[s0:s1] = n_c
        used_backend = "cpu_numpy"

    cos_axis: np.ndarray | None = None
    if axis_dir is not None:
        ax = np.asarray(axis_dir, dtype=np.float32).reshape(3)
        ax_n = float(np.linalg.norm(ax))
        if ax_n > 1e-12:
            ax = ax / ax_n
        cos_axis = normals @ ax

    return normals, areas, cos_axis, used_backend, {
        **decision,
        "actual_backend": used_backend,
        "chunk_count": chunks,
        "est_vram_mb": est_vram_mb,
    }
