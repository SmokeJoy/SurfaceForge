"""GPU OpenGL 3.3 Core viewport canvas and gl_PrimitiveID face picker."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Iterable, Sequence

import numpy as np
from PySide6 import QtCore, QtGui, QtOpenGL, QtOpenGLWidgets
import shiboken6

_GL_TRIANGLES = 0x0004
_GL_FLOAT = 0x1406
_GL_UNSIGNED_INT = 0x1405
_GL_COLOR_BUFFER_BIT = 0x4000
_GL_DEPTH_BUFFER_BIT = 0x0100
_GL_DEPTH_TEST = 0x0B71
_GL_POLYGON_OFFSET_FILL = 0x8037
_GL_FRONT_AND_BACK = 0x0408
_GL_LINE = 0x1B01
_GL_FILL = 0x1B02
_GL_BLEND = 0x0BE2
_GL_SRC_ALPHA = 0x0302
_GL_ONE_MINUS_SRC_ALPHA = 0x0303
_GL_TEXTURE0 = 0x84C0
_GL_VENDOR = 0x1F00
_GL_RENDERER = 0x1F01
_GL_VERSION = 0x1F02
_GL_NVX_GPU_MEM_TOTAL_KB = 0x9048
_GL_NVX_GPU_MEM_AVAIL_KB = 0x9049


VIEW_MODES: tuple[str, ...] = (
    "original_solid",
    "live_artwork",
    "optical_sim",
    "final_materials",
)


_MESH_VERT_SRC = """
#version 330 core
layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec3 a_nrm;
layout(location = 2) in vec3 a_col;

uniform mat4 u_mvp;
uniform mat4 u_model_view;

out vec3 v_pos;
out vec3 v_nrm_view;
out vec3 v_col;

void main() {
    v_pos = a_pos;
    v_nrm_view = mat3(u_model_view) * a_nrm;
    v_col = a_col;
    gl_Position = u_mvp * vec4(a_pos, 1.0);
}
"""

_MESH_FRAG_SRC = """
#version 330 core
in vec3 v_pos;
in vec3 v_nrm_view;
in vec3 v_col;

uniform float u_z_clip_max;
uniform int u_use_clip;
uniform int u_unlit;
uniform float u_alpha;
uniform vec3 u_override_color;
uniform int u_use_override_color;

out vec4 frag_color;

void main() {
    if (u_use_clip != 0 && v_pos.z > u_z_clip_max) {
        discard;
    }
    vec3 base = (u_use_override_color != 0) ? u_override_color : v_col;
    if (u_unlit != 0) {
        frag_color = vec4(base, u_alpha);
        return;
    }
    vec3 n = normalize(v_nrm_view);
    float ndotl = abs(dot(n, normalize(vec3(0.32, 0.55, 0.77))));
    float rim = abs(dot(n, normalize(vec3(-0.45, -0.35, 0.55))));
    float shade = 0.28 + 0.60 * ndotl + 0.14 * rim;
    frag_color = vec4(clamp(base * shade, 0.0, 1.0), u_alpha);
}
"""

_OVERLAY_VERT_SRC = """
#version 330 core
layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec3 a_nrm;
layout(location = 2) in vec2 a_uv;

uniform mat4 u_mvp;
uniform mat4 u_model_view;

out vec3 v_pos;
out vec3 v_nrm_view;
out vec2 v_uv;

void main() {
    v_pos = a_pos;
    v_nrm_view = mat3(u_model_view) * a_nrm;
    v_uv = a_uv;
    gl_Position = u_mvp * vec4(a_pos, 1.0);
}
"""

_OVERLAY_FRAG_SRC = """
#version 330 core
in vec3 v_pos;
in vec3 v_nrm_view;
in vec2 v_uv;

uniform sampler2D u_tex;
uniform float u_z_clip_max;
uniform int u_use_clip;
uniform float u_alpha;

out vec4 frag_color;

void main() {
    if (u_use_clip != 0 && v_pos.z > u_z_clip_max) {
        discard;
    }
    if (v_uv.x < 0.0 || v_uv.x > 1.0 || v_uv.y < 0.0 || v_uv.y > 1.0) {
        discard;
    }
    vec4 tex = texture(u_tex, vec2(v_uv.x, v_uv.y));
    if (tex.a < 0.02) {
        discard;
    }
    vec3 n = normalize(v_nrm_view);
    float ndotl = abs(dot(n, normalize(vec3(0.32, 0.55, 0.77))));
    float shade = 0.38 + 0.62 * ndotl;
    frag_color = vec4(clamp(tex.rgb * shade, 0.0, 1.0), clamp(tex.a * u_alpha, 0.0, 1.0));
}
"""

_PICK_VERT_SRC = """
#version 330 core
layout(location = 0) in vec3 a_pos;
uniform mat4 u_mvp;
out vec3 v_pos;
void main() {
    v_pos = a_pos;
    gl_Position = u_mvp * vec4(a_pos, 1.0);
}
"""

_PICK_FRAG_SRC = """
#version 330 core
in vec3 v_pos;
uniform float u_z_clip_max;
uniform int u_use_clip;
out vec4 frag_color;

void main() {
    if (u_use_clip != 0 && v_pos.z > u_z_clip_max) {
        discard;
    }
    uint pid = uint(gl_PrimitiveID) + 1u;
    float r = float(pid & 0xFFu) / 255.0;
    float g = float((pid >> 8u) & 0xFFu) / 255.0;
    float b = float((pid >> 16u) & 0xFFu) / 255.0;
    frag_color = vec4(r, g, b, 1.0);
}
"""


@dataclass
class _MeshGpuBuffers:
    vao: QtOpenGL.QOpenGLVertexArrayObject
    vbo: QtOpenGL.QOpenGLBuffer
    ebo: QtOpenGL.QOpenGLBuffer | None
    index_count: int
    vertex_count: int
    vram_bytes: int


@dataclass
class _OverlayGpuItem:
    vao: QtOpenGL.QOpenGLVertexArrayObject
    vbo: QtOpenGL.QOpenGLBuffer
    texture: QtOpenGL.QOpenGLTexture
    vertex_count: int
    alpha: float
    vram_bytes: int


@dataclass
class _MaterialPartGpuItem:
    name: str
    buffers: _MeshGpuBuffers
    rgb01: tuple[float, float, float]


def _matrix4x4_from_numpy(mat: np.ndarray) -> QtGui.QMatrix4x4:
    arr = np.asarray(mat, dtype=np.float32).reshape(4, 4)
    return QtGui.QMatrix4x4(
        float(arr[0, 0]), float(arr[0, 1]), float(arr[0, 2]), float(arr[0, 3]),
        float(arr[1, 0]), float(arr[1, 1]), float(arr[1, 2]), float(arr[1, 3]),
        float(arr[2, 0]), float(arr[2, 1]), float(arr[2, 2]), float(arr[2, 3]),
        float(arr[3, 0]), float(arr[3, 1]), float(arr[3, 2]), float(arr[3, 3]),
    )


def _compute_vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    v = np.asarray(vertices, dtype=np.float32)
    f = np.asarray(faces, dtype=np.int64)
    nrm = np.zeros_like(v, dtype=np.float32)
    if len(f) == 0 or len(v) == 0:
        return nrm
    v0 = v[f[:, 0]]
    v1 = v[f[:, 1]]
    v2 = v[f[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    np.add.at(nrm, f[:, 0], fn)
    np.add.at(nrm, f[:, 1], fn)
    np.add.at(nrm, f[:, 2], fn)
    lens = np.linalg.norm(nrm, axis=1, keepdims=True)
    lens[lens < 1e-8] = 1.0
    nrm /= lens
    return nrm


class GLMeshCanvas(QtOpenGLWidgets.QOpenGLWidget):
    """Hardware-accelerated OpenGL 3.3 Core canvas for dense 3D CAD meshes."""

    gl_ready = QtCore.Signal(str)
    gl_failed = QtCore.Signal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        fmt = QtGui.QSurfaceFormat()
        fmt.setRenderableType(QtGui.QSurfaceFormat.RenderableType.OpenGL)
        fmt.setProfile(QtGui.QSurfaceFormat.OpenGLContextProfile.CoreProfile)
        fmt.setVersion(3, 3)
        fmt.setDepthBufferSize(24)
        fmt.setSamples(4)
        self.setFormat(fmt)
        self.setMouseTracking(True)
        self.setFocusPolicy(QtCore.Qt.FocusPolicy.ClickFocus)

        self._gl: QtOpenGL.QOpenGLFunctions_3_3_Core | None = None
        self._gl_initialized = False
        self._gl_error_reason = ""
        self._gl_vendor = ""
        self._gl_renderer = ""
        self._gl_version = ""

        self._prog_mesh: QtOpenGL.QOpenGLShaderProgram | None = None
        self._prog_overlay: QtOpenGL.QOpenGLShaderProgram | None = None
        self._prog_pick: QtOpenGL.QOpenGLShaderProgram | None = None
        self._pick_fbo: QtOpenGL.QOpenGLFramebufferObject | None = None
        self._pick_fbo_size: tuple[int, int] = (0, 0)
        self._pick_cache_valid = False
        self._pick_image_cache: QtGui.QImage | None = None

        # Pending CPU staging data before GL upload or on resize/rebuild
        self._base_vertices: np.ndarray | None = None
        self._base_normals: np.ndarray | None = None
        self._base_colors: np.ndarray | None = None
        self._base_faces: np.ndarray | None = None
        self._base_dirty = False
        self._base_gpu: _MeshGpuBuffers | None = None

        self._highlight_faces: np.ndarray = np.empty((0,), dtype=np.int32)
        self._hover_faces: np.ndarray = np.empty((0,), dtype=np.int32)
        self._highlight_dirty = False
        self._hover_dirty = False
        self._highlight_gpu: _MeshGpuBuffers | None = None
        self._hover_gpu: _MeshGpuBuffers | None = None

        self._pending_overlays: list[dict] = []
        self._overlays_dirty = False
        self._overlays_gpu: list[_OverlayGpuItem] = []

        self._pending_material_parts: list[dict] = []
        self._material_parts_dirty = False
        self._material_parts_gpu: list[_MaterialPartGpuItem] = []

        self._pending_problem_markers: tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None] = (None, None, None)
        self._problem_markers_dirty = False
        self._problem_markers_gpu: _MeshGpuBuffers | None = None
        self._show_problem_cells = True

        # View and state controls
        self._view_mode = "original_solid"
        self._wireframe = False
        self._z_clip_fraction = 1.0
        self._z_min = -1.0
        self._z_max = 1.0
        self._center = np.zeros(3, dtype=np.float32)
        self._radius = 50.0
        self._yaw_deg = 32.0
        self._pitch_deg = 22.0
        self._zoom = 1.0
        self._pan_x = 0.0
        self._pan_y = 0.0
        self._single_layer_filter: str | None = None
        self._distortion_overlay_enabled = False
        self._show_base_during_final = True

        # Optional mouse event interceptor installed by Viewport3DWidget
        self.event_delegate = None

    # ------------------------------------------------------------------
    # Public queries & camera state
    # ------------------------------------------------------------------
    def is_gl_ready(self) -> bool:
        return bool(self._gl_initialized and not self._gl_error_reason)

    @property
    def gl_renderer_name(self) -> str:
        return self._gl_renderer

    @property
    def gl_vendor_name(self) -> str:
        return self._gl_vendor

    @property
    def gl_error_reason(self) -> str:
        return self._gl_error_reason

    def vram_used_mb(self) -> float:
        total = 0
        if self._base_gpu is not None:
            total += self._base_gpu.vram_bytes
        if self._highlight_gpu is not None:
            total += self._highlight_gpu.vram_bytes
        if self._hover_gpu is not None:
            total += self._hover_gpu.vram_bytes
        for item in self._overlays_gpu:
            total += item.vram_bytes
        for part in self._material_parts_gpu:
            total += part.buffers.vram_bytes
        if self._problem_markers_gpu is not None:
            total += self._problem_markers_gpu.vram_bytes
        return float(total) / (1024.0 * 1024.0)

    def set_camera(
        self,
        *,
        center: Sequence[float] | np.ndarray,
        radius: float,
        yaw_deg: float,
        pitch_deg: float,
        zoom: float,
        pan_x: float = 0.0,
        pan_y: float = 0.0,
    ) -> None:
        self._center = np.asarray(center, dtype=np.float32).reshape(3)
        self._radius = max(1e-3, float(radius))
        self._yaw_deg = float(yaw_deg)
        self._pitch_deg = float(pitch_deg)
        self._zoom = max(0.08, float(zoom))
        self._pan_x = float(pan_x)
        self._pan_y = float(pan_y)
        self._pick_cache_valid = False
        self.update()

    def set_view_mode(self, mode: str) -> None:
        normalized = str(mode).strip().lower()
        if normalized not in VIEW_MODES:
            raise ValueError(f"Unknown view mode {mode!r}; expected one of {VIEW_MODES}")
        if self._view_mode != normalized:
            self._view_mode = normalized
            self.update()

    def view_mode(self) -> str:
        return self._view_mode

    def set_wireframe(self, enabled: bool) -> None:
        if self._wireframe != bool(enabled):
            self._wireframe = bool(enabled)
            self.update()

    def set_z_clip_fraction(self, frac: float, *, z_min: float | None = None, z_max: float | None = None) -> None:
        self._z_clip_fraction = float(np.clip(frac, 0.02, 1.0))
        if z_min is not None:
            self._z_min = float(z_min)
        if z_max is not None:
            self._z_max = float(z_max)
        self._pick_cache_valid = False
        self.update()

    def set_single_layer_filter(self, name: str | None) -> None:
        self._single_layer_filter = name if (name and name != "Tutti") else None
        self.update()

    # ------------------------------------------------------------------
    # Data upload API
    # ------------------------------------------------------------------
    def set_base_mesh(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        *,
        normals: np.ndarray | None = None,
        colors_rgb01: np.ndarray | None = None,
        default_rgb01: tuple[float, float, float] = (0.76, 0.78, 0.82),
    ) -> None:
        v = np.ascontiguousarray(vertices, dtype=np.float32)
        f = np.ascontiguousarray(faces, dtype=np.uint32)
        if normals is not None and len(normals) == len(v):
            nrm = np.ascontiguousarray(normals, dtype=np.float32)
        else:
            nrm = _compute_vertex_normals(v, f)
        if colors_rgb01 is not None and len(colors_rgb01) == len(v):
            col = np.ascontiguousarray(colors_rgb01, dtype=np.float32)
        else:
            col = np.empty((len(v), 3), dtype=np.float32)
            col[:, 0] = float(default_rgb01[0])
            col[:, 1] = float(default_rgb01[1])
            col[:, 2] = float(default_rgb01[2])

        self._base_vertices = v
        self._base_normals = nrm
        self._base_colors = col
        self._base_faces = f
        if len(v) > 0:
            self._z_min = float(np.min(v[:, 2]))
            self._z_max = float(np.max(v[:, 2]))
        else:
            self._z_min = -1.0
            self._z_max = 1.0
        self._base_dirty = True
        self._highlight_dirty = True
        self._hover_dirty = True
        self._pick_cache_valid = False
        self.update()

    def set_highlight_faces(
        self,
        selected_face_ids: Sequence[int] | np.ndarray,
        *,
        hover_face_ids: Sequence[int] | np.ndarray | None = None,
    ) -> None:
        self._highlight_faces = np.ascontiguousarray(selected_face_ids, dtype=np.int32).reshape(-1)
        self._highlight_dirty = True
        if hover_face_ids is not None:
            self._hover_faces = np.ascontiguousarray(hover_face_ids, dtype=np.int32).reshape(-1)
            self._hover_dirty = True
        self.update()

    def set_hover_faces(self, hover_face_ids: Sequence[int] | np.ndarray) -> None:
        self._hover_faces = np.ascontiguousarray(hover_face_ids, dtype=np.int32).reshape(-1)
        self._hover_dirty = True
        self.update()

    def set_live_overlays(self, overlays: list[dict] | None) -> None:
        self._pending_overlays = list(overlays or [])
        self._overlays_dirty = True
        self.update()

    def set_final_solid_meshes(
        self,
        parts: list[dict],
        *,
        show_base_underlay: bool = False,
    ) -> None:
        """Upload final colored solid material submeshes for real 3D rendering.

        Each item in ``parts`` must contain:
        ``{"name": str, "vertices": (V,3), "faces": (F,3), "rgb01": (r,g,b), "normals": optional}``.
        """
        self._pending_material_parts = list(parts or [])
        self._show_base_during_final = bool(show_base_underlay)
        self._material_parts_dirty = True
        self._pick_cache_valid = False
        self.update()

    def clear_final_solid_meshes(self) -> None:
        self._pending_material_parts = []
        self._material_parts_dirty = True
        self.update()

    def release_cpu_staging_buffers(self) -> None:
        """Drop CPU staging arrays after GPU VBO/texture uploads while preserving GPU visuals."""
        self._pending_overlays = []
        self._pending_material_parts = []
        if self._base_gpu is not None:
            self._base_normals = None
            self._base_colors = None

    def set_problem_markers(
        self,
        reduced_xyz: np.ndarray | list[list[float]] | None = None,
        excluded_xyz: np.ndarray | list[list[float]] | None = None,
        failed_xyz: np.ndarray | list[list[float]] | None = None,
    ) -> None:
        """Upload 3D octahedron markers highlighting depth-reduced (amber) and excluded/failed (red) cells."""
        def _norm(arr) -> np.ndarray | None:
            if arr is None or len(arr) == 0:
                return None
            out = np.asarray(arr, dtype=np.float32).reshape(-1, 3)
            return out[:1500] if len(out) > 1500 else out

        self._pending_problem_markers = (_norm(reduced_xyz), _norm(excluded_xyz), _norm(failed_xyz))
        self._problem_markers_dirty = True
        self.update()

    def set_show_problem_cells(self, show: bool) -> None:
        self._show_problem_cells = bool(show)
        self.update()

    # ------------------------------------------------------------------
    # Camera matrices (matches Viewport3DWidget orthographic projection)
    # ------------------------------------------------------------------
    def _compute_mvp_matrices(self, width_px: int, height_px: int) -> tuple[QtGui.QMatrix4x4, QtGui.QMatrix4x4]:
        w = max(1, int(width_px))
        h = max(1, int(height_px))
        max_r = max(float(self._radius), 1.0)
        cam_d = max_r * 3.2
        scale = min(w, h) * 0.75 * cam_d / max_r * self._zoom * 0.52

        ry = math.radians(self._yaw_deg)
        rp = math.radians(self._pitch_deg)
        rot_y = np.array(
            [[math.cos(ry), 0.0, math.sin(ry)], [0.0, 1.0, 0.0], [-math.sin(ry), 0.0, math.cos(ry)]],
            dtype=np.float64,
        )
        rot_p = np.array(
            [[1.0, 0.0, 0.0], [0.0, math.cos(rp), -math.sin(rp)], [0.0, math.sin(rp), math.cos(rp)]],
            dtype=np.float64,
        )
        R = rot_p @ rot_y

        mv = np.eye(4, dtype=np.float64)
        mv[:3, :3] = R
        c = self._center.astype(np.float64)
        mv[:3, 3] = -(R @ c)

        z_near = max(0.05, 0.05 * max_r)
        z_far = max(z_near + 10.0, 12.0 * max_r)
        a = (z_far + z_near) / (z_far - z_near)
        b = -(2.0 * z_far * z_near) / (z_far - z_near)

        sx = (2.0 * scale) / float(w)
        sy_ndc = (2.0 * scale) / float(h)
        px_ndc = (2.0 * self._pan_x) / float(w)
        py_ndc = (2.0 * self._pan_y) / float(h)

        proj = np.array(
            [
                [sx, 0.0, -px_ndc, px_ndc * cam_d],
                [0.0, sy_ndc, py_ndc, -py_ndc * cam_d],
                [0.0, 0.0, -a, a * cam_d + b],
                [0.0, 0.0, -1.0, cam_d],
            ],
            dtype=np.float64,
        )
        mvp = (proj @ mv).astype(np.float32)
        return _matrix4x4_from_numpy(mvp), _matrix4x4_from_numpy(mv.astype(np.float32))

    # ------------------------------------------------------------------
    # GPU resource management & OpenGL lifecycle
    # ------------------------------------------------------------------
    def _compile_program(self, vert_src: str, frag_src: str) -> QtOpenGL.QOpenGLShaderProgram:
        prog = QtOpenGL.QOpenGLShaderProgram(self)
        if not prog.addShaderFromSourceCode(QtOpenGL.QOpenGLShader.ShaderTypeBit.Vertex, vert_src):
            raise RuntimeError(f"Vertex shader compile failed: {prog.log()}")
        if not prog.addShaderFromSourceCode(QtOpenGL.QOpenGLShader.ShaderTypeBit.Fragment, frag_src):
            raise RuntimeError(f"Fragment shader compile failed: {prog.log()}")
        if not prog.link():
            raise RuntimeError(f"Shader program link failed: {prog.log()}")
        return prog

    def initializeGL(self) -> None:
        try:
            ctx = self.context()
            if ctx is None or not ctx.isValid():
                raise RuntimeError("Invalid OpenGL context")
            gl = QtOpenGL.QOpenGLVersionFunctionsFactory.get(
                self._gl_profile(),
                ctx,
            )
            if gl is None or not gl.initializeOpenGLFunctions():
                raise RuntimeError("OpenGL 3.3 Core functions unavailable")
            self._gl = gl
            self._gl_vendor = self._read_gl_string(_GL_VENDOR)
            self._gl_renderer = self._read_gl_string(_GL_RENDERER)
            self._gl_version = self._read_gl_string(_GL_VERSION)

            self._prog_mesh = self._compile_program(_MESH_VERT_SRC, _MESH_FRAG_SRC)
            self._prog_overlay = self._compile_program(_OVERLAY_VERT_SRC, _OVERLAY_FRAG_SRC)
            self._prog_pick = self._compile_program(_PICK_VERT_SRC, _PICK_FRAG_SRC)

            ctx.aboutToBeDestroyed.connect(self.release_gpu_resources)
            self._gl_initialized = True
            self._gl_error_reason = ""
            self.gl_ready.emit(self._gl_renderer or "OpenGL 3.3 Core")
        except Exception as exc:
            self._gl_initialized = False
            self._gl_error_reason = str(exc)
            self.gl_failed.emit(self._gl_error_reason)

    @staticmethod
    def _gl_profile() -> QtOpenGL.QOpenGLVersionProfile:
        prof = QtOpenGL.QOpenGLVersionProfile()
        prof.setVersion(3, 3)
        prof.setProfile(QtGui.QSurfaceFormat.OpenGLContextProfile.CoreProfile)
        return prof

    def _read_gl_string(self, enum_id: int) -> str:
        if self._gl is None:
            return ""
        raw = self._gl.glGetString(enum_id)
        if raw is None:
            return ""
        if isinstance(raw, bytes):
            return raw.decode("utf-8", errors="replace").strip()
        return str(raw).strip()

    def resizeGL(self, w: int, h: int) -> None:
        self._pick_cache_valid = False
        self._pick_image_cache = None

    def _destroy_mesh_gpu(self, buf: _MeshGpuBuffers | None) -> None:
        if buf is None:
            return
        try:
            buf.vao.destroy()
            buf.vbo.destroy()
            if buf.ebo is not None:
                buf.ebo.destroy()
        except Exception:
            pass

    def _destroy_overlays_gpu(self) -> None:
        for item in self._overlays_gpu:
            try:
                item.vao.destroy()
                item.vbo.destroy()
                item.texture.destroy()
            except Exception:
                pass
        self._overlays_gpu.clear()

    def _destroy_material_parts_gpu(self) -> None:
        for part in self._material_parts_gpu:
            self._destroy_mesh_gpu(part.buffers)
        self._material_parts_gpu.clear()

    def release_gpu_resources(self) -> None:
        try:
            self.makeCurrent()
        except Exception:
            pass
        self._destroy_mesh_gpu(self._base_gpu)
        self._base_gpu = None
        self._destroy_mesh_gpu(self._highlight_gpu)
        self._highlight_gpu = None
        self._destroy_mesh_gpu(self._hover_gpu)
        self._hover_gpu = None
        self._destroy_overlays_gpu()
        self._destroy_material_parts_gpu()
        self._destroy_mesh_gpu(self._problem_markers_gpu)
        self._problem_markers_gpu = None
        self._pick_fbo = None
        self._pick_image_cache = None
        self._pick_cache_valid = False
        try:
            self.doneCurrent()
        except Exception:
            pass

    def closeEvent(self, event) -> None:
        self.release_gpu_resources()
        super().closeEvent(event)

    # ------------------------------------------------------------------
    # Upload helpers (called with current GL context)
    # ------------------------------------------------------------------
    def _upload_indexed_mesh(
        self,
        vertices: np.ndarray,
        normals: np.ndarray,
        colors: np.ndarray,
        faces: np.ndarray,
    ) -> _MeshGpuBuffers | None:
        gl = self._gl
        if gl is None or len(vertices) == 0 or len(faces) == 0:
            return None

        v_arr = np.ascontiguousarray(vertices, dtype=np.float32)
        n_arr = np.ascontiguousarray(normals, dtype=np.float32)
        c_arr = np.ascontiguousarray(colors, dtype=np.float32)
        interleaved = np.empty((len(v_arr), 9), dtype=np.float32)
        interleaved[:, 0:3] = v_arr
        interleaved[:, 3:6] = n_arr
        interleaved[:, 6:9] = c_arr
        v_bytes = interleaved.tobytes()

        idx_arr = np.ascontiguousarray(faces.reshape(-1), dtype=np.uint32)
        i_bytes = idx_arr.tobytes()

        vao = QtOpenGL.QOpenGLVertexArrayObject(self)
        vao.create()
        vao.bind()

        vbo = QtOpenGL.QOpenGLBuffer(QtOpenGL.QOpenGLBuffer.Type.VertexBuffer)
        vbo.create()
        vbo.bind()
        vbo.allocate(v_bytes, len(v_bytes))

        ebo = QtOpenGL.QOpenGLBuffer(QtOpenGL.QOpenGLBuffer.Type.IndexBuffer)
        ebo.create()
        ebo.bind()
        ebo.allocate(i_bytes, len(i_bytes))

        stride = 9 * 4
        if self._prog_mesh is not None:
            self._prog_mesh.bind()
            self._prog_mesh.enableAttributeArray(0)
            self._prog_mesh.setAttributeBuffer(0, _GL_FLOAT, 0, 3, stride)
            self._prog_mesh.enableAttributeArray(1)
            self._prog_mesh.setAttributeBuffer(1, _GL_FLOAT, 3 * 4, 3, stride)
            self._prog_mesh.enableAttributeArray(2)
            self._prog_mesh.setAttributeBuffer(2, _GL_FLOAT, 6 * 4, 3, stride)
            self._prog_mesh.release()

        vao.release()
        vbo.release()
        ebo.release()

        return _MeshGpuBuffers(
            vao=vao,
            vbo=vbo,
            ebo=ebo,
            index_count=int(len(idx_arr)),
            vertex_count=int(len(v_arr)),
            vram_bytes=len(v_bytes) + len(i_bytes),
        )

    def _upload_face_subset_ebo(self, face_ids: np.ndarray, rgb01: tuple[float, float, float]) -> _MeshGpuBuffers | None:
        gl = self._gl
        if gl is None or self._base_gpu is None or self._base_faces is None:
            return None
        if len(face_ids) == 0:
            return None
        valid = face_ids[(face_ids >= 0) & (face_ids < len(self._base_faces))]
        if len(valid) == 0:
            return None
        idx_arr = np.ascontiguousarray(self._base_faces[valid].reshape(-1), dtype=np.uint32)
        i_bytes = idx_arr.tobytes()

        vao = QtOpenGL.QOpenGLVertexArrayObject(self)
        vao.create()
        vao.bind()
        self._base_gpu.vbo.bind()

        ebo = QtOpenGL.QOpenGLBuffer(QtOpenGL.QOpenGLBuffer.Type.IndexBuffer)
        ebo.create()
        ebo.bind()
        ebo.allocate(i_bytes, len(i_bytes))

        stride = 9 * 4
        if self._prog_mesh is not None:
            self._prog_mesh.bind()
            self._prog_mesh.enableAttributeArray(0)
            self._prog_mesh.setAttributeBuffer(0, _GL_FLOAT, 0, 3, stride)
            self._prog_mesh.enableAttributeArray(1)
            self._prog_mesh.setAttributeBuffer(1, _GL_FLOAT, 3 * 4, 3, stride)
            self._prog_mesh.enableAttributeArray(2)
            self._prog_mesh.setAttributeBuffer(2, _GL_FLOAT, 6 * 4, 3, stride)
            self._prog_mesh.release()

        vao.release()
        self._base_gpu.vbo.release()
        ebo.release()

        return _MeshGpuBuffers(
            vao=vao,
            vbo=self._base_gpu.vbo,
            ebo=ebo,
            index_count=int(len(idx_arr)),
            vertex_count=0,
            vram_bytes=len(i_bytes),
        )

    def _upload_overlays_if_dirty(self) -> None:
        gl = self._gl
        if gl is None or not self._overlays_dirty:
            return
        self._overlays_dirty = False
        self._destroy_overlays_gpu()
        if not self._pending_overlays:
            return

        for ov in self._pending_overlays:
            tris = ov.get("tris_world")
            tri_nrms = ov.get("tri_normals")
            tri_uvs = ov.get("tri_uvs")
            rgba = ov.get("rgba")
            if tris is None or tri_uvs is None or rgba is None or len(tris) == 0:
                continue

            t_arr = np.asarray(tris, dtype=np.float32)  # (N, 3, 3)
            uv_arr = np.asarray(tri_uvs, dtype=np.float32)  # (N, 3, 2)
            n_faces = len(t_arr)
            if tri_nrms is not None and len(tri_nrms) == n_faces:
                n_arr = np.repeat(np.asarray(tri_nrms, dtype=np.float32)[:, None, :], 3, axis=1)
            else:
                e1 = t_arr[:, 1] - t_arr[:, 0]
                e2 = t_arr[:, 2] - t_arr[:, 0]
                fn = np.cross(e1, e2)
                lens = np.linalg.norm(fn, axis=1, keepdims=True)
                lens[lens < 1e-8] = 1.0
                fn /= lens
                n_arr = np.repeat(fn[:, None, :], 3, axis=1)

            # Offset slightly outward along face normal to avoid z-fighting on curved shells
            t_arr = t_arr + n_arr * 0.04

            interleaved = np.empty((n_faces * 3, 8), dtype=np.float32)
            interleaved[:, 0:3] = t_arr.reshape(-1, 3)
            interleaved[:, 3:6] = n_arr.reshape(-1, 3)
            interleaved[:, 6:8] = uv_arr.reshape(-1, 2)
            v_bytes = np.ascontiguousarray(interleaved, dtype=np.float32).tobytes()

            rgba_u8 = np.ascontiguousarray(rgba, dtype=np.uint8)
            h, w, ch = rgba_u8.shape
            if ch == 3:
                alpha_ch = np.full((h, w, 1), 255, dtype=np.uint8)
                rgba_u8 = np.concatenate([rgba_u8, alpha_ch], axis=2)
            qimg = QtGui.QImage(
                rgba_u8.data,
                w,
                h,
                w * 4,
                QtGui.QImage.Format.Format_RGBA8888,
            ).copy()
            tex = QtOpenGL.QOpenGLTexture(qimg)
            tex.setMinMagFilters(
                QtOpenGL.QOpenGLTexture.Filter.LinearMipMapLinear,
                QtOpenGL.QOpenGLTexture.Filter.Linear,
            )
            tex.setWrapMode(QtOpenGL.QOpenGLTexture.WrapMode.ClampToEdge)

            vao = QtOpenGL.QOpenGLVertexArrayObject(self)
            vao.create()
            vao.bind()
            vbo = QtOpenGL.QOpenGLBuffer(QtOpenGL.QOpenGLBuffer.Type.VertexBuffer)
            vbo.create()
            vbo.bind()
            vbo.allocate(v_bytes, len(v_bytes))

            stride = 8 * 4
            if self._prog_overlay is not None:
                self._prog_overlay.bind()
                self._prog_overlay.enableAttributeArray(0)
                self._prog_overlay.setAttributeBuffer(0, _GL_FLOAT, 0, 3, stride)
                self._prog_overlay.enableAttributeArray(1)
                self._prog_overlay.setAttributeBuffer(1, _GL_FLOAT, 3 * 4, 3, stride)
                self._prog_overlay.enableAttributeArray(2)
                self._prog_overlay.setAttributeBuffer(2, _GL_FLOAT, 6 * 4, 2, stride)
                self._prog_overlay.release()
            vao.release()
            vbo.release()

            self._overlays_gpu.append(
                _OverlayGpuItem(
                    vao=vao,
                    vbo=vbo,
                    texture=tex,
                    vertex_count=int(n_faces * 3),
                    alpha=float(ov.get("alpha", 1.0)),
                    vram_bytes=len(v_bytes) + (w * h * 4),
                )
            )
        self._pending_overlays = []

    def _upload_material_parts_if_dirty(self) -> None:
        if not self._material_parts_dirty:
            return
        self._material_parts_dirty = False
        self._destroy_material_parts_gpu()
        for part in self._pending_material_parts:
            verts = part.get("vertices")
            faces = part.get("faces")
            if verts is None or faces is None or len(verts) == 0 or len(faces) == 0:
                continue
            v = np.ascontiguousarray(verts, dtype=np.float32)
            f = np.ascontiguousarray(faces, dtype=np.uint32)
            nrm = part.get("normals")
            if nrm is None or len(nrm) != len(v):
                nrm = _compute_vertex_normals(v, f)
            rgb = part.get("rgb01", (0.7, 0.7, 0.7))
            col = np.empty((len(v), 3), dtype=np.float32)
            col[:, 0] = float(rgb[0])
            col[:, 1] = float(rgb[1])
            col[:, 2] = float(rgb[2])
            buf = self._upload_indexed_mesh(v, nrm, col, f)
            if buf is not None:
                self._material_parts_gpu.append(
                    _MaterialPartGpuItem(
                        name=str(part.get("name", "Material")),
                        buffers=buf,
                        rgb01=(float(rgb[0]), float(rgb[1]), float(rgb[2])),
                    )
                )
        if self._gl is not None:
            self._pending_material_parts = []

    def _sync_dirty_uploads(self) -> None:
        if self._base_dirty:
            self._base_dirty = False
            self._destroy_mesh_gpu(self._base_gpu)
            self._base_gpu = None
            if (
                self._base_vertices is not None
                and self._base_normals is not None
                and self._base_colors is not None
                and self._base_faces is not None
            ):
                self._base_gpu = self._upload_indexed_mesh(
                    self._base_vertices,
                    self._base_normals,
                    self._base_colors,
                    self._base_faces,
                )
                if self._base_gpu is not None:
                    self._base_normals = None
                    self._base_colors = None
            self._highlight_dirty = True
            self._hover_dirty = True
            self._pick_cache_valid = False

        if self._highlight_dirty:
            self._highlight_dirty = False
            if self._highlight_gpu is not None:
                try:
                    self._highlight_gpu.vao.destroy()
                    if self._highlight_gpu.ebo is not None:
                        self._highlight_gpu.ebo.destroy()
                except Exception:
                    pass
                self._highlight_gpu = None
            self._highlight_gpu = self._upload_face_subset_ebo(self._highlight_faces, (0.22, 0.74, 0.97))

        if self._hover_dirty:
            self._hover_dirty = False
            if self._hover_gpu is not None:
                try:
                    self._hover_gpu.vao.destroy()
                    if self._hover_gpu.ebo is not None:
                        self._hover_gpu.ebo.destroy()
                except Exception:
                    pass
                self._hover_gpu = None
            self._hover_gpu = self._upload_face_subset_ebo(self._hover_faces, (0.98, 0.78, 0.25))

        self._upload_overlays_if_dirty()
        self._upload_material_parts_if_dirty()
        self._upload_problem_markers_if_dirty()

    def _upload_problem_markers_if_dirty(self) -> None:
        if not self._problem_markers_dirty:
            return
        self._problem_markers_dirty = False
        self._destroy_mesh_gpu(self._problem_markers_gpu)
        self._problem_markers_gpu = None
        red_pts, exc_pts, fail_pts = self._pending_problem_markers
        groups: list[tuple[np.ndarray, tuple[float, float, float], float]] = []
        r_base = max(0.85, 0.008 * float(self._radius))
        if red_pts is not None and len(red_pts) > 0:
            groups.append((red_pts, (0.98, 0.76, 0.14), r_base))
        if exc_pts is not None and len(exc_pts) > 0:
            groups.append((exc_pts, (0.95, 0.36, 0.22), r_base * 1.1))
        if fail_pts is not None and len(fail_pts) > 0:
            groups.append((fail_pts, (0.98, 0.16, 0.16), r_base * 1.35))
        if not groups:
            return

        unit_v = np.array(
            [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]],
            dtype=np.float32,
        )
        unit_f = np.array(
            [[0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4], [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5]],
            dtype=np.uint32,
        )
        v_list: list[np.ndarray] = []
        n_list: list[np.ndarray] = []
        c_list: list[np.ndarray] = []
        f_list: list[np.ndarray] = []
        v_off = 0
        for pts, rgb, rad in groups:
            n_pts = len(pts)
            verts = pts[:, None, :] + unit_v[None, :, :] * float(rad)
            nrms = np.broadcast_to(unit_v[None, :, :], (n_pts, 6, 3)).copy()
            cols = np.empty((n_pts, 6, 3), dtype=np.float32)
            cols[..., 0], cols[..., 1], cols[..., 2] = rgb
            faces = unit_f[None, :, :] + (np.arange(n_pts, dtype=np.uint32) * 6 + np.uint32(v_off))[:, None, None]
            v_list.append(verts.reshape(-1, 3))
            n_list.append(nrms.reshape(-1, 3))
            c_list.append(cols.reshape(-1, 3))
            f_list.append(faces.reshape(-1, 3))
            v_off += n_pts * 6
        self._problem_markers_gpu = self._upload_indexed_mesh(
            np.vstack(v_list),
            np.vstack(n_list),
            np.vstack(c_list),
            np.vstack(f_list),
        )

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------
    def _clip_params(self) -> tuple[int, float]:
        if self._z_clip_fraction >= 0.999:
            return 0, float(self._z_max + 1.0)
        z_cut = float(self._z_min + (self._z_max - self._z_min) * self._z_clip_fraction)
        return 1, z_cut

    def paintGL(self) -> None:
        gl = self._gl
        if not self._gl_initialized or gl is None or self._prog_mesh is None:
            return

        self._sync_dirty_uploads()

        w = max(1, int(self.width()))
        h = max(1, int(self.height()))
        dpr = max(1.0, float(self.devicePixelRatioF()))
        gl.glViewport(0, 0, int(round(w * dpr)), int(round(h * dpr)))
        gl.glClearColor(0.039, 0.055, 0.090, 1.0)
        gl.glClear(_GL_COLOR_BUFFER_BIT | _GL_DEPTH_BUFFER_BIT)
        gl.glEnable(_GL_DEPTH_TEST)

        mvp, mv = self._compute_mvp_matrices(w, h)
        use_clip, z_cut = self._clip_params()

        gl.glPolygonMode(_GL_FRONT_AND_BACK, _GL_LINE if self._wireframe else _GL_FILL)

        has_final = len(self._material_parts_gpu) > 0
        draw_final_parts = has_final and self._view_mode in {"final_materials", "optical_sim"}

        self._prog_mesh.bind()
        self._prog_mesh.setUniformValue("u_mvp", mvp)
        self._prog_mesh.setUniformValue("u_model_view", mv)
        gl.glUniform1f(self._prog_mesh.uniformLocation("u_z_clip_max"), float(z_cut))
        gl.glUniform1i(self._prog_mesh.uniformLocation("u_use_clip"), int(use_clip))
        gl.glUniform1i(self._prog_mesh.uniformLocation("u_unlit"), 0)
        gl.glUniform1f(self._prog_mesh.uniformLocation("u_alpha"), 1.0)
        gl.glUniform1i(self._prog_mesh.uniformLocation("u_use_override_color"), 0)

        if draw_final_parts:
            if self._show_base_during_final and self._base_gpu is not None:
                self._base_gpu.vao.bind()
                gl.glDrawElements(_GL_TRIANGLES, self._base_gpu.index_count, _GL_UNSIGNED_INT, shiboken6.VoidPtr(0))
                self._base_gpu.vao.release()

            for part in self._material_parts_gpu:
                if self._single_layer_filter and part.name != self._single_layer_filter:
                    continue
                part.buffers.vao.bind()
                gl.glDrawElements(_GL_TRIANGLES, part.buffers.index_count, _GL_UNSIGNED_INT, shiboken6.VoidPtr(0))
                part.buffers.vao.release()
        elif self._base_gpu is not None:
            self._base_gpu.vao.bind()
            gl.glDrawElements(_GL_TRIANGLES, self._base_gpu.index_count, _GL_UNSIGNED_INT, shiboken6.VoidPtr(0))
            self._base_gpu.vao.release()

        # Selection highlight overlay (drawn even in final mode if user inspects regions, or in edit modes)
        if not draw_final_parts:
            gl.glEnable(_GL_BLEND)
            gl.glBlendFunc(_GL_SRC_ALPHA, _GL_ONE_MINUS_SRC_ALPHA)
            gl.glEnable(_GL_POLYGON_OFFSET_FILL)
            gl.glPolygonOffset(-1.5, -1.5)
            gl.glUniform1i(self._prog_mesh.uniformLocation("u_use_override_color"), 1)

            if self._highlight_gpu is not None:
                self._prog_mesh.setUniformValue("u_override_color", QtGui.QVector3D(0.22, 0.74, 0.97))
                gl.glUniform1f(self._prog_mesh.uniformLocation("u_alpha"), 0.42)
                self._highlight_gpu.vao.bind()
                gl.glDrawElements(_GL_TRIANGLES, self._highlight_gpu.index_count, _GL_UNSIGNED_INT, shiboken6.VoidPtr(0))
                self._highlight_gpu.vao.release()

            if self._hover_gpu is not None:
                self._prog_mesh.setUniformValue("u_override_color", QtGui.QVector3D(0.98, 0.80, 0.28))
                gl.glUniform1f(self._prog_mesh.uniformLocation("u_alpha"), 0.55)
                self._hover_gpu.vao.bind()
                gl.glDrawElements(_GL_TRIANGLES, self._hover_gpu.index_count, _GL_UNSIGNED_INT, shiboken6.VoidPtr(0))
                self._hover_gpu.vao.release()

            gl.glDisable(_GL_POLYGON_OFFSET_FILL)
            gl.glDisable(_GL_BLEND)

        self._prog_mesh.release()

        # Live artwork texture overlays in original/live/optical modes
        if self._overlays_gpu and self._view_mode in {"live_artwork", "original_solid", "optical_sim"} and self._prog_overlay is not None:
            if not (self._view_mode == "optical_sim" and has_final):
                gl.glPolygonMode(_GL_FRONT_AND_BACK, _GL_FILL)
                gl.glEnable(_GL_BLEND)
                gl.glBlendFunc(_GL_SRC_ALPHA, _GL_ONE_MINUS_SRC_ALPHA)
                gl.glEnable(_GL_POLYGON_OFFSET_FILL)
                gl.glPolygonOffset(-2.0, -2.0)

                self._prog_overlay.bind()
                self._prog_overlay.setUniformValue("u_mvp", mvp)
                self._prog_overlay.setUniformValue("u_model_view", mv)
                gl.glUniform1f(self._prog_overlay.uniformLocation("u_z_clip_max"), float(z_cut))
                gl.glUniform1i(self._prog_overlay.uniformLocation("u_use_clip"), int(use_clip))
                gl.glUniform1i(self._prog_overlay.uniformLocation("u_tex"), 0)

                for item in self._overlays_gpu:
                    gl.glUniform1f(self._prog_overlay.uniformLocation("u_alpha"), float(item.alpha))
                    gl.glActiveTexture(_GL_TEXTURE0)
                    item.texture.bind(0)
                    item.vao.bind()
                    gl.glDrawArrays(_GL_TRIANGLES, 0, item.vertex_count)
                    item.vao.release()
                    item.texture.release(0)

                self._prog_overlay.release()
                gl.glDisable(_GL_POLYGON_OFFSET_FILL)
                gl.glDisable(_GL_BLEND)

        if self._show_problem_cells and self._problem_markers_gpu is not None:
            gl.glPolygonMode(_GL_FRONT_AND_BACK, _GL_FILL)
            gl.glEnable(_GL_POLYGON_OFFSET_FILL)
            gl.glPolygonOffset(-3.0, -3.0)
            self._prog_mesh.bind()
            self._prog_mesh.setUniformValue("u_mvp", mvp)
            self._prog_mesh.setUniformValue("u_model_view", mv)
            gl.glUniform1f(self._prog_mesh.uniformLocation("u_z_clip_max"), float(z_cut))
            gl.glUniform1i(self._prog_mesh.uniformLocation("u_use_clip"), int(use_clip))
            gl.glUniform1i(self._prog_mesh.uniformLocation("u_unlit"), 1)
            gl.glUniform1f(self._prog_mesh.uniformLocation("u_alpha"), 1.0)
            gl.glUniform1i(self._prog_mesh.uniformLocation("u_use_override_color"), 0)
            self._problem_markers_gpu.vao.bind()
            gl.glDrawElements(_GL_TRIANGLES, self._problem_markers_gpu.index_count, _GL_UNSIGNED_INT, shiboken6.VoidPtr(0))
            self._problem_markers_gpu.vao.release()
            self._prog_mesh.release()
            gl.glDisable(_GL_POLYGON_OFFSET_FILL)

        gl.glPolygonMode(_GL_FRONT_AND_BACK, _GL_FILL)

    # ------------------------------------------------------------------
    # GPU gl_PrimitiveID face picking via cached offscreen FBO
    # ------------------------------------------------------------------
    def invalidate_pick_cache(self) -> None:
        self._pick_cache_valid = False

    def pick_face_at_pixel(self, px: int, py: int) -> int | None:
        gl = self._gl
        if not self._gl_initialized or gl is None or self._prog_pick is None:
            return None
        if self._base_faces is None or len(self._base_faces) == 0:
            return None

        w = max(1, int(self.width()))
        h = max(1, int(self.height()))
        if px < 0 or py < 0 or px >= w or py >= h:
            return None

        if not self._pick_cache_valid or self._pick_image_cache is None or self._pick_fbo_size != (w, h):
            self.makeCurrent()
            try:
                self._sync_dirty_uploads()
                if self._base_gpu is None:
                    return None
                if self._pick_fbo is None or self._pick_fbo_size != (w, h):
                    fmt = QtOpenGL.QOpenGLFramebufferObjectFormat()
                    fmt.setAttachment(QtOpenGL.QOpenGLFramebufferObject.Attachment.Depth)
                    self._pick_fbo = QtOpenGL.QOpenGLFramebufferObject(w, h, fmt)
                    self._pick_fbo_size = (w, h)

                self._pick_fbo.bind()
                gl.glViewport(0, 0, w, h)
                gl.glClearColor(0.0, 0.0, 0.0, 1.0)
                gl.glClear(_GL_COLOR_BUFFER_BIT | _GL_DEPTH_BUFFER_BIT)
                gl.glEnable(_GL_DEPTH_TEST)
                gl.glPolygonMode(_GL_FRONT_AND_BACK, _GL_FILL)

                mvp, _mv = self._compute_mvp_matrices(w, h)
                use_clip, z_cut = self._clip_params()
                self._prog_pick.bind()
                self._prog_pick.setUniformValue("u_mvp", mvp)
                gl.glUniform1f(self._prog_pick.uniformLocation("u_z_clip_max"), float(z_cut))
                gl.glUniform1i(self._prog_pick.uniformLocation("u_use_clip"), int(use_clip))

                self._base_gpu.vao.bind()
                gl.glDrawElements(_GL_TRIANGLES, self._base_gpu.index_count, _GL_UNSIGNED_INT, shiboken6.VoidPtr(0))
                self._base_gpu.vao.release()

                self._prog_pick.release()
                self._pick_fbo.release()

                self._pick_image_cache = self._pick_fbo.toImage()
                self._pick_cache_valid = True
            finally:
                self.doneCurrent()

        img = self._pick_image_cache
        if img is None or px >= img.width() or py >= img.height():
            return None
        col = img.pixelColor(int(px), int(py))
        pid = int(col.red()) + (int(col.green()) << 8) + (int(col.blue()) << 16)
        if pid <= 0:
            return None
        face_id = pid - 1
        if 0 <= face_id < len(self._base_faces):
            return int(face_id)
        return None

    def query_driver_vram_mb(self) -> tuple[float | None, float | None]:
        """Query NVX driver total/available VRAM in MB when exposed."""
        gl = self._gl
        if not self._gl_initialized or gl is None:
            return None, None
        try:
            self.makeCurrent()
            total_kb = gl.glGetIntegerv(_GL_NVX_GPU_MEM_TOTAL_KB)
            avail_kb = gl.glGetIntegerv(_GL_NVX_GPU_MEM_AVAIL_KB)
            total_mb = float(total_kb[0] if isinstance(total_kb, (list, tuple)) else total_kb) / 1024.0
            avail_mb = float(avail_kb[0] if isinstance(avail_kb, (list, tuple)) else avail_kb) / 1024.0
            if total_mb > 0:
                return total_mb, avail_mb
        except Exception:
            pass
        finally:
            try:
                self.doneCurrent()
            except Exception:
                pass
        return None, None

    # ------------------------------------------------------------------
    # Mouse forwarding when delegated by Viewport3DWidget
    # ------------------------------------------------------------------
    def mousePressEvent(self, event) -> None:
        if self.event_delegate is not None and self.event_delegate("press", event):
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self.event_delegate is not None and self.event_delegate("move", event):
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if self.event_delegate is not None and self.event_delegate("release", event):
            return
        super().mouseReleaseEvent(event)

    def wheelEvent(self, event) -> None:
        if self.event_delegate is not None and self.event_delegate("wheel", event):
            return
        super().wheelEvent(event)


def probe_opengl_support() -> dict[str, object]:
    """Probe whether Qt OpenGL 3.3 Core context creation works in current platform."""
    try:
        qpa = QtGui.QGuiApplication.platformName().lower()
    except Exception:
        qpa = ""
    if "offscreen" in qpa or "minimal" in qpa:
        return {"available": False, "reason": f"Headless QPA platform {qpa!r}", "renderer": ""}

    ctx = QtGui.QOpenGLContext()
    fmt = QtGui.QSurfaceFormat()
    fmt.setRenderableType(QtGui.QSurfaceFormat.RenderableType.OpenGL)
    fmt.setProfile(QtGui.QSurfaceFormat.OpenGLContextProfile.CoreProfile)
    fmt.setVersion(3, 3)
    ctx.setFormat(fmt)
    if not ctx.create():
        return {"available": False, "reason": "QOpenGLContext.create() failed", "renderer": ""}

    surf = QtGui.QOffscreenSurface()
    surf.setFormat(ctx.format())
    surf.create()
    if not surf.isValid() or not ctx.makeCurrent(surf):
        return {"available": False, "reason": "Offscreen GL surface makeCurrent failed", "renderer": ""}
    renderer = ""
    try:
        prof = QtOpenGL.QOpenGLVersionProfile()
        prof.setVersion(3, 3)
        prof.setProfile(QtGui.QSurfaceFormat.OpenGLContextProfile.CoreProfile)
        gl = QtOpenGL.QOpenGLVersionFunctionsFactory.get(prof, ctx)
        if gl is not None and gl.initializeOpenGLFunctions():
            raw = gl.glGetString(_GL_RENDERER)
            renderer = raw.decode("utf-8", errors="replace").strip() if isinstance(raw, bytes) else str(raw or "")
    finally:
        ctx.doneCurrent()
    return {"available": True, "reason": "", "renderer": renderer}
