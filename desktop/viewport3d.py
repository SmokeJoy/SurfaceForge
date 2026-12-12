"""Solid triangular 3D viewport with raycast surface picking, patch/brush/lasso tools & live per-pixel texture mapping."""

from __future__ import annotations

import numpy as np
from PIL import Image
from PySide6.QtCore import QPointF, Qt, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QDragEnterEvent,
    QDropEvent,
    QImage,
    QMouseEvent,
    QPainter,
    QPen,
    QPixmap,
    QPolygonF,
    QWheelEvent,
)
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QStackedLayout,
    QVBoxLayout,
    QWidget,
)
import trimesh

from desktop.gl_viewport import GLMeshCanvas, VIEW_MODES, probe_opengl_support
from engine.geometry.surface_selection import (
    RegionParameterization,
    brush_select_faces,
    compute_region_parameterization,
    grow_contiguous_patch,
    lasso_select_faces,
    pick_visible_face,
    sample_artwork_for_uv,
    select_connected_body,
)

_VIEW_MODE_LABELS = [
    ("original_solid", "Solido Originale"),
    ("live_artwork", "Anteprima Grafica Live"),
    ("optical_sim", "Simulazione Ottica"),
    ("final_materials", "Materiali Finali"),
]

_TOOL_MODES = [
    ("orbit", "Orbita"),
    ("patch", "Patch Curva"),
    ("triangle", "Triangolo"),
    ("body", "Corpo"),
    ("brush_add", "Pennello +"),
    ("brush_remove", "Pennello -"),
    ("lasso_add", "Lazo +"),
    ("lasso_remove", "Lazo -"),
    ("move_artwork", "Muovi Grafica"),
]


class Viewport3DWidget(QWidget):
    """Interactive solid 3D mesh viewport with face picking, live UV textures, LOD & post-clamp inspection."""

    surface_selected = Signal(str)
    file_dropped = Signal(str)
    image_transform_changed = Signal(float, float, float)  # off_x, off_y, rot_deg
    roi_regions_changed = Signal(list)
    region_faces_picked = Signal(list, str)  # face_ids, op ("replace" | "add" | "remove")

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(260, 220)
        self.setAcceptDrops(True)
        self.setMouseTracking(True)

        self._yaw_deg: float = -32.0
        self._pitch_deg: float = 18.0
        self._zoom: float = 1.0
        self._pan_x: float = 0.0
        self._pan_y: float = 0.0
        self._last_pos = None
        self._mouse_btn = None

        self._show_split_overlay: bool = True
        self._show_protected: bool = True
        self._show_problem_cells: bool = True
        self._wireframe: bool = False
        self._show_uv_mode: bool = False
        self._show_distortion: bool = False
        self._clip_fraction: float = 1.0
        self._drag_artwork_mode: bool = False
        self._draw_roi_mode: bool = False
        self._tool_mode: str = "orbit"
        self._view_mode: str = "original_solid"

        self._roi_regions: list[dict] = []
        self._uv_draw_rect_px: tuple[int, int, int, int] = (0, 0, 0, 0)
        self._roi_drag_start = None
        self._roi_drag_cur = None
        self._lasso_points_px: list[tuple[float, float]] = []
        self._img_off_x: float = 0.0
        self._img_off_y: float = 0.0
        self._img_rot_deg: float = 0.0

        # Mesh & selection state
        self._mesh: trimesh.Trimesh | None = None
        self._render_mesh: trimesh.Trimesh | None = None
        self._lod_orig_face_ids: np.ndarray | None = None
        self._visual_lod_active: bool = False
        self._shared_raycaster = None
        self._center: np.ndarray = np.zeros(3, dtype=np.float64)
        self._radius_mm: float = 50.0
        self._selected_faces: set[int] = set()
        self._hover_faces: set[int] = set()
        self._interaction_locked: bool = False

        # Live texture overlays & caches
        self._live_region_overlays: list[dict] = []
        self._param_cache: dict[tuple[tuple[int, ...], str], RegionParameterization] = {}
        self._pil_image_cache: dict[str, Image.Image] = {}
        self._gl_tex_cache: dict[tuple, np.ndarray] = {}

        # Final solid meshes (post-engine material parts, NEVER dot clouds)
        self._final_meshes: dict[str, trimesh.Trimesh] = {}
        self._final_filament_colors: dict[str, tuple[float, float, float]] = {}
        self._optical_sim_meshes: dict[str, trimesh.Trimesh] = {}
        self._cpu_final_mesh: trimesh.Trimesh | None = None
        self._cpu_final_colors: np.ndarray | None = None

        # Legacy point-cloud fallback buffers (only used if set_mesh_data called directly without final meshes)
        self._points: np.ndarray | None = None
        self._normals: np.ndarray | None = None
        self._colors: np.ndarray | None = None
        self._split_points: np.ndarray | None = None
        self._protected_points: np.ndarray | None = None
        self._material_layers: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self._active_layer_filter: str = "Tutti"
        self._uv_srgb: np.ndarray | None = None
        self._is_post_clamp_mode: bool = False
        self._info_text: str = "Trascina qui un file STL/OBJ/3MF o PNG/JPG"

        # GPU OpenGL 3.3 Core canvas + CPU fallback stack
        self._gpu_probe = probe_opengl_support()
        self._canvas_host = QWidget(self)
        self._canvas_host.setMouseTracking(True)
        self._canvas_stack = QStackedLayout(self._canvas_host)
        self._canvas_stack.setContentsMargins(0, 0, 0, 0)

        self._cpu_canvas = QLabel(self._canvas_host)
        self._cpu_canvas.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._cpu_canvas.setMouseTracking(True)
        self._cpu_canvas.setStyleSheet("background-color: #14171f; border: 1px solid #2a3140; border-radius: 6px;")
        self._canvas_stack.addWidget(self._cpu_canvas)

        self._gl_canvas: GLMeshCanvas | None = None
        if bool(self._gpu_probe.get("available")):
            try:
                self._gl_canvas = GLMeshCanvas(self._canvas_host)
                self._gl_canvas.event_delegate = self._forward_gl_event
                self._gl_canvas.gl_failed.connect(self._on_gl_failed)
                self._canvas_stack.addWidget(self._gl_canvas)
                self._canvas_stack.setCurrentWidget(self._gl_canvas)
            except Exception:
                self._gl_canvas = None
                self._canvas_stack.setCurrentWidget(self._cpu_canvas)
        else:
            self._canvas_stack.setCurrentWidget(self._cpu_canvas)

        self._canvas: QWidget = self._gl_canvas if self._gl_canvas is not None else self._cpu_canvas

        self._lbl_hud = QLabel(self)
        self._lbl_hud.setStyleSheet(
            "color: #cbd5e1; background-color: #111827; border: 1px solid #1e293b; "
            "border-radius: 4px; padding: 3px 8px; font-size: 11px;"
        )
        self._lbl_hud.setWordWrap(False)

        # Toolbar row 1: Camera & overlays
        bar1 = QHBoxLayout()
        bar1.setContentsMargins(0, 0, 0, 2)
        self._lbl_status = QLabel("SX: Azione/Ruota | DX: Pan | Rotella: Zoom")
        self._lbl_status.setStyleSheet("color: #9aa8be; font-size: 11px;")
        btn_front = QPushButton("Fronte")
        btn_front.clicked.connect(lambda: self.set_angles(0.0, 0.0))
        btn_top = QPushButton("Alto")
        btn_top.clicked.connect(lambda: self.set_angles(0.0, 75.0))
        btn_reset = QPushButton("Reset")
        btn_reset.clicked.connect(self.reset_view)
        self.btn_wire = QPushButton("Wireframe")
        self.btn_wire.setCheckable(True)
        self.btn_wire.toggled.connect(self._toggle_wireframe)
        self.btn_uv = QPushButton("2D UV")
        self.btn_uv.setCheckable(True)
        self.btn_uv.toggled.connect(self._toggle_uv)
        self.btn_draw_roi = QPushButton("Disegna ROI")
        self.btn_draw_roi.setCheckable(True)
        self.btn_draw_roi.toggled.connect(self._toggle_draw_roi)

        bar1.addWidget(self._lbl_status)
        bar1.addStretch()
        bar1.addWidget(QLabel("Vista:"))
        self.cb_view_mode = QComboBox()
        for vcode, vlabel in _VIEW_MODE_LABELS:
            self.cb_view_mode.addItem(vlabel, userData=vcode)
        self.cb_view_mode.currentIndexChanged.connect(self._on_view_mode_changed)
        self.cb_view_mode.setMaximumHeight(24)
        bar1.addWidget(self.cb_view_mode)
        for b in (btn_front, btn_top, btn_reset, self.btn_wire, self.btn_uv, self.btn_draw_roi):
            b.setMaximumHeight(24)
            bar1.addWidget(b)

        # Toolbar row 2: 3D selection tools, patch angle, brush radius & distortion
        bar2 = QHBoxLayout()
        bar2.setContentsMargins(0, 0, 0, 2)
        bar2.addWidget(QLabel("Strumento 3D:"))
        self.cb_tool = QComboBox()
        for code, label in _TOOL_MODES:
            self.cb_tool.addItem(label, userData=code)
        self.cb_tool.currentIndexChanged.connect(self._on_tool_changed)
        bar2.addWidget(self.cb_tool)

        bar2.addWidget(QLabel("Angolo °:"))
        self.sp_patch_angle = QDoubleSpinBox()
        self.sp_patch_angle.setRange(2.0, 175.0)
        self.sp_patch_angle.setValue(35.0)
        self.sp_patch_angle.setSingleStep(5.0)
        self.sp_patch_angle.setMinimumWidth(78)
        bar2.addWidget(self.sp_patch_angle)

        bar2.addWidget(QLabel("Pennello mm:"))
        self.sp_brush_radius = QDoubleSpinBox()
        self.sp_brush_radius.setRange(1.0, 200.0)
        self.sp_brush_radius.setValue(15.0)
        self.sp_brush_radius.setSingleStep(2.5)
        self.sp_brush_radius.setMinimumWidth(78)
        bar2.addWidget(self.sp_brush_radius)

        self.chk_distortion = QCheckBox("Distorsione")
        self.chk_distortion.toggled.connect(self._toggle_distortion)
        bar2.addWidget(self.chk_distortion)
        bar2.addStretch()

        # Toolbar row 3: Material layer filter, seam/protected, artwork drag, Z clip
        bar3 = QHBoxLayout()
        bar3.setContentsMargins(0, 0, 0, 4)
        bar3.addWidget(QLabel("Layer:"))
        self.cb_layer = QComboBox()
        self.cb_layer.addItem("Tutti")
        self.cb_layer.setMinimumWidth(130)
        self.cb_layer.currentTextChanged.connect(self._on_layer_changed)
        bar3.addWidget(self.cb_layer)

        self.chk_split = QCheckBox("Seam")
        self.chk_split.setChecked(True)
        self.chk_split.toggled.connect(self._toggle_split)
        self.chk_prot = QCheckBox("Zone Protette")
        self.chk_prot.setChecked(True)
        self.chk_prot.toggled.connect(self._toggle_prot)
        self.chk_problem_cells = QCheckBox("Zone Critiche")
        self.chk_problem_cells.setChecked(True)
        self.chk_problem_cells.toggled.connect(self._toggle_problem_cells)
        self.chk_drag_img = QCheckBox("Muovi Artwork")
        self.chk_drag_img.toggled.connect(self._toggle_drag_img)
        bar3.addWidget(self.chk_split)
        bar3.addWidget(self.chk_prot)
        bar3.addWidget(self.chk_problem_cells)
        bar3.addWidget(self.chk_drag_img)

        bar3.addWidget(QLabel("Sezione Z:"))
        self.sl_clip = QSlider(Qt.Orientation.Horizontal)
        self.sl_clip.setRange(10, 100)
        self.sl_clip.setValue(100)
        self.sl_clip.setMaximumWidth(110)
        self.sl_clip.valueChanged.connect(self._on_clip_changed)
        bar3.addWidget(self.sl_clip)
        self._lbl_clip = QLabel("100%")
        bar3.addWidget(self._lbl_clip)
        bar3.addStretch()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addLayout(bar1)
        layout.addLayout(bar2)
        layout.addLayout(bar3)
        layout.addWidget(self._lbl_hud)
        layout.addWidget(self._canvas_host, 1)

    def is_gpu_rendering_active(self) -> bool:
        return bool(self._gl_canvas is not None and not self._gl_canvas.gl_error_reason)

    def gpu_renderer_name(self) -> str:
        if self._gl_canvas is not None:
            return self._gl_canvas.gl_renderer_name or str(self._gpu_probe.get("renderer", ""))
        return ""

    def vram_used_mb(self) -> float:
        if self._gl_canvas is not None:
            return float(self._gl_canvas.vram_used_mb())
        return 0.0

    def _on_gl_failed(self, _reason: str) -> None:
        self._canvas_stack.setCurrentWidget(self._cpu_canvas)
        self._canvas = self._cpu_canvas
        self._render()

    def _forward_gl_event(self, kind: str, event) -> bool:
        if self._gl_canvas is None:
            return False
        if kind == "wheel":
            self.wheelEvent(event)
            return True
        pos_in_self = QPointF(self._gl_canvas.mapTo(self, event.position().toPoint()))
        mapped = QMouseEvent(
            event.type(),
            pos_in_self,
            event.globalPosition(),
            event.button(),
            event.buttons(),
            event.modifiers(),
        )
        if kind == "press":
            self.mousePressEvent(mapped)
        elif kind == "move":
            self.mouseMoveEvent(mapped)
        elif kind == "release":
            self.mouseReleaseEvent(mapped)
        return True

    def _on_view_mode_changed(self, _idx: int) -> None:
        mode = str(self.cb_view_mode.currentData() or "original_solid")
        if mode in VIEW_MODES:
            self._view_mode = mode
        if self._gl_canvas is not None:
            self._gl_canvas.set_view_mode(self._view_mode)
        self._render()

    def set_view_mode(self, mode: str) -> None:
        normalized = str(mode).strip().lower()
        if normalized not in VIEW_MODES:
            raise ValueError(f"Unsupported view mode: {mode!r}")
        idx = self.cb_view_mode.findData(normalized)
        if idx >= 0:
            self.cb_view_mode.setCurrentIndex(idx)
        else:
            self._view_mode = normalized
            if self._gl_canvas is not None:
                self._gl_canvas.set_view_mode(self._view_mode)
            self._render()

    def view_mode(self) -> str:
        return self._view_mode

    def set_shared_raycaster(self, raycaster) -> None:
        self._shared_raycaster = raycaster

    def release_transient_caches(self, *, keep_gpu_visuals: bool = True) -> None:
        """Release heavy CPU viewport caches (BVH, parameterization, PIL/texture caches, CPU staging arrays)."""
        self._param_cache.clear()
        self._gl_tex_cache.clear()
        self._pil_image_cache.clear()
        if self._shared_raycaster is not None:
            try:
                self._shared_raycaster.release_bvh()
            except Exception:
                pass
        if self._mesh is not None and hasattr(self._mesh, "_cache"):
            try:
                self._mesh._cache.clear()
            except Exception:
                pass
        if keep_gpu_visuals and self._gl_canvas is not None and self.is_gpu_rendering_active():
            self._live_region_overlays = []
            try:
                self._gl_canvas.release_cpu_staging_buffers()
            except Exception:
                pass

    def _on_tool_changed(self, _idx: int) -> None:
        self._tool_mode = str(self.cb_tool.currentData() or "orbit")
        self._drag_artwork_mode = self._tool_mode == "move_artwork"
        self.chk_drag_img.blockSignals(True)
        self.chk_drag_img.setChecked(self._drag_artwork_mode)
        self.chk_drag_img.blockSignals(False)
        self._hover_faces.clear()
        self._render()

    def set_tool_mode(self, mode: str) -> None:
        idx = self.cb_tool.findData(mode)
        if idx >= 0:
            self.cb_tool.setCurrentIndex(idx)

    def reset_view(self) -> None:
        self._yaw_deg = -32.0
        self._pitch_deg = 18.0
        self._zoom = 1.0
        self._pan_x = 0.0
        self._pan_y = 0.0
        self.sl_clip.setValue(100)
        self._render()

    def set_angles(self, yaw_deg: float, pitch_deg: float) -> None:
        self._yaw_deg = yaw_deg
        self._pitch_deg = pitch_deg
        self._render()

    def _toggle_split(self, checked: bool) -> None:
        self._show_split_overlay = checked
        self._render()

    def _toggle_prot(self, checked: bool) -> None:
        self._show_protected = checked
        self._render()

    def _toggle_problem_cells(self, checked: bool) -> None:
        self._show_problem_cells = checked
        if self._gl_canvas is not None:
            self._gl_canvas.set_show_problem_cells(checked)
        self._render()

    def _toggle_wireframe(self, checked: bool) -> None:
        self._wireframe = checked
        if self._gl_canvas is not None:
            self._gl_canvas.set_wireframe(checked)
        self._render()

    def _toggle_distortion(self, checked: bool) -> None:
        self._show_distortion = checked
        self._render()

    def _toggle_uv(self, checked: bool) -> None:
        self._show_uv_mode = checked
        self._render()

    def _toggle_drag_img(self, checked: bool) -> None:
        self._drag_artwork_mode = checked
        if checked and self._tool_mode != "move_artwork":
            self.set_tool_mode("move_artwork")
        elif not checked and self._tool_mode == "move_artwork":
            self.set_tool_mode("orbit")

    def _toggle_draw_roi(self, checked: bool) -> None:
        self._draw_roi_mode = checked
        if checked and not self._show_uv_mode:
            self.btn_uv.setChecked(True)

    def set_roi_regions(self, regions: list[dict]) -> None:
        self._roi_regions = [dict(r) for r in (regions or [])]
        if self._show_uv_mode:
            self._render()

    def _on_clip_changed(self, val: int) -> None:
        self._clip_fraction = val / 100.0
        self._lbl_clip.setText(f"{val}%")
        if self._gl_canvas is not None:
            self._gl_canvas.set_z_clip_fraction(self._clip_fraction)
        self._render()

    def _on_layer_changed(self, text: str) -> None:
        self._active_layer_filter = text or "Tutti"
        if self._gl_canvas is not None:
            self._gl_canvas.set_single_layer_filter(self._active_layer_filter)
        self._render()

    def set_image_transform_state(self, off_x: float, off_y: float, rot_deg: float) -> None:
        self._img_off_x = off_x
        self._img_off_y = off_y
        self._img_rot_deg = rot_deg

    def set_uv_image(self, uv_srgb: np.ndarray | None) -> None:
        self._uv_srgb = uv_srgb
        if self._show_uv_mode:
            self._render()

    def set_selected_faces(self, face_ids: list[int]) -> None:
        self._selected_faces = {int(f) for f in face_ids}
        if self._gl_canvas is not None:
            self._gl_canvas.set_highlight_faces(sorted(self._selected_faces))
        self._render()

    def _build_baked_overlay_rgba(
        self,
        pil_im: Image.Image,
        ov: dict,
        aspect: float,
        tex_res: int = 512,
    ) -> np.ndarray:
        off = ov.get("image_offset_xy") if ov.get("image_offset_xy") is not None else (ov.get("offset_xy") or [0.0, 0.0])
        crop = ov.get("image_crop_uv") if ov.get("image_crop_uv") is not None else (ov.get("crop_uv") or [0.0, 0.0, 1.0, 1.0])
        sc = float(ov.get("image_scale") if ov.get("image_scale") is not None else ov.get("scale", 1.0))
        rot = float(ov.get("image_rotation_deg") if ov.get("image_rotation_deg") is not None else ov.get("rotation_deg", 0.0))
        fmode = str(ov.get("image_fit_mode") or ov.get("fit_mode") or "contain")
        key = (
            id(pil_im),
            tuple(pil_im.size),
            round(float(aspect), 4),
            round(float(off[0]), 4),
            round(float(off[1]), 4),
            round(sc, 4),
            round(rot, 3),
            fmode,
            tuple(round(float(c), 4) for c in crop),
            int(tex_res),
        )
        if key in self._gl_tex_cache:
            return self._gl_tex_cache[key]

        us = np.linspace(0.0, 1.0, tex_res, dtype=np.float64)
        vs = np.linspace(0.0, 1.0, tex_res, dtype=np.float64)
        ug, vg = np.meshgrid(us, vs)
        uv_flat = np.column_stack([ug.reshape(-1), vg.reshape(-1)])
        rgb, in_art = sample_artwork_for_uv(
            pil_im,
            uv_flat,
            region_aspect=aspect,
            offset_xy=(float(off[0]), float(off[1])),
            scale=sc,
            rotation_deg=rot,
            fit_mode=fmode,
            crop_uv=(float(crop[0]), float(crop[1]), float(crop[2]), float(crop[3])),
            background_rgb=(0.18, 0.22, 0.28),
        )
        rgba = np.empty((tex_res, tex_res, 4), dtype=np.uint8)
        rgba[:, :, :3] = np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8).reshape(tex_res, tex_res, 3)
        rgba[:, :, 3] = np.where(in_art.reshape(tex_res, tex_res), 255, 195).astype(np.uint8)
        if len(self._gl_tex_cache) > 16:
            self._gl_tex_cache.clear()
        self._gl_tex_cache[key] = rgba
        return rgba

    def _sync_gl_live_overlays(self) -> None:
        if self._gl_canvas is None:
            return
        if self._mesh is None or not self._live_region_overlays:
            self._gl_canvas.set_live_overlays([])
            return
        verts = np.asarray(self._mesh.vertices, dtype=np.float32)
        faces_all = np.asarray(self._mesh.faces, dtype=np.int64)
        fnormals = np.asarray(self._mesh.face_normals, dtype=np.float32)
        gl_items: list[dict] = []
        for ov in self._live_region_overlays:
            fids = [int(f) for f in (ov.get("face_ids") or []) if 0 <= int(f) < len(faces_all)]
            if not fids:
                continue
            param = self._get_cached_param(fids, str(ov.get("projection_mode", "auto")))
            if param is None:
                continue
            pil_im = self._load_pil_cached(ov.get("image") or ov.get("image_path"))
            if pil_im is None:
                continue

            fids_arr = np.asarray(fids, dtype=np.int64)
            f_sub = faces_all[fids_arr]
            # Vectorized vertex UV lookup
            uv_lookup = np.full((len(verts), 2), -1.0, dtype=np.float32)
            for vi, (uu, vv) in param.vertex_uv.items():
                if 0 <= int(vi) < len(uv_lookup):
                    uv_lookup[int(vi), 0] = float(uu)
                    uv_lookup[int(vi), 1] = float(vv)
            tri_uvs = uv_lookup[f_sub]
            valid_tri = np.all(tri_uvs >= -0.05, axis=(1, 2))
            if not np.any(valid_tri):
                continue
            fids_v = fids_arr[valid_tri]
            f_sub_v = f_sub[valid_tri]
            tris_world = verts[f_sub_v]
            tri_nrms = fnormals[fids_v]
            tri_uvs_v = np.clip(tri_uvs[valid_tri], 0.0, 1.0)
            rgba = self._build_baked_overlay_rgba(
                pil_im,
                ov,
                aspect=param.span_u_mm / max(param.span_v_mm, 1e-4),
            )
            gl_items.append(
                {
                    "tris_world": tris_world,
                    "tri_normals": tri_nrms,
                    "tri_uvs": tri_uvs_v,
                    "rgba": rgba,
                    "alpha": 1.0,
                }
            )
        self._gl_canvas.set_live_overlays(gl_items)

    def set_live_region_overlays(self, overlays: list[dict]) -> None:
        """Register active region overlays for live 3D texture preview directly on selected faces."""
        self._live_region_overlays = [dict(o) for o in (overlays or [])]
        if self._live_region_overlays and not self._final_meshes and self._view_mode == "original_solid":
            self._view_mode = "live_artwork"
            idx = self.cb_view_mode.findData("live_artwork")
            if idx >= 0:
                self.cb_view_mode.blockSignals(True)
                self.cb_view_mode.setCurrentIndex(idx)
                self.cb_view_mode.blockSignals(False)
            if self._gl_canvas is not None:
                self._gl_canvas.set_view_mode(self._view_mode)
        self._sync_gl_live_overlays()
        self._render()

    def set_final_solid_meshes(
        self,
        meshes_by_name: dict[str, trimesh.Trimesh],
        filament_colors_rgb01: dict[str, tuple[float, float, float]] | None = None,
        *,
        optical_sim_meshes: dict[str, trimesh.Trimesh] | None = None,
        show_base_underlay: bool = False,
    ) -> None:
        """Register actual final triangulated material meshes for real solid 3D rendering (never dots)."""
        self._final_meshes = {k: m for k, m in (meshes_by_name or {}).items() if m is not None and len(m.faces) > 0}
        self._final_filament_colors = dict(filament_colors_rgb01 or {})
        self._optical_sim_meshes = {k: m for k, m in (optical_sim_meshes or {}).items() if m is not None and len(m.faces) > 0}
        self._is_post_clamp_mode = bool(self._final_meshes)

        gl_parts: list[dict] = []
        cpu_meshes: list[trimesh.Trimesh] = []
        cpu_cols_per_face: list[np.ndarray] = []

        self.cb_layer.blockSignals(True)
        self.cb_layer.clear()
        self.cb_layer.addItem("Tutti")

        for idx_p, (name, m_part) in enumerate(sorted(self._final_meshes.items())):
            self.cb_layer.addItem(name)
            rgb = self._final_filament_colors.get(name)
            if rgb is None:
                hue = (idx_p * 0.6180339887) % 1.0
                c = QColor.fromHsvF(hue, 0.72, 0.88)
                rgb = (float(c.redF()), float(c.greenF()), float(c.blueF()))
            verts = np.asarray(m_part.vertices, dtype=np.float32)
            faces = np.asarray(m_part.faces, dtype=np.uint32)
            gl_parts.append(
                {
                    "name": name,
                    "vertices": verts,
                    "faces": faces,
                    "normals": np.asarray(m_part.vertex_normals, dtype=np.float32),
                    "rgb01": rgb,
                }
            )
            # Build compact solid CPU fallback mesh (strided only if total > 24k tris)
            cpu_meshes.append(m_part)
            col_f = np.tile(np.asarray(rgb, dtype=np.float64), (len(faces), 1))
            cpu_cols_per_face.append(col_f)

        self._active_layer_filter = "Tutti"
        self.cb_layer.setCurrentIndex(0)
        self.cb_layer.blockSignals(False)

        if cpu_meshes:
            combined = trimesh.util.concatenate(cpu_meshes)
            all_cols = np.vstack(cpu_cols_per_face)
            if len(combined.faces) > 22000:
                step = max(1, len(combined.faces) // 18000)
                keep = np.arange(0, len(combined.faces), step, dtype=np.int64)
                sub_f = combined.faces[keep]
                used_v, inv_idx = np.unique(sub_f.reshape(-1), return_inverse=True)
                self._cpu_final_mesh = trimesh.Trimesh(
                    vertices=combined.vertices[used_v],
                    faces=inv_idx.reshape(-1, 3),
                    process=False,
                )
                self._cpu_final_colors = all_cols[keep]
            else:
                self._cpu_final_mesh = combined
                self._cpu_final_colors = all_cols
        else:
            self._cpu_final_mesh = None
            self._cpu_final_colors = None

        if self._gl_canvas is not None:
            self._gl_canvas.set_final_solid_meshes(gl_parts, show_base_underlay=show_base_underlay)
            self._gl_canvas.set_single_layer_filter(self._active_layer_filter)

        if self._final_meshes:
            self._view_mode = "final_materials"
            vidx = self.cb_view_mode.findData("final_materials")
            if vidx >= 0:
                self.cb_view_mode.blockSignals(True)
                self.cb_view_mode.setCurrentIndex(vidx)
                self.cb_view_mode.blockSignals(False)
            if self._gl_canvas is not None:
                self._gl_canvas.set_view_mode(self._view_mode)
        self._render()

    def clear_final_solid_meshes(self) -> None:
        """Release decoded post-clamp final material meshes and CPU fallback mesh from GUI memory."""
        self._final_meshes.clear()
        self._final_filament_colors.clear()
        self._optical_sim_meshes.clear()
        self._cpu_final_mesh = None
        self._cpu_final_colors = None
        self._is_post_clamp_mode = False
        if self._gl_canvas is not None:
            self._gl_canvas.clear_final_solid_meshes()
        self.cb_layer.blockSignals(True)
        self.cb_layer.clear()
        self.cb_layer.addItem("Tutti")
        self.cb_layer.setCurrentIndex(0)
        self._active_layer_filter = "Tutti"
        self.cb_layer.blockSignals(False)
        self._view_mode = "original_solid"
        vidx = self.cb_view_mode.findData("original_solid")
        if vidx >= 0:
            self.cb_view_mode.blockSignals(True)
            self.cb_view_mode.setCurrentIndex(vidx)
            self.cb_view_mode.blockSignals(False)
        if self._gl_canvas is not None:
            self._gl_canvas.set_view_mode(self._view_mode)
        self._render()

    def set_material_layers(
        self,
        layers: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
        protected_points: np.ndarray | None = None,
    ) -> None:
        """Register per-material point clouds (post-clamp evaluated solids) for inspection."""
        self._material_layers = layers
        self._is_post_clamp_mode = bool(layers)
        self._protected_points = (
            (np.asarray(protected_points, dtype=np.float64) - self._center)
            if protected_points is not None and len(protected_points) > 0
            else None
        )
        self.cb_layer.blockSignals(True)
        cur = self.cb_layer.currentText()
        self.cb_layer.clear()
        self.cb_layer.addItem("Tutti")
        for k in sorted(layers.keys()):
            self.cb_layer.addItem(k)
        idx = self.cb_layer.findText(cur)
        self.cb_layer.setCurrentIndex(idx if idx >= 0 else 0)
        self._active_layer_filter = self.cb_layer.currentText()
        self.cb_layer.blockSignals(False)
        self._render()

    def set_problem_cells(
        self,
        reduced_xyz: np.ndarray | list[list[float]] | None = None,
        excluded_xyz: np.ndarray | list[list[float]] | None = None,
        failed_xyz: np.ndarray | list[list[float]] | None = None,
    ) -> None:
        """Display color-coded visual map of locally depth-reduced, excluded, or failed cells on the 3D surface."""
        def _to_centered(pts) -> np.ndarray | None:
            if pts is None or len(pts) == 0:
                return None
            return np.asarray(pts, dtype=np.float64).reshape(-1, 3) - self._center

        self._problem_reduced_pts = _to_centered(reduced_xyz)
        bad_parts = [p for p in (_to_centered(excluded_xyz), _to_centered(failed_xyz)) if p is not None and len(p) > 0]
        self._problem_bad_pts = np.vstack(bad_parts) if bad_parts else None
        if self._gl_canvas is not None:
            self._gl_canvas.set_problem_markers(reduced_xyz, excluded_xyz, failed_xyz)
        self._render()

    def set_mesh_data(
        self,
        points: np.ndarray,
        colors: np.ndarray,
        normals: np.ndarray | None = None,
        split_points: np.ndarray | None = None,
        info_text: str = "",
    ) -> None:
        """Load 3D point/face samples directly from engine or trimesh."""
        pts = np.asarray(points, dtype=np.float64)
        if len(pts) > 65000:
            step = max(1, len(pts) // 65000)
            pts = pts[::step]
            cols = np.asarray(colors, dtype=np.float64)[::step]
            nrms = np.asarray(normals, dtype=np.float64)[::step] if normals is not None else None
        else:
            cols = np.asarray(colors, dtype=np.float64)
            nrms = np.asarray(normals, dtype=np.float64) if normals is not None else None

        if self._mesh is None:
            self._center = 0.5 * (pts.min(axis=0) + pts.max(axis=0))
            self._radius_mm = max(float(np.max(np.linalg.norm(pts - self._center, axis=1))), 1.0)
        self._points = pts - self._center
        self._colors = np.clip(cols, 0.0, 1.0)
        self._normals = nrms if nrms is not None else np.tile(np.array([0.0, 0.0, 1.0]), (len(pts), 1))
        self._split_points = (
            (np.asarray(split_points, dtype=np.float64) - self._center)
            if split_points is not None and len(split_points) > 0
            else None
        )
        self._info_text = info_text
        self._render()

    def set_trimesh(
        self,
        mesh,
        default_rgb: tuple[float, float, float] = (0.45, 0.62, 0.85),
        info_text: str = "",
        *,
        raycaster=None,
    ) -> None:
        """Load solid triangular mesh onto GPU OpenGL (and lightweight strided CPU fallback for >20k tris)."""
        if isinstance(mesh, trimesh.Scene):
            parts = [g for g in mesh.geometry.values() if len(g.vertices) > 0]
            mesh = trimesh.util.concatenate(parts) if parts else trimesh.Trimesh()
        if len(mesh.faces) == 0:
            self._mesh = None
            self._render_mesh = None
            self._lod_orig_face_ids = None
            self._shared_raycaster = None
            self._points = None
            self._final_meshes.clear()
            self._cpu_final_mesh = None
            self._cpu_final_colors = None
            self._info_text = "Mesh vuota"
            self._render()
            return

        self._mesh = mesh
        self._shared_raycaster = raycaster
        self._param_cache.clear()
        self._gl_tex_cache.clear()
        self._selected_faces.clear()
        self._hover_faces.clear()
        self._material_layers = {}
        self._final_meshes = {}
        self._optical_sim_meshes = {}
        self._cpu_final_mesh = None
        self._cpu_final_colors = None
        self._is_post_clamp_mode = False

        # Lightweight CPU visual LOD only for dense meshes (picking always uses exact self._mesh!)
        if len(mesh.faces) > 20000:
            step = max(1, len(mesh.faces) // 18000)
            keep_f = np.arange(0, len(mesh.faces), step, dtype=np.int64)
            sub_f = mesh.faces[keep_f]
            used_v, inv_idx = np.unique(sub_f.reshape(-1), return_inverse=True)
            self._render_mesh = trimesh.Trimesh(
                vertices=mesh.vertices[used_v],
                faces=inv_idx.reshape(-1, 3),
                process=False,
            )
            self._lod_orig_face_ids = keep_f
            self._visual_lod_active = True
        else:
            self._render_mesh = mesh
            self._lod_orig_face_ids = None
            self._visual_lod_active = False

        bmin, bmax = mesh.bounds
        self._center = 0.5 * (bmin + bmax)
        self._radius_mm = max(float(np.max(np.linalg.norm(mesh.vertices - self._center, axis=1))), 1.0)

        # Ultra-fast vertex subsample for emergency fallback (avoids costly mesh.sample on 1.6M tris)
        verts_arr = np.asarray(mesh.vertices, dtype=np.float64)
        v_step = max(1, len(verts_arr) // 16000)
        pts = verts_arr[::v_step]
        vnrms = np.asarray(mesh.vertex_normals, dtype=np.float64)[::v_step]
        cols = np.tile(np.asarray(default_rgb, dtype=np.float64), (len(pts), 1))
        ext = bmax - bmin
        lod_tag = " [GPU Full]" if self.is_gpu_rendering_active() else (" [LOD CPU]" if self._visual_lod_active else "")
        txt = info_text or f"{len(mesh.vertices):,} vtx | {len(mesh.faces):,} facce | {ext[0]:.1f}x{ext[1]:.1f}x{ext[2]:.1f} mm{lod_tag}"
        self._points = pts - self._center
        self._colors = cols
        self._normals = vnrms
        self._info_text = txt

        self.cb_layer.blockSignals(True)
        self.cb_layer.clear()
        self.cb_layer.addItem("Tutti")
        self.cb_layer.setCurrentIndex(0)
        self._active_layer_filter = "Tutti"
        self.cb_layer.blockSignals(False)

        self._view_mode = "original_solid"
        vidx = self.cb_view_mode.findData("original_solid")
        if vidx >= 0:
            self.cb_view_mode.blockSignals(True)
            self.cb_view_mode.setCurrentIndex(vidx)
            self.cb_view_mode.blockSignals(False)

        if self._gl_canvas is not None:
            self._gl_canvas.clear_final_solid_meshes()
            self._gl_canvas.set_base_mesh(
                mesh.vertices,
                mesh.faces,
                normals=mesh.vertex_normals,
                default_rgb01=default_rgb,
            )
            self._gl_canvas.set_highlight_faces([])
            self._gl_canvas.set_live_overlays([])
            self._gl_canvas.set_view_mode(self._view_mode)

        self._render()

    def _camera_params(self, w: int, h: int) -> tuple[np.ndarray, float, float, float]:
        ry, rp = np.radians(self._yaw_deg), np.radians(self._pitch_deg)
        rot_y = np.array([[np.cos(ry), 0.0, np.sin(ry)], [0.0, 1.0, 0.0], [-np.sin(ry), 0.0, np.cos(ry)]], dtype=np.float64)
        rot_p = np.array([[1.0, 0.0, 0.0], [0.0, np.cos(rp), -np.sin(rp)], [0.0, np.sin(rp), np.cos(rp)]], dtype=np.float64)
        R = rot_p @ rot_y
        max_r = max(self._radius_mm, 1.0)
        cam_d = max_r * 3.2
        scale = min(w, h) * 0.75 * cam_d / max_r * self._zoom * 0.52
        return R, cam_d, scale, max_r

    def project_world_points(self, pts_world: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Project (N, 3) world coordinates to (u_px, v_px) and valid mask matching current camera."""
        w = max(self._canvas_host.width(), 440)
        h = max(self._canvas_host.height(), 380)
        R, cam_d, scale, _ = self._camera_params(w, h)
        p_cam = (np.asarray(pts_world, dtype=np.float64) - self._center[None, :]) @ R.T
        z_depth = cam_d - p_cam[:, 2]
        valid = z_depth > 1.0
        safe_z = np.maximum(z_depth, 1.0)
        u = (p_cam[:, 0] / safe_z) * scale + 0.5 * w + self._pan_x
        v = (-p_cam[:, 1] / safe_z) * scale + 0.5 * h + self._pan_y
        return np.column_stack([u, v]), valid

    def pixel_to_world_ray(self, px: float, py: float) -> tuple[np.ndarray, np.ndarray]:
        """Convert canvas pixel coordinates (px, py) to exact perspective camera ray (origin, dir) in world mm."""
        w = max(self._canvas_host.width(), 440)
        h = max(self._canvas_host.height(), 380)
        R, cam_d, scale, _ = self._camera_params(w, h)
        dx_cam = (float(px) - 0.5 * w - self._pan_x) / max(scale, 1e-8)
        dy_cam = -(float(py) - 0.5 * h - self._pan_y) / max(scale, 1e-8)
        dir_cam = np.array([dx_cam, dy_cam, -1.0], dtype=np.float64)
        dir_cam /= max(float(np.linalg.norm(dir_cam)), 1e-12)
        origin_cam = np.array([0.0, 0.0, cam_d], dtype=np.float64)
        origin_world = self._center + (origin_cam @ R)
        dir_world = dir_cam @ R
        dir_world /= max(float(np.linalg.norm(dir_world)), 1e-12)
        return origin_world, dir_world

    def _get_cached_param(self, face_ids: list[int], projection_mode: str) -> RegionParameterization | None:
        if self._mesh is None or not face_ids:
            return None
        key = (tuple(sorted(int(f) for f in face_ids)), str(projection_mode or "auto"))
        if key not in self._param_cache:
            try:
                self._param_cache[key] = compute_region_parameterization(self._mesh, list(key[0]), projection_mode=key[1])
            except Exception:
                return None
        return self._param_cache[key]

    def _load_pil_cached(self, image_or_path) -> Image.Image | None:
        if isinstance(image_or_path, Image.Image):
            return image_or_path
        p_str = str(image_or_path or "").strip()
        if not p_str:
            return None
        if p_str not in self._pil_image_cache:
            from desktop.runtime_paths import resolve_resource_path
            rp = resolve_resource_path(p_str)
            if not rp.is_file():
                return None
            self._pil_image_cache[p_str] = Image.open(rp).convert("RGB")
        return self._pil_image_cache[p_str]

    def _active_cloud(self) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
        if self._active_layer_filter != "Tutti" and self._active_layer_filter in self._material_layers:
            p, c, n = self._material_layers[self._active_layer_filter]
            return p - self._center, c, n
        return self._points, self._colors, self._normals

    def _render_solid_mesh(self, w: int, h: int, *, render_final_solids: bool = False) -> QPixmap | None:
        """Render solid triangular mesh (base CAD or final colored material parts) via CPU QPainter fallback."""
        if render_final_solids and self._cpu_final_mesh is not None and len(self._cpu_final_mesh.faces) > 0:
            mesh = self._cpu_final_mesh
            final_face_cols = self._cpu_final_colors
        else:
            mesh = self._render_mesh
            final_face_cols = None
        if mesh is None or len(mesh.faces) == 0:
            return None
        R, cam_d, scale, _ = self._camera_params(w, h)
        verts_c = mesh.vertices - self._center[None, :]
        if self._clip_fraction < 0.999:
            zmin, zmax = float(verts_c[:, 2].min()), float(verts_c[:, 2].max())
            zcut = zmin + self._clip_fraction * (zmax - zmin + 1e-6)
            tri_z = verts_c[mesh.faces, 2].max(axis=1)
            keep_mask = tri_z <= zcut
        else:
            keep_mask = np.ones(len(mesh.faces), dtype=bool)

        p_cam = verts_c @ R.T
        n_cam = mesh.face_normals @ R.T
        n_cam /= np.maximum(np.linalg.norm(n_cam, axis=1, keepdims=True), 1e-8)
        z_depth = np.maximum(cam_d - p_cam[:, 2], 1.0)
        u = (p_cam[:, 0] / z_depth) * scale + 0.5 * w + self._pan_x
        v = (-p_cam[:, 1] / z_depth) * scale + 0.5 * h + self._pan_y

        faces_all = mesh.faces
        tri_u = u[faces_all]
        tri_v = v[faces_all]
        tri_d = z_depth[faces_all].mean(axis=1)

        # Back-face culling in screen space (signed 2D area < 0 for CCW front-facing triangles in Y-down screen coords)
        area2 = (tri_u[:, 1] - tri_u[:, 0]) * (tri_v[:, 2] - tri_v[:, 0]) - (tri_v[:, 1] - tri_v[:, 0]) * (tri_u[:, 2] - tri_u[:, 0])
        in_screen = (
            (tri_u.max(axis=1) >= 0) & (tri_u.min(axis=1) < w)
            & (tri_v.max(axis=1) >= 0) & (tri_v.min(axis=1) < h)
        )
        vis_ids = np.where(keep_mask & (area2 < -1e-4) & in_screen)[0]
        if len(vis_ids) == 0:
            pix = QPixmap(w, h)
            pix.fill(QColor(20, 23, 31))
            return pix

        order = vis_ids[np.argsort(-tri_d[vis_ids])]
        l_key = np.array([0.45, 0.55, 0.70])
        l_key /= np.linalg.norm(l_key)
        diff_all = np.clip(np.abs(np.sum(n_cam * l_key, axis=1)), 0.0, 1.0)
        shade_f = 0.34 + 0.66 * diff_all

        # Prepare per-face region membership, UV & distortion maps (maps LOD faces via _lod_orig_face_ids)
        face_to_region: dict[int, tuple[dict, RegionParameterization, Image.Image | None]] = {}
        distort_map: dict[int, float] = {}
        undecor_set: set[int] = set()
        if self._live_region_overlays:
            for ov in self._live_region_overlays:
                fids = [int(f) for f in (ov.get("face_ids") or [])]
                if not fids:
                    continue
                param = self._get_cached_param(fids, str(ov.get("projection_mode", "auto")))
                if param is None:
                    continue
                pil_im = self._load_pil_cached(ov.get("image") or ov.get("image_path"))
                for fid_orig in fids:
                    face_to_region[fid_orig] = (ov, param, pil_im)
                distort_map.update(param.distortion_per_face)
                undecor_set.update(param.undecoratable_face_ids)

        # Base solid triangle painting via QPainter (fast C++ rasterizer)
        pix = QPixmap(w, h)
        pix.fill(QColor(20, 23, 31))
        painter = QPainter(pix)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)

        pen_wire = QPen(QColor(34, 211, 238, 120), 1)
        pen_solid = QPen(Qt.PenStyle.NoPen)
        lod_map = self._lod_orig_face_ids

        for fid in order.tolist():
            s = float(shade_f[fid])
            if final_face_cols is not None:
                base_c = final_face_cols[fid]
            else:
                orig_fid = int(lod_map[fid]) if lod_map is not None else int(fid)
                is_hover = orig_fid in self._hover_faces
                is_sel = orig_fid in self._selected_faces
                reg_info = face_to_region.get(orig_fid)

                if self._show_distortion and orig_fid in distort_map:
                    d_val = distort_map[orig_fid]
                    if orig_fid in undecor_set:
                        base_c = np.array([0.92, 0.22, 0.22])
                    else:
                        base_c = np.array([0.2 + 0.75 * d_val, 0.78 * (1.0 - 0.6 * d_val), 0.35 * (1.0 - d_val)])
                elif is_hover:
                    base_c = np.array([0.98, 0.80, 0.20])
                elif is_sel and reg_info is None:
                    base_c = np.array([0.16, 0.78, 0.92])
                elif reg_info is not None:
                    base_c = np.array([0.52, 0.56, 0.64])
                else:
                    base_c = np.array([0.45, 0.60, 0.82])

            rgb = np.clip(np.round(base_c * s * 255.0), 0, 255).astype(int)
            painter.setBrush(QBrush(QColor(int(rgb[0]), int(rgb[1]), int(rgb[2]))))
            if self._wireframe:
                painter.setPen(pen_wire)
            else:
                painter.setPen(QPen(QColor(int(rgb[0]), int(rgb[1]), int(rgb[2])), 1) if len(order) < 4000 else pen_solid)

            poly = QPolygonF([
                QPointF(float(tri_u[fid, 0]), float(tri_v[fid, 0])),
                QPointF(float(tri_u[fid, 1]), float(tri_v[fid, 1])),
                QPointF(float(tri_u[fid, 2]), float(tri_v[fid, 2])),
            ])
            painter.drawPolygon(poly)
        painter.end()

        # Live per-pixel barycentric UV texture compositing over visible textured region triangles
        if final_face_cols is None and face_to_region and not self._show_distortion and self._view_mode in {"live_artwork", "original_solid", "optical_sim"}:
            qimg = pix.toImage().convertToFormat(QImage.Format.Format_RGB888)
            bpl = qimg.bytesPerLine()
            ptr = qimg.bits()
            buf = np.frombuffer(ptr, dtype=np.uint8).reshape((h, bpl))
            img_arr = buf[:, : w * 3].reshape((h, w, 3)).copy()
            orig_faces_all = np.asarray(self._mesh.faces, dtype=np.int64) if self._mesh is not None else faces_all

            # Group visible textured triangles by region identity to vectorize artwork lookup cleanly
            by_region: dict[int, tuple[dict, RegionParameterization, Image.Image, list[tuple[int, int]]]] = {}
            for fid in order.tolist():
                orig_fid = int(lod_map[fid]) if lod_map is not None else int(fid)
                reg_info = face_to_region.get(orig_fid)
                if reg_info is None:
                    continue
                ov, param, pil_im = reg_info
                if pil_im is None:
                    continue
                key_r = id(ov)
                if key_r not in by_region:
                    by_region[key_r] = (ov, param, pil_im, [])
                by_region[key_r][3].append((fid, orig_fid))

            for ov, param, pil_im, fids_r in by_region.values():
                pix_ys: list[np.ndarray] = []
                pix_xs: list[np.ndarray] = []
                pix_uv: list[np.ndarray] = []
                pix_sh: list[np.ndarray] = []
                pix_sel: list[np.ndarray] = []

                for fid, orig_fid in fids_r:
                    v0_i, v1_i, v2_i = (
                        int(orig_faces_all[orig_fid, 0]),
                        int(orig_faces_all[orig_fid, 1]),
                        int(orig_faces_all[orig_fid, 2]),
                    )
                    uv0 = param.vertex_uv.get(v0_i)
                    uv1 = param.vertex_uv.get(v1_i)
                    uv2 = param.vertex_uv.get(v2_i)
                    if uv0 is None or uv1 is None or uv2 is None:
                        continue
                    x0, y0 = float(tri_u[fid, 0]), float(tri_v[fid, 0])
                    x1, y1 = float(tri_u[fid, 1]), float(tri_v[fid, 1])
                    x2, y2 = float(tri_u[fid, 2]), float(tri_v[fid, 2])
                    denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
                    if abs(denom) < 1e-4:
                        continue
                    bx0 = max(0, int(np.floor(min(x0, x1, x2))))
                    bx1 = min(w - 1, int(np.ceil(max(x0, x1, x2))))
                    by0 = max(0, int(np.floor(min(y0, y1, y2))))
                    by1 = min(h - 1, int(np.ceil(max(y0, y1, y2))))
                    if bx1 < bx0 or by1 < by0:
                        continue
                    xs_box = np.arange(bx0, bx1 + 1, dtype=np.float64) + 0.5
                    ys_box = np.arange(by0, by1 + 1, dtype=np.float64) + 0.5
                    px_g, py_g = np.meshgrid(xs_box, ys_box)
                    w0 = ((y1 - y2) * (px_g - x2) + (x2 - x1) * (py_g - y2)) / denom
                    w1 = ((y2 - y0) * (px_g - x2) + (x0 - x2) * (py_g - y2)) / denom
                    w2 = 1.0 - w0 - w1
                    inside = (w0 >= -1e-3) & (w1 >= -1e-3) & (w2 >= -1e-3)
                    if not np.any(inside):
                        continue
                    iw0, iw1, iw2 = w0[inside], w1[inside], w2[inside]
                    u_px = iw0 * uv0[0] + iw1 * uv1[0] + iw2 * uv2[0]
                    v_px = iw0 * uv0[1] + iw1 * uv1[1] + iw2 * uv2[1]
                    yy, xx = np.nonzero(inside)
                    pix_ys.append(by0 + yy)
                    pix_xs.append(bx0 + xx)
                    pix_uv.append(np.column_stack([u_px, v_px]))
                    pix_sh.append(np.full(len(iw0), float(shade_f[fid]), dtype=np.float64))
                    pix_sel.append(np.full(len(iw0), orig_fid in self._selected_faces, dtype=bool))

                if not pix_uv:
                    continue
                ys_all = np.concatenate(pix_ys)
                xs_all = np.concatenate(pix_xs)
                uv_all = np.vstack(pix_uv)
                sh_all = np.concatenate(pix_sh)
                sel_all = np.concatenate(pix_sel)

                off = ov.get("image_offset_xy") if ov.get("image_offset_xy") is not None else (ov.get("offset_xy") or [0.0, 0.0])
                crop = ov.get("image_crop_uv") if ov.get("image_crop_uv") is not None else (ov.get("crop_uv") or [0.0, 0.0, 1.0, 1.0])
                sc = float(ov.get("image_scale") if ov.get("image_scale") is not None else ov.get("scale", 1.0))
                rot = float(ov.get("image_rotation_deg") if ov.get("image_rotation_deg") is not None else ov.get("rotation_deg", 0.0))
                fmode = str(ov.get("image_fit_mode") or ov.get("fit_mode") or "contain")
                tex_rgb, in_art = sample_artwork_for_uv(
                    pil_im,
                    uv_all,
                    region_aspect=param.span_u_mm / max(param.span_v_mm, 1e-4),
                    offset_xy=(float(off[0]), float(off[1])),
                    scale=sc,
                    rotation_deg=rot,
                    fit_mode=fmode,
                    crop_uv=(float(crop[0]), float(crop[1]), float(crop[2]), float(crop[3])),
                    background_rgb=(0.18, 0.22, 0.28),
                )
                shaded_tex = np.clip(tex_rgb * sh_all[:, None], 0.0, 1.0)
                # Subtle cyan edge tint if currently active region outside artwork bounds
                tint_mask = (~in_art) & sel_all
                if np.any(tint_mask):
                    shaded_tex[tint_mask] = 0.72 * shaded_tex[tint_mask] + 0.28 * np.array([0.13, 0.83, 0.93])
                img_arr[ys_all, xs_all] = np.clip(np.round(shaded_tex * 255.0), 0, 255).astype(np.uint8)

            qout = QImage(img_arr.data, w, h, w * 3, QImage.Format.Format_RGB888).copy()
            pix = QPixmap.fromImage(qout)

        return pix

    def _hud_mode_label(self) -> str:
        labels = {
            "original_solid": "VISTA SOLIDA CAD",
            "live_artwork": "ANTEPRIMA GRAFICA LIVE",
            "optical_sim": "SIMULAZIONE OTTICA",
            "final_materials": "MATERIALI FINALI (Solidi)",
        }
        base = labels.get(self._view_mode, "VISTA 3D")
        backend = (
            f"GPU: {self.gpu_renderer_name() or 'OpenGL 3.3'}"
            if self.is_gpu_rendering_active()
            else ("CPU LOD" if self._visual_lod_active else "CPU Fallback")
        )
        wire_tag = " [WIRE]" if self._wireframe else ""
        layer_tag = f" [Layer: {self._active_layer_filter}]" if self._active_layer_filter != "Tutti" else ""
        sel_tag = f" | Facce sel: {len(self._selected_faces):,}" if self._selected_faces else ""
        return f"[{backend} | {base}]{wire_tag}{layer_tag} {self._info_text}{sel_tag}"

    def _render(self) -> None:
        w = max(self._canvas_host.width(), 440)
        h = max(self._canvas_host.height(), 380)
        self._lbl_hud.setText(self._hud_mode_label())

        use_gpu_view = bool(
            self._gl_canvas is not None
            and not self._gl_canvas.gl_error_reason
            and not self._show_uv_mode
            and not self._show_distortion
            and len(self._lasso_points_px) < 2
            and (self._mesh is not None or bool(self._final_meshes))
        )
        if use_gpu_view and self._gl_canvas is not None:
            self._canvas_stack.setCurrentWidget(self._gl_canvas)
            self._canvas = self._gl_canvas
            self._gl_canvas.set_camera(
                center=self._center,
                radius=self._radius_mm,
                yaw_deg=self._yaw_deg,
                pitch_deg=self._pitch_deg,
                zoom=self._zoom,
                pan_x=self._pan_x,
                pan_y=self._pan_y,
            )
            self._gl_canvas.set_wireframe(self._wireframe)
            self._gl_canvas.set_z_clip_fraction(self._clip_fraction)
            self._gl_canvas.set_single_layer_filter(self._active_layer_filter)
            self._gl_canvas.set_view_mode(self._view_mode)
            self._gl_canvas.set_highlight_faces(
                sorted(self._selected_faces),
                hover_face_ids=sorted(self._hover_faces),
            )
            self._gl_canvas.update()
            return

        self._canvas_stack.setCurrentWidget(self._cpu_canvas)
        self._canvas = self._cpu_canvas
        arr = np.zeros((h, w, 3), dtype=np.uint8)
        arr[..., 0], arr[..., 1], arr[..., 2] = 20, 23, 31

        if self._show_uv_mode and self._uv_srgb is not None:
            uv_u8 = np.round(np.flipud(np.clip(self._uv_srgb, 0.0, 1.0)) * 255.0).astype(np.uint8)
            uh, uw, _ = uv_u8.shape
            qimg_uv = QImage(uv_u8.data, uw, uh, uw * 3, QImage.Format.Format_RGB888).copy()
            pix_uv = QPixmap.fromImage(qimg_uv).scaled(
                w - 20, h - 20, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
            )
            canvas_pix = QPixmap(w, h)
            canvas_pix.fill(Qt.GlobalColor.transparent)
            painter = QPainter(canvas_pix)
            painter.fillRect(0, 0, w, h, Qt.GlobalColor.black)
            ox = (w - pix_uv.width()) // 2
            oy = (h - pix_uv.height()) // 2
            self._uv_draw_rect_px = (ox, oy, pix_uv.width(), pix_uv.height())
            painter.drawPixmap(ox, oy, pix_uv)

            pen_roi = QPen(QColor(34, 211, 238), 2)
            painter.setPen(pen_roi)
            for reg in self._roi_regions:
                if not reg.get("enabled", True):
                    continue
                pts = reg.get("points") or []
                shape = str(reg.get("shape", "")).lower()
                if shape == "rect" and len(pts) == 2:
                    (u0, v0), (u1, v1) = pts
                    x0 = ox + int(round(u0 * pix_uv.width()))
                    x1 = ox + int(round(u1 * pix_uv.width()))
                    y0 = oy + int(round((1.0 - v1) * pix_uv.height()))
                    y1 = oy + int(round((1.0 - v0) * pix_uv.height()))
                    painter.drawRect(x0, y0, max(2, x1 - x0), max(2, y1 - y0))
                    painter.drawText(x0 + 4, max(y0 + 14, oy + 14), str(reg.get("name", "ROI")))
                elif shape == "polygon" and len(pts) >= 3:
                    poly = QPolygonF([
                        QPointF(ox + float(u) * pix_uv.width(), oy + (1.0 - float(v)) * pix_uv.height())
                        for u, v in pts
                    ])
                    painter.drawPolygon(poly)
                    painter.drawText(int(poly[0].x()) + 4, int(poly[0].y()) + 14, str(reg.get("name", "ROI")))

            if self._roi_drag_start is not None and self._roi_drag_cur is not None:
                painter.setPen(QPen(QColor(250, 204, 21), 2, Qt.PenStyle.DashLine))
                rx0 = int(min(self._roi_drag_start.x(), self._roi_drag_cur.x()))
                ry0 = int(min(self._roi_drag_start.y(), self._roi_drag_cur.y()))
                rw = int(abs(self._roi_drag_cur.x() - self._roi_drag_start.x()))
                rh = int(abs(self._roi_drag_cur.y() - self._roi_drag_start.y()))
                painter.drawRect(rx0, ry0, rw, rh)

            painter.setPen(Qt.GlobalColor.cyan)
            painter.drawText(14, 22, f"Vista 2D UV Simulazione Ottica | {self._info_text}")
            painter.end()
            self._canvas.setPixmap(canvas_pix)
            return

        # Use solid triangle renderer when displaying CAD mesh / live textures / selection tools
        render_final_cpu = (
            self._cpu_final_mesh is not None
            and len(self._cpu_final_mesh.faces) > 0
            and self._view_mode in {"final_materials", "optical_sim"}
            and self._active_layer_filter == "Tutti"
        )
        use_solid_mesh = (
            render_final_cpu
            or (
                self._render_mesh is not None
                and len(self._render_mesh.faces) > 0
                and not self._is_post_clamp_mode
                and self._active_layer_filter == "Tutti"
            )
        )
        if use_solid_mesh:
            pix = self._render_solid_mesh(w, h, render_final_solids=render_final_cpu) or QPixmap(w, h)
        elif self._active_layer_filter in self._final_meshes:
            m_layer = self._final_meshes[self._active_layer_filter]
            rgb_l = self._final_filament_colors.get(self._active_layer_filter, (0.72, 0.78, 0.88))
            old_mesh, old_cols = self._cpu_final_mesh, self._cpu_final_colors
            if len(m_layer.faces) > 18000:
                step_l = max(1, len(m_layer.faces) // 16000)
                kf = np.arange(0, len(m_layer.faces), step_l, dtype=np.int64)
                sf = m_layer.faces[kf]
                uv, inv = np.unique(sf.reshape(-1), return_inverse=True)
                self._cpu_final_mesh = trimesh.Trimesh(vertices=m_layer.vertices[uv], faces=inv.reshape(-1, 3), process=False)
            else:
                self._cpu_final_mesh = m_layer
            self._cpu_final_colors = np.tile(np.asarray(rgb_l, dtype=np.float64), (len(self._cpu_final_mesh.faces), 1))
            pix = self._render_solid_mesh(w, h, render_final_solids=True) or QPixmap(w, h)
            self._cpu_final_mesh, self._cpu_final_colors = old_mesh, old_cols
        else:
            pts, cols, nrms = self._active_cloud()
            if pts is not None and len(pts) > 0 and cols is not None and nrms is not None:
                if self._clip_fraction < 0.999 and len(pts) > 0:
                    zmin, zmax = float(pts[:, 2].min()), float(pts[:, 2].max())
                    zcut = zmin + self._clip_fraction * (zmax - zmin + 1e-6)
                    cmask = pts[:, 2] <= zcut
                    pts, cols, nrms = pts[cmask], cols[cmask], nrms[cmask]

            if pts is not None and len(pts) > 0 and cols is not None and nrms is not None:
                R, cam_d, scale, _ = self._camera_params(w, h)
                p_cam = pts @ R.T
                n_cam = nrms @ R.T
                n_cam /= np.maximum(np.linalg.norm(n_cam, axis=1, keepdims=True), 1e-8)

                l_key = np.array([0.45, 0.55, 0.70])
                l_key /= np.linalg.norm(l_key)
                diff = np.clip(np.abs(np.sum(n_cam * l_key, axis=1)), 0.0, 1.0)
                shaded = np.clip(cols * (0.30 + 0.70 * diff)[:, None], 0.0, 1.0)
                if self._wireframe:
                    shaded = np.clip(0.25 + 0.75 * np.column_stack([diff * 0.4, diff * 0.95, diff]), 0.0, 1.0)

                z_depth = np.maximum(cam_d - p_cam[:, 2], 1.0)
                u = np.round((p_cam[:, 0] / z_depth) * scale + 0.5 * w + self._pan_x).astype(np.int32)
                v = np.round((-p_cam[:, 1] / z_depth) * scale + 0.5 * h + self._pan_y).astype(np.int32)

                zbuf = np.full((h, w), np.inf, dtype=np.float64)
                cols_u8 = np.round(shaded * 255.0).astype(np.uint8)
                valid_uv = (u >= 1) & (u < w - 1) & (v >= 1) & (v < h - 1)
                u_v, v_v, d_v, c_v = u[valid_uv], v[valid_uv], z_depth[valid_uv], cols_u8[valid_uv]

                order = np.argsort(-d_v)
                u_v, v_v, d_v, c_v = u_v[order], v_v[order], d_v[order], c_v[order]
                offsets = ((0, 0),) if self._wireframe else ((-1, 0), (1, 0), (0, -1), (0, 1), (0, 0))
                for dx, dy in offsets:
                    uu = u_v + dx
                    vv = v_v + dy
                    m = d_v < zbuf[vv, uu]
                    zbuf[vv[m], uu[m]] = d_v[m]
                    arr[vv[m], uu[m]] = c_v[m]

                def _overlay(ov_pts: np.ndarray | None, rgb: tuple[int, int, int]) -> None:
                    if ov_pts is None or len(ov_pts) == 0:
                        return
                    op_cam = ov_pts @ R.T
                    oz = np.maximum(cam_d - op_cam[:, 2], 1.0)
                    ou = np.round((op_cam[:, 0] / oz) * scale + 0.5 * w + self._pan_x).astype(np.int32)
                    ov = np.round((-op_cam[:, 1] / oz) * scale + 0.5 * h + self._pan_y).astype(np.int32)
                    om = (ou >= 1) & (ou < w - 1) & (ov >= 1) & (ov < h - 1)
                    for dx in (-1, 0, 1):
                        for dy in (-1, 0, 1):
                            arr[ov[om] + dy, ou[om] + dx] = rgb

                if self._show_protected:
                    _overlay(self._protected_points, (244, 158, 11))
                if self._show_split_overlay:
                    _overlay(self._split_points, (0, 230, 255))
                if self._show_problem_cells:
                    _overlay(getattr(self, "_problem_reduced_pts", None), (250, 194, 35))
                    _overlay(getattr(self, "_problem_bad_pts", None), (245, 56, 56))

            qimg = QImage(arr.data, w, h, w * 3, QImage.Format.Format_RGB888).copy()
            pix = QPixmap.fromImage(qimg)

        painter = QPainter(pix)
        # Draw active 2D lasso polygon if dragging
        if len(self._lasso_points_px) >= 2:
            painter.setPen(QPen(QColor(250, 204, 21), 2, Qt.PenStyle.DashLine))
            poly_l = QPolygonF([QPointF(px, py) for px, py in self._lasso_points_px])
            painter.drawPolyline(poly_l)

        painter.setPen(QColor(226, 232, 240))
        painter.drawText(14, 22, f"{self._hud_mode_label()}")
        painter.end()
        self._cpu_canvas.setPixmap(pix)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._render()

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:  # noqa: N802
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:  # noqa: N802
        for url in event.mimeData().urls():
            lp = url.toLocalFile()
            if lp:
                self.file_dropped.emit(lp)

    def _canvas_xy(self, event: QMouseEvent) -> tuple[float, float]:
        pt = self._canvas_host.mapFrom(self, event.position().toPoint())
        return float(pt.x()), float(pt.y())

    def set_interaction_locked(self, locked: bool) -> None:
        """Disable mesh-picking/brush interactions that invoke CPU raycasting while a worker is busy."""
        is_locked = bool(locked)
        if is_locked == self._interaction_locked:
            return
        self._interaction_locked = is_locked
        if is_locked:
            had_hover = bool(self._hover_faces)
            self._hover_faces.clear()
            self._lasso_points_px.clear()
            if had_hover:
                self._render()

    def _pick_face_fast(self, px: float, py: float, *, allow_cpu_fallback: bool = True) -> int | None:
        if self._mesh is None:
            return None
        if (
            self._gl_canvas is not None
            and not self._gl_canvas.gl_error_reason
            and not self._show_uv_mode
        ):
            try:
                fid = self._gl_canvas.pick_face_at_pixel(int(round(px)), int(round(py)))
                # When OpenGL picking succeeds and returns None (empty canvas/background), do NOT fall back to CPU rtree.
                if fid is None:
                    return None
                if 0 <= int(fid) < len(self._mesh.faces):
                    return int(fid)
                return None
            except Exception:
                pass
        if not allow_cpu_fallback:
            return None
        orig_w, dir_w = self.pixel_to_world_ray(px, py)
        fid, _ = pick_visible_face(self._mesh, orig_w, dir_w)
        return int(fid) if fid is not None else None

    def release_gpu_resources(self) -> None:
        if self._gl_canvas is not None:
            self._gl_canvas.release_gpu_resources()

    def _apply_brush_at(self, px: float, py: float, *, mode: str) -> None:
        if self._mesh is None or self._interaction_locked:
            return
        orig_w, dir_w = self.pixel_to_world_ray(px, py)
        updated = brush_select_faces(
            self._mesh,
            orig_w,
            dir_w,
            float(self.sp_brush_radius.value()),
            sorted(self._selected_faces),
            mode=mode,
        )
        if set(updated) != self._selected_faces:
            self._selected_faces = set(updated)
            self.region_faces_picked.emit(updated, "replace")
            self._render()

    def _apply_click_pick(self, px: float, py: float, *, modifiers: Qt.KeyboardModifier) -> None:
        if self._mesh is None or self._interaction_locked:
            return
        fid = self._pick_face_fast(px, py)
        if fid is None:
            return
        if self._tool_mode == "triangle":
            picked = [int(fid)]
        elif self._tool_mode == "body":
            picked = select_connected_body(self._mesh, int(fid))
        else:  # "patch"
            picked = grow_contiguous_patch(
                self._mesh,
                int(fid),
                angle_threshold_deg=float(self.sp_patch_angle.value()),
            )
        if modifiers & Qt.KeyboardModifier.ControlModifier:
            op = "remove"
            self._selected_faces -= set(picked)
        elif modifiers & Qt.KeyboardModifier.ShiftModifier:
            op = "add"
            self._selected_faces |= set(picked)
        else:
            op = "replace"
            self._selected_faces = set(picked)
        self._hover_faces.clear()
        self.region_faces_picked.emit(sorted(self._selected_faces), op)
        self._render()

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        self._last_pos = event.position()
        self._mouse_btn = event.button()
        if self._draw_roi_mode and self._show_uv_mode and self._mouse_btn == Qt.MouseButton.LeftButton:
            pos_canvas = self._canvas.mapFrom(self, event.position().toPoint())
            self._roi_drag_start = pos_canvas
            self._roi_drag_cur = pos_canvas
            self._render()
            return

        if (
            self._mouse_btn == Qt.MouseButton.LeftButton
            and not self._show_uv_mode
            and self._mesh is not None
            and not self._interaction_locked
        ):
            px, py = self._canvas_xy(event)
            if self._tool_mode in {"patch", "triangle", "body"}:
                self._apply_click_pick(px, py, modifiers=event.modifiers())
            elif self._tool_mode == "brush_add":
                self._apply_brush_at(px, py, mode="add")
            elif self._tool_mode == "brush_remove":
                self._apply_brush_at(px, py, mode="remove")
            elif self._tool_mode in {"lasso_add", "lasso_remove"}:
                self._lasso_points_px = [(px, py)]
                self._render()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if self._draw_roi_mode and self._show_uv_mode and self._roi_drag_start is not None and self._roi_drag_cur is not None:
            ox, oy, pw, ph = self._uv_draw_rect_px
            if pw > 10 and ph > 10:
                u_a = float(np.clip((self._roi_drag_start.x() - ox) / pw, 0.0, 1.0))
                u_b = float(np.clip((self._roi_drag_cur.x() - ox) / pw, 0.0, 1.0))
                v_a = float(np.clip(1.0 - (self._roi_drag_start.y() - oy) / ph, 0.0, 1.0))
                v_b = float(np.clip(1.0 - (self._roi_drag_cur.y() - oy) / ph, 0.0, 1.0))
                u0, u1 = min(u_a, u_b), max(u_a, u_b)
                v0, v1 = min(v_a, v_b), max(v_a, v_b)
                if (u1 - u0) >= 0.02 and (v1 - v0) >= 0.02:
                    self._roi_regions.append({
                        "name": f"ROI_{len(self._roi_regions) + 1}",
                        "shape": "rect",
                        "points": [[round(u0, 4), round(v0, 4)], [round(u1, 4), round(v1, 4)]],
                        "priority_weight": 1.0,
                        "enabled": True,
                        "coord_space": "uv_grid",
                    })
                    self.roi_regions_changed.emit([dict(r) for r in self._roi_regions])
            self._roi_drag_start = None
            self._roi_drag_cur = None
            self._render()

        if len(self._lasso_points_px) >= 3 and self._mesh is not None and self._tool_mode in {"lasso_add", "lasso_remove"}:
            w = max(self._canvas_host.width(), 440)
            h = max(self._canvas_host.height(), 380)
            R, cam_d, _, _ = self._camera_params(w, h)
            cam_origin = self._center + (np.array([0.0, 0.0, cam_d], dtype=np.float64) @ R)
            op = "remove" if self._tool_mode == "lasso_remove" else "add"
            updated = lasso_select_faces(
                self._mesh,
                np.asarray(self._lasso_points_px, dtype=np.float64),
                self.project_world_points,
                cam_origin,
                sorted(self._selected_faces),
                mode=op,
            )
            self._lasso_points_px = []
            self._selected_faces = set(updated)
            self.region_faces_picked.emit(updated, "replace")
            self._render()
        else:
            self._lasso_points_px = []

        self._last_pos = None
        self._mouse_btn = None

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if self._draw_roi_mode and self._show_uv_mode and self._roi_drag_start is not None:
            self._roi_drag_cur = self._canvas.mapFrom(self, event.position().toPoint())
            self._render()
            return

        # Hover highlight before click confirmation for direct face picking tools
        if (
            self._last_pos is None
            and not self._interaction_locked
            and not self._show_uv_mode
            and self._mesh is not None
            and self._tool_mode in {"patch", "triangle", "body"}
            and not self._is_post_clamp_mode
            and (len(self._mesh.faces) <= 20000 or self.is_gpu_rendering_active())
        ):
            px, py = self._canvas_xy(event)
            fid = self._pick_face_fast(px, py, allow_cpu_fallback=(len(self._mesh.faces) <= 20000))
            new_hover: set[int] = set()
            if fid is not None:
                if len(self._mesh.faces) > 20000 or self._tool_mode == "triangle":
                    # Single hovered face highlight on dense meshes keeps mouse tracking 60 FPS
                    new_hover = {int(fid)}
                elif self._tool_mode == "body":
                    new_hover = set(select_connected_body(self._mesh, int(fid)))
                else:
                    new_hover = set(grow_contiguous_patch(self._mesh, int(fid), angle_threshold_deg=float(self.sp_patch_angle.value())))
            if new_hover != self._hover_faces:
                self._hover_faces = new_hover
                self._render()
            return

        if self._last_pos is None:
            return
        delta = event.position() - self._last_pos
        self._last_pos = event.position()
        shift_held = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)

        if self._mouse_btn == Qt.MouseButton.LeftButton and not self._show_uv_mode and not self._interaction_locked:
            px, py = self._canvas_xy(event)
            if self._tool_mode == "brush_add":
                self._apply_brush_at(px, py, mode="add")
                return
            if self._tool_mode == "brush_remove":
                self._apply_brush_at(px, py, mode="remove")
                return
            if self._tool_mode in {"lasso_add", "lasso_remove"}:
                self._lasso_points_px.append((px, py))
                self._render()
                return

        if (self._drag_artwork_mode or shift_held) and self._mouse_btn == Qt.MouseButton.LeftButton:
            self._img_off_x = float(np.clip(self._img_off_x + float(delta.x()) / 250.0, -1.0, 1.0))
            self._img_off_y = float(np.clip(self._img_off_y - float(delta.y()) / 250.0, -1.0, 1.0))
            self.image_transform_changed.emit(self._img_off_x, self._img_off_y, self._img_rot_deg)
            return
        if (self._drag_artwork_mode or shift_held) and self._mouse_btn == Qt.MouseButton.RightButton:
            self._img_rot_deg = float((self._img_rot_deg + float(delta.x()) * 0.4) % 360.0)
            self.image_transform_changed.emit(self._img_off_x, self._img_off_y, self._img_rot_deg)
            return
        if self._mouse_btn == Qt.MouseButton.LeftButton and self._tool_mode == "orbit":
            self._yaw_deg += float(delta.x()) * 0.45
            self._pitch_deg = float(np.clip(self._pitch_deg + float(delta.y()) * 0.45, -88.0, 88.0))
            self._render()
        elif self._mouse_btn in (Qt.MouseButton.RightButton, Qt.MouseButton.MiddleButton):
            self._pan_x += float(delta.x())
            self._pan_y += float(delta.y())
            self._render()

    def wheelEvent(self, event: QWheelEvent) -> None:  # noqa: N802
        dy = event.angleDelta().y()
        if dy > 0:
            self._zoom = min(4.5, self._zoom * 1.12)
        elif dy < 0:
            self._zoom = max(0.25, self._zoom / 1.12)
        self._render()
