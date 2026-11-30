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
    QVBoxLayout,
    QWidget,
)
import trimesh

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
        self.setMinimumSize(460, 420)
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
        self._wireframe: bool = False
        self._show_uv_mode: bool = False
        self._show_distortion: bool = False
        self._clip_fraction: float = 1.0
        self._drag_artwork_mode: bool = False
        self._draw_roi_mode: bool = False
        self._tool_mode: str = "orbit"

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
        self._visual_lod_active: bool = False
        self._center: np.ndarray = np.zeros(3, dtype=np.float64)
        self._radius_mm: float = 50.0
        self._selected_faces: set[int] = set()
        self._hover_faces: set[int] = set()

        # Live texture overlays: list of dicts with face_ids, image (PIL), offset_xy, scale, rotation_deg, fit_mode, crop_uv, projection_mode, is_active
        self._live_region_overlays: list[dict] = []
        self._param_cache: dict[tuple[tuple[int, ...], str], RegionParameterization] = {}
        self._pil_image_cache: dict[str, Image.Image] = {}

        # Legacy point-cloud / post-engine inspection buffers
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

        self._canvas = QLabel(self)
        self._canvas.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._canvas.setMouseTracking(True)
        self._canvas.setStyleSheet("background-color: #14171f; border: 1px solid #2a3140; border-radius: 6px;")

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
        self.sp_patch_angle.setMaximumWidth(62)
        bar2.addWidget(self.sp_patch_angle)

        bar2.addWidget(QLabel("Pennello mm:"))
        self.sp_brush_radius = QDoubleSpinBox()
        self.sp_brush_radius.setRange(1.0, 200.0)
        self.sp_brush_radius.setValue(15.0)
        self.sp_brush_radius.setSingleStep(2.5)
        self.sp_brush_radius.setMaximumWidth(62)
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
        self.chk_drag_img = QCheckBox("Muovi Artwork")
        self.chk_drag_img.toggled.connect(self._toggle_drag_img)
        bar3.addWidget(self.chk_split)
        bar3.addWidget(self.chk_prot)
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
        layout.addWidget(self._canvas, 1)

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

    def _toggle_wireframe(self, checked: bool) -> None:
        self._wireframe = checked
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
        self._render()

    def _on_layer_changed(self, text: str) -> None:
        self._active_layer_filter = text or "Tutti"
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
        self._render()

    def set_live_region_overlays(self, overlays: list[dict]) -> None:
        """Register active region overlays for live 3D texture preview directly on selected faces."""
        self._live_region_overlays = [dict(o) for o in (overlays or [])]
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

    def set_trimesh(self, mesh, default_rgb: tuple[float, float, float] = (0.45, 0.62, 0.85), info_text: str = "") -> None:
        """Load solid triangular mesh (with optional visual LOD for >20k faces) while keeping exact picking mesh."""
        if isinstance(mesh, trimesh.Scene):
            parts = [g for g in mesh.geometry.values() if len(g.vertices) > 0]
            mesh = trimesh.util.concatenate(parts) if parts else trimesh.Trimesh()
        if len(mesh.faces) == 0:
            self._mesh = None
            self._render_mesh = None
            self._points = None
            self._info_text = "Mesh vuota"
            self._render()
            return

        self._mesh = mesh
        self._param_cache.clear()
        self._selected_faces.clear()
        self._hover_faces.clear()
        self._material_layers = {}
        self._is_post_clamp_mode = False

        # Visual LOD only when face count > 20,000 (exact raycast picking always uses self._mesh!)
        if len(mesh.faces) > 20000:
            try:
                self._render_mesh = mesh.simplify_quadric_decimation(face_count=16000)
                self._visual_lod_active = True
            except Exception:
                self._render_mesh = mesh
                self._visual_lod_active = False
        else:
            self._render_mesh = mesh
            self._visual_lod_active = False

        bmin, bmax = mesh.bounds
        self._center = 0.5 * (bmin + bmax)
        self._radius_mm = max(float(np.max(np.linalg.norm(mesh.vertices - self._center, axis=1))), 1.0)

        n_samp = min(35000, max(len(mesh.vertices), 16000))
        pts, f_idx = mesh.sample(n_samp, return_index=True)
        nrms = mesh.face_normals[f_idx]
        cols = np.tile(np.asarray(default_rgb, dtype=np.float64), (len(pts), 1))
        ext = bmax - bmin
        lod_tag = " [LOD visivo]" if self._visual_lod_active else ""
        txt = info_text or f"{len(mesh.vertices):,} vtx | {len(mesh.faces):,} facce | {ext[0]:.1f}x{ext[1]:.1f}x{ext[2]:.1f} mm{lod_tag}"
        self._points = pts - self._center
        self._colors = cols
        self._normals = nrms
        self._info_text = txt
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
        w = max(self._canvas.width(), 440)
        h = max(self._canvas.height(), 380)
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
        w = max(self._canvas.width(), 440)
        h = max(self._canvas.height(), 380)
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

    def _render_solid_mesh(self, w: int, h: int) -> QPixmap | None:
        """Render solid triangular mesh with live barycentric artwork textures, hover/selection & distortion highlights."""
        mesh = self._render_mesh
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

        # Prepare per-face region membership, UV & distortion maps (using self._mesh indices if not LOD)
        face_to_region: dict[int, tuple[dict, RegionParameterization, Image.Image | None]] = {}
        distort_map: dict[int, float] = {}
        undecor_set: set[int] = set()
        if not self._visual_lod_active and self._live_region_overlays:
            for ov in self._live_region_overlays:
                fids = [int(f) for f in (ov.get("face_ids") or [])]
                if not fids:
                    continue
                param = self._get_cached_param(fids, str(ov.get("projection_mode", "auto")))
                if param is None:
                    continue
                pil_im = self._load_pil_cached(ov.get("image") or ov.get("image_path"))
                for fid in fids:
                    face_to_region[fid] = (ov, param, pil_im)
                distort_map.update(param.distortion_per_face)
                undecor_set.update(param.undecoratable_face_ids)

        # Base solid triangle painting via QPainter (fast C++ rasterizer)
        pix = QPixmap(w, h)
        pix.fill(QColor(20, 23, 31))
        painter = QPainter(pix)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)

        pen_wire = QPen(QColor(34, 211, 238, 120), 1)
        pen_solid = QPen(Qt.PenStyle.NoPen)

        for fid in order.tolist():
            s = float(shade_f[fid])
            is_hover = fid in self._hover_faces
            is_sel = fid in self._selected_faces
            reg_info = face_to_region.get(fid)

            if self._show_distortion and fid in distort_map:
                d_val = distort_map[fid]
                if fid in undecor_set:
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
        if face_to_region and not self._show_distortion:
            qimg = pix.toImage().convertToFormat(QImage.Format.Format_RGB888)
            bpl = qimg.bytesPerLine()
            ptr = qimg.bits()
            buf = np.frombuffer(ptr, dtype=np.uint8).reshape((h, bpl))
            img_arr = buf[:, : w * 3].reshape((h, w, 3)).copy()

            # Group visible textured triangles by region identity to vectorize artwork lookup cleanly
            by_region: dict[int, tuple[dict, RegionParameterization, Image.Image, list[int]]] = {}
            for fid in order.tolist():
                reg_info = face_to_region.get(fid)
                if reg_info is None:
                    continue
                ov, param, pil_im = reg_info
                if pil_im is None:
                    continue
                key_r = id(ov)
                if key_r not in by_region:
                    by_region[key_r] = (ov, param, pil_im, [])
                by_region[key_r][3].append(fid)

            for ov, param, pil_im, fids_r in by_region.values():
                pix_ys: list[np.ndarray] = []
                pix_xs: list[np.ndarray] = []
                pix_uv: list[np.ndarray] = []
                pix_sh: list[np.ndarray] = []
                pix_sel: list[np.ndarray] = []

                for fid in fids_r:
                    v0_i, v1_i, v2_i = int(faces_all[fid, 0]), int(faces_all[fid, 1]), int(faces_all[fid, 2])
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
                    pix_sel.append(np.full(len(iw0), fid in self._selected_faces, dtype=bool))

                if not pix_uv:
                    continue
                ys_all = np.concatenate(pix_ys)
                xs_all = np.concatenate(pix_xs)
                uv_all = np.vstack(pix_uv)
                sh_all = np.concatenate(pix_sh)
                sel_all = np.concatenate(pix_sel)

                off = ov.get("image_offset_xy") or [0.0, 0.0]
                crop = ov.get("image_crop_uv") or [0.0, 0.0, 1.0, 1.0]
                tex_rgb, in_art = sample_artwork_for_uv(
                    pil_im,
                    uv_all,
                    region_aspect=param.span_u_mm / max(param.span_v_mm, 1e-4),
                    offset_xy=(float(off[0]), float(off[1])),
                    scale=float(ov.get("image_scale", 1.0)),
                    rotation_deg=float(ov.get("image_rotation_deg", 0.0)),
                    fit_mode=str(ov.get("image_fit_mode", "contain")),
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

    def _render(self) -> None:
        w = max(self._canvas.width(), 440)
        h = max(self._canvas.height(), 380)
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
        use_solid_mesh = (
            self._render_mesh is not None
            and len(self._render_mesh.faces) > 0
            and not self._is_post_clamp_mode
            and self._active_layer_filter == "Tutti"
        )
        if use_solid_mesh:
            pix = self._render_solid_mesh(w, h) or QPixmap(w, h)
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

            qimg = QImage(arr.data, w, h, w * 3, QImage.Format.Format_RGB888).copy()
            pix = QPixmap.fromImage(qimg)

        painter = QPainter(pix)
        # Draw active 2D lasso polygon if dragging
        if len(self._lasso_points_px) >= 2:
            painter.setPen(QPen(QColor(250, 204, 21), 2, Qt.PenStyle.DashLine))
            poly_l = QPolygonF([QPointF(px, py) for px, py in self._lasso_points_px])
            painter.drawPolyline(poly_l)

        mode_label = (
            "[SIMULAZIONE OTTICA POST-CLAMP (da solidi finali)]"
            if self._is_post_clamp_mode
            else ("[ANTEPRIMA VISUALE LIVE — non simulazione ottica]" if self._live_region_overlays else "[VISTA SOLIDA CAD]")
        )
        wire_tag = " [WIRE]" if self._wireframe else ""
        layer_tag = f" [Layer: {self._active_layer_filter}]" if self._active_layer_filter != "Tutti" else ""
        sel_tag = f" | Facce sel: {len(self._selected_faces)}" if self._selected_faces else ""
        painter.setPen(QColor(226, 232, 240))
        painter.drawText(14, 22, f"{mode_label} {self._info_text}{wire_tag}{layer_tag}{sel_tag}")
        painter.end()
        self._canvas.setPixmap(pix)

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
        pt = self._canvas.mapFrom(self, event.position().toPoint())
        return float(pt.x()), float(pt.y())

    def _apply_brush_at(self, px: float, py: float, *, mode: str) -> None:
        if self._mesh is None:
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
        if self._mesh is None:
            return
        orig_w, dir_w = self.pixel_to_world_ray(px, py)
        fid, _ = pick_visible_face(self._mesh, orig_w, dir_w)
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

        if self._mouse_btn == Qt.MouseButton.LeftButton and not self._show_uv_mode and self._mesh is not None:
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
            w = max(self._canvas.width(), 440)
            h = max(self._canvas.height(), 380)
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
            and not self._show_uv_mode
            and self._mesh is not None
            and self._tool_mode in {"patch", "triangle", "body"}
            and not self._is_post_clamp_mode
            and len(self._mesh.faces) <= 12000
        ):
            px, py = self._canvas_xy(event)
            orig_w, dir_w = self.pixel_to_world_ray(px, py)
            fid, _ = pick_visible_face(self._mesh, orig_w, dir_w)
            new_hover: set[int] = set()
            if fid is not None:
                if self._tool_mode == "triangle":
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

        if self._mouse_btn == Qt.MouseButton.LeftButton and not self._show_uv_mode:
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
