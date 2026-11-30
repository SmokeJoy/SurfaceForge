"""Interactive 3D viewport widget for SurfaceForge Studio v0.2 Alpha (PySide6 + NumPy/Trimesh)."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QDragEnterEvent, QDropEvent, QImage, QMouseEvent, QPainter, QPixmap, QWheelEvent
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)


class Viewport3DWidget(QWidget):
    """Interactive 3D mesh & optical preview renderer with wireframe, Z-clipping, material filter, UV view & DnD."""

    surface_selected = Signal(str)
    file_dropped = Signal(str)
    image_transform_changed = Signal(float, float, float)  # off_x, off_y, rot_deg
    roi_regions_changed = Signal(list)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(460, 420)
        self.setAcceptDrops(True)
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
        self._clip_fraction: float = 1.0  # 1.0 = full Z height, <1.0 cuts top cross-section
        self._drag_artwork_mode: bool = False
        self._draw_roi_mode: bool = False
        self._roi_regions: list[dict] = []
        self._uv_draw_rect_px: tuple[int, int, int, int] = (0, 0, 0, 0)
        self._roi_drag_start = None
        self._roi_drag_cur = None
        self._img_off_x: float = 0.0
        self._img_off_y: float = 0.0
        self._img_rot_deg: float = 0.0

        self._points: np.ndarray | None = None      # (N, 3) centered mm
        self._normals: np.ndarray | None = None     # (N, 3)
        self._colors: np.ndarray | None = None      # (N, 3) float in [0, 1]
        self._center: np.ndarray = np.zeros(3, dtype=np.float64)
        self._split_points: np.ndarray | None = None
        self._protected_points: np.ndarray | None = None
        self._material_layers: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self._active_layer_filter: str = "Tutti"
        self._uv_srgb: np.ndarray | None = None
        self._info_text: str = "Trascina qui un file STL/OBJ/3MF o PNG/JPG"

        self._canvas = QLabel(self)
        self._canvas.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._canvas.setStyleSheet("background-color: #14171f; border: 1px solid #2a3140; border-radius: 6px;")

        # Top toolbar row 1: Camera & overlays
        bar1 = QHBoxLayout()
        bar1.setContentsMargins(0, 0, 0, 2)
        self._lbl_status = QLabel("SX: Ruota | DX: Pan | Rotella: Zoom | Shift+SX: Sposta Artwork")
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

        # Toolbar row 2: Material filter, protected & seam overlays, Z-clipping slider
        bar2 = QHBoxLayout()
        bar2.setContentsMargins(0, 0, 0, 4)
        bar2.addWidget(QLabel("Layer:"))
        self.cb_layer = QComboBox()
        self.cb_layer.addItem("Tutti")
        self.cb_layer.setMinimumWidth(135)
        self.cb_layer.currentTextChanged.connect(self._on_layer_changed)
        bar2.addWidget(self.cb_layer)

        self.chk_split = QCheckBox("Seam")
        self.chk_split.setChecked(True)
        self.chk_split.toggled.connect(self._toggle_split)
        self.chk_prot = QCheckBox("Zone Protette")
        self.chk_prot.setChecked(True)
        self.chk_prot.toggled.connect(self._toggle_prot)
        self.chk_drag_img = QCheckBox("Muovi Artwork")
        self.chk_drag_img.toggled.connect(self._toggle_drag_img)
        bar2.addWidget(self.chk_split)
        bar2.addWidget(self.chk_prot)
        bar2.addWidget(self.chk_drag_img)

        bar2.addWidget(QLabel("Sezione Z:"))
        self.sl_clip = QSlider(Qt.Orientation.Horizontal)
        self.sl_clip.setRange(10, 100)
        self.sl_clip.setValue(100)
        self.sl_clip.setMaximumWidth(120)
        self.sl_clip.valueChanged.connect(self._on_clip_changed)
        bar2.addWidget(self.sl_clip)
        self._lbl_clip = QLabel("100%")
        bar2.addWidget(self._lbl_clip)
        bar2.addStretch()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addLayout(bar1)
        layout.addLayout(bar2)
        layout.addWidget(self._canvas, 1)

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

    def _toggle_uv(self, checked: bool) -> None:
        self._show_uv_mode = checked
        self._render()

    def _toggle_drag_img(self, checked: bool) -> None:
        self._drag_artwork_mode = checked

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

    def set_material_layers(
        self,
        layers: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
        protected_points: np.ndarray | None = None,
    ) -> None:
        """Register per-material point clouds (in global CAD mm) for interactive inspection."""
        self._material_layers = layers
        self._protected_points = (np.asarray(protected_points, dtype=np.float64) - self._center) if protected_points is not None and len(protected_points) > 0 else None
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

        self._center = 0.5 * (pts.min(axis=0) + pts.max(axis=0))
        self._points = pts - self._center
        self._colors = np.clip(cols, 0.0, 1.0)
        self._normals = nrms if nrms is not None else np.tile(np.array([0.0, 0.0, 1.0]), (len(pts), 1))
        self._split_points = (np.asarray(split_points, dtype=np.float64) - self._center) if split_points is not None and len(split_points) > 0 else None
        self._info_text = info_text
        self._render()

    def set_trimesh(self, mesh, default_rgb: tuple[float, float, float] = (0.45, 0.62, 0.85), info_text: str = "") -> None:
        """Sample vertices/triangles of a trimesh object or scene cleanly into the viewport."""
        import trimesh

        if isinstance(mesh, trimesh.Scene):
            parts = [g for g in mesh.geometry.values() if len(g.vertices) > 0]
            mesh = trimesh.util.concatenate(parts) if parts else trimesh.Trimesh()
        if len(mesh.faces) == 0:
            self._points = None
            self._info_text = "Mesh vuota"
            self._render()
            return

        n_samp = min(45000, max(len(mesh.vertices), 22000))
        pts, f_idx = mesh.sample(n_samp, return_index=True)
        nrms = mesh.face_normals[f_idx]
        cols = np.tile(np.asarray(default_rgb, dtype=np.float64), (len(pts), 1))
        ext = mesh.bounds[1] - mesh.bounds[0]
        txt = info_text or f"{len(mesh.vertices):,} vtx | {len(mesh.faces):,} facce | {ext[0]:.1f}x{ext[1]:.1f}x{ext[2]:.1f} mm"
        self.set_mesh_data(pts, cols, nrms, info_text=txt)

    def _active_cloud(self) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
        if self._active_layer_filter != "Tutti" and self._active_layer_filter in self._material_layers:
            p, c, n = self._material_layers[self._active_layer_filter]
            return p - self._center, c, n
        return self._points, self._colors, self._normals

    def _render(self) -> None:
        w = max(self._canvas.width(), 440)
        h = max(self._canvas.height(), 380)
        arr = np.zeros((h, w, 3), dtype=np.uint8)
        arr[..., 0], arr[..., 1], arr[..., 2] = 20, 23, 31

        if self._show_uv_mode and self._uv_srgb is not None:
            from PySide6.QtCore import QPointF
            from PySide6.QtGui import QColor, QPen, QPolygonF

            uv_u8 = np.round(np.flipud(np.clip(self._uv_srgb, 0.0, 1.0)) * 255.0).astype(np.uint8)
            uh, uw, _ = uv_u8.shape
            qimg_uv = QImage(uv_u8.data, uw, uh, uw * 3, QImage.Format.Format_RGB888).copy()
            pix_uv = QPixmap.fromImage(qimg_uv).scaled(w - 20, h - 20, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
            canvas_pix = QPixmap(w, h)
            canvas_pix.fill(Qt.GlobalColor.transparent)
            painter = QPainter(canvas_pix)
            painter.fillRect(0, 0, w, h, Qt.GlobalColor.black)
            ox = (w - pix_uv.width()) // 2
            oy = (h - pix_uv.height()) // 2
            self._uv_draw_rect_px = (ox, oy, pix_uv.width(), pix_uv.height())
            painter.drawPixmap(ox, oy, pix_uv)

            # Draw explicit ROI overlays in 2D UV mode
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

        pts, cols, nrms = self._active_cloud()
        if pts is not None and len(pts) > 0 and cols is not None and nrms is not None:
            # Apply Z cross-section clipping
            if self._clip_fraction < 0.999 and len(pts) > 0:
                zmin, zmax = float(pts[:, 2].min()), float(pts[:, 2].max())
                zcut = zmin + self._clip_fraction * (zmax - zmin + 1e-6)
                cmask = pts[:, 2] <= zcut
                pts, cols, nrms = pts[cmask], cols[cmask], nrms[cmask]

        if pts is not None and len(pts) > 0 and cols is not None and nrms is not None:
            ry, rp = np.radians(self._yaw_deg), np.radians(self._pitch_deg)
            rot_y = np.array([[np.cos(ry), 0.0, np.sin(ry)], [0.0, 1.0, 0.0], [-np.sin(ry), 0.0, np.cos(ry)]])
            rot_p = np.array([[1.0, 0.0, 0.0], [0.0, np.cos(rp), -np.sin(rp)], [0.0, np.sin(rp), np.cos(rp)]])
            R = rot_p @ rot_y
            p_cam = pts @ R.T
            n_cam = nrms @ R.T
            n_cam /= np.maximum(np.linalg.norm(n_cam, axis=1, keepdims=True), 1e-8)

            l_key = np.array([0.45, 0.55, 0.70])
            l_key /= np.linalg.norm(l_key)
            diff = np.clip(np.abs(np.sum(n_cam * l_key, axis=1)), 0.0, 1.0)
            shaded = np.clip(cols * (0.30 + 0.70 * diff)[:, None], 0.0, 1.0)
            if self._wireframe:
                # Sparse grid silhouette / wireframe accentuation
                shaded = np.clip(0.25 + 0.75 * np.column_stack([diff * 0.4, diff * 0.95, diff]), 0.0, 1.0)

            ref_pts = self._points if self._points is not None and len(self._points) > 0 else pts
            max_r = max(float(np.max(np.linalg.norm(ref_pts, axis=1))), 1.0)
            cam_d = max_r * 3.2
            z_depth = np.maximum(cam_d - p_cam[:, 2], 1.0)
            scale = min(w, h) * 0.75 * cam_d / max_r * self._zoom * 0.52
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
        if self._info_text:
            painter = QPainter(pix)
            painter.setPen(Qt.GlobalColor.white)
            mode_tag = " [WIRE]" if self._wireframe else ""
            layer_tag = f" [Layer: {self._active_layer_filter}]" if self._active_layer_filter != "Tutti" else ""
            painter.drawText(14, 22, f"{self._info_text}{mode_tag}{layer_tag}")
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

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        self._last_pos = event.position()
        self._mouse_btn = event.button()
        if self._draw_roi_mode and self._show_uv_mode and self._mouse_btn == Qt.MouseButton.LeftButton:
            pos_canvas = self._canvas.mapFrom(self, event.position().toPoint())
            self._roi_drag_start = pos_canvas
            self._roi_drag_cur = pos_canvas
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
        self._last_pos = None
        self._mouse_btn = None

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if self._draw_roi_mode and self._show_uv_mode and self._roi_drag_start is not None:
            self._roi_drag_cur = self._canvas.mapFrom(self, event.position().toPoint())
            self._render()
            return
        if self._last_pos is None:
            return
        delta = event.position() - self._last_pos
        self._last_pos = event.position()
        shift_held = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
        if (self._drag_artwork_mode or shift_held) and self._mouse_btn == Qt.MouseButton.LeftButton:
            self._img_off_x = float(np.clip(self._img_off_x + float(delta.x()) / 250.0, -1.0, 1.0))
            self._img_off_y = float(np.clip(self._img_off_y - float(delta.y()) / 250.0, -1.0, 1.0))
            self.image_transform_changed.emit(self._img_off_x, self._img_off_y, self._img_rot_deg)
            return
        if (self._drag_artwork_mode or shift_held) and self._mouse_btn == Qt.MouseButton.RightButton:
            self._img_rot_deg = float((self._img_rot_deg + float(delta.x()) * 0.4) % 360.0)
            self.image_transform_changed.emit(self._img_off_x, self._img_off_y, self._img_rot_deg)
            return
        if self._mouse_btn == Qt.MouseButton.LeftButton:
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
