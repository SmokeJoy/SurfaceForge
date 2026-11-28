"""Main window for SurfaceForge Studio v0.2 Alpha (PySide6 GUI + Non-Destructive Engine)."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QColor, QIcon, QImage, QKeySequence, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSplitter,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)
import trimesh

from desktop import STUDIO_VERSION, __version__
from desktop.calibration_tab import CalibrationTabWidget
from desktop.project_io import FilamentSlotConfig, StudioProject
from desktop.viewport3d import Viewport3DWidget
from desktop.workers import EngineRunWorker, OfflineSlicerWorker
from engine.optics.quality_presets import get_quality_preset

ROOT = Path(__file__).resolve().parent.parent
LOGGER = logging.getLogger("surfaceforge.studio")
AUTOSAVE_PATH = Path.home() / ".surfaceforge" / "autosave.sfproj.json"


def _np_to_pixmap(arr: np.ndarray, max_w: int = 440, max_h: int = 560) -> QPixmap:
    u8 = np.round(np.flipud(np.clip(arr, 0.0, 1.0)) * 255.0).astype(np.uint8)
    h, w, _ = u8.shape
    qimg = QImage(u8.data, w, h, w * 3, QImage.Format.Format_RGB888).copy()
    return QPixmap.fromImage(qimg).scaled(max_w, max_h, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)


class MainWindow(QMainWindow):
    """SurfaceForge Studio v0.2 Alpha Main Window."""

    def __init__(self, initial_project: StudioProject | None = None) -> None:
        super().__init__()
        self.setWindowTitle(f"NoLimits3D SurfaceForge Studio v{STUDIO_VERSION} (Core {__version__})")
        icon_p = ROOT / "desktop" / "assets" / "surfaceforge_icon.ico"
        if icon_p.is_file():
            self.setWindowIcon(QIcon(str(icon_p)))
        self.resize(1380, 880)
        self.setAcceptDrops(True)

        self.project = initial_project or StudioProject.default_vice_city_8slot()
        self.current_project_path: Path | None = None
        self._engine_worker: EngineRunWorker | None = None
        self._slicer_worker: OfflineSlicerWorker | None = None
        self._last_exported_3mfs: list[str] = []
        self._last_module_layouts: list[dict] = []
        self._last_preview_3mfs: list[str] = []
        self._undo_stack: list[dict] = []
        self._redo_stack: list[dict] = []
        self._suppress_history = False

        self._apply_dark_theme()
        self._build_menu()
        self._build_layout()
        self._sync_ui_from_project()
        self._load_initial_visuals()
        self._push_undo_snapshot()

    def _apply_dark_theme(self) -> None:
        self.setStyleSheet("""
            QMainWindow, QWidget { background-color: #161922; color: #e6ecf5; font-family: 'Segoe UI', sans-serif; font-size: 12px; }
            QGroupBox { border: 1px solid #2b3344; border-radius: 6px; margin-top: 10px; padding-top: 14px; font-weight: bold; }
            QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px; color: #7cd4ff; }
            QPushButton { background-color: #263042; border: 1px solid #394863; border-radius: 5px; padding: 6px 12px; color: #f0f4fa; }
            QPushButton:hover { background-color: #324058; }
            QPushButton#primaryBtn { background-color: #0e7490; border-color: #22d3ee; font-weight: bold; }
            QPushButton#primaryBtn:hover { background-color: #0891b2; }
            QLineEdit, QComboBox, QDoubleSpinBox, QSpinBox, QTextEdit { background-color: #1e2330; border: 1px solid #323c50; border-radius: 4px; padding: 4px; color: #eef2f8; }
            QTabWidget::pane { border: 1px solid #2b3344; border-radius: 4px; }
            QTabBar::tab { background: #1e2330; padding: 7px 14px; margin-right: 2px; border-top-left-radius: 4px; border-top-right-radius: 4px; }
            QTabBar::tab:selected { background: #293246; color: #22d3ee; font-weight: bold; }
            QTableWidget { background-color: #1a1e29; gridline-color: #2c3548; }
            QHeaderView::section { background-color: #232a3b; padding: 4px; border: 1px solid #2f394e; font-weight: bold; }
        """)

    def _build_menu(self) -> None:
        m_file = self.menuBar().addMenu("&Progetto")
        act_new = QAction("Nuovo Progetto", self)
        act_new.triggered.connect(self._on_new_project)
        act_open = QAction("Apri Progetto (.sfproj.json)...", self)
        act_open.triggered.connect(self._on_open_project)
        act_save = QAction("Salva Progetto (.sfproj.json)...", self)
        act_save.triggered.connect(self._on_save_project)
        act_demo = QAction("Carica Demo PS5 GTA VI Dual-Cover", self)
        act_demo.triggered.connect(self._on_load_demo)
        m_file.addActions([act_new, act_open, act_save])
        m_file.addSeparator()
        m_file.addAction(act_demo)

        m_edit = self.menuBar().addMenu("&Modifica")
        self.act_undo = QAction("Annulla", self)
        self.act_undo.setShortcut(QKeySequence.StandardKey.Undo)
        self.act_undo.triggered.connect(self.undo)
        self.act_redo = QAction("Ripeti", self)
        self.act_redo.setShortcut(QKeySequence.StandardKey.Redo)
        self.act_redo.triggered.connect(self.redo)
        m_edit.addActions([self.act_undo, self.act_redo])

    def _build_layout(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root_lay = QVBoxLayout(central)

        top_bar = QHBoxLayout()
        self.btn_run_engine = QPushButton("Genera Non-Distruttivo + Esporta 3MF")
        self.btn_run_engine.setObjectName("primaryBtn")
        self.btn_run_engine.clicked.connect(self._on_run_engine)
        self.btn_slice_offline = QPushButton("Slice Offline Anycubic 8-Color")
        self.btn_slice_offline.clicked.connect(self._on_slice_offline)
        self.btn_cancel = QPushButton("Annulla")
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self._on_cancel)
        self.progress = QProgressBar()
        self.progress.setMaximumHeight(18)
        self.progress.setValue(0)
        top_bar.addWidget(self.btn_run_engine)
        top_bar.addWidget(self.btn_slice_offline)
        top_bar.addWidget(self.btn_cancel)
        top_bar.addWidget(self.progress, 1)
        root_lay.addLayout(top_bar)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        root_lay.addWidget(splitter, 1)

        self.left_tabs = QTabWidget()
        self.left_tabs.setMinimumWidth(440)
        self.left_tabs.setMaximumWidth(560)
        splitter.addWidget(self.left_tabs)

        # Tab 1: Modello 3D & Artwork
        tab_geom = QWidget()
        g_lay = QVBoxLayout(tab_geom)
        gb_m = QGroupBox("Modello 3D (STL / OBJ / 3MF — Drag & Drop supportato)")
        fm_m = QFormLayout(gb_m)
        self.ed_model = QLineEdit()
        btn_bm = QPushButton("Sfoglia...")
        btn_bm.clicked.connect(self._browse_model)
        row_m = QHBoxLayout()
        row_m.addWidget(self.ed_model, 1)
        row_m.addWidget(btn_bm)
        self.cb_axis = QComboBox()
        self.cb_axis.addItems(["+Z", "+X", "-Z", "-X", "+Y", "-Y", "cylindrical_radial"])
        fm_m.addRow("Mesh:", row_m)
        fm_m.addRow("Superficie decorabile:", self.cb_axis)
        g_lay.addWidget(gb_m)

        gb_i = QGroupBox("Immagine / Artwork (PNG / JPEG)")
        fm_i = QFormLayout(gb_i)
        self.ed_image = QLineEdit()
        btn_bi = QPushButton("Sfoglia...")
        btn_bi.clicked.connect(self._browse_image)
        row_i = QHBoxLayout()
        row_i.addWidget(self.ed_image, 1)
        row_i.addWidget(btn_bi)
        self.sp_off_x = QDoubleSpinBox()
        self.sp_off_x.setRange(-1.0, 1.0)
        self.sp_off_x.setSingleStep(0.05)
        self.sp_off_y = QDoubleSpinBox()
        self.sp_off_y.setRange(-1.0, 1.0)
        self.sp_off_y.setSingleStep(0.05)
        self.sp_scale = QDoubleSpinBox()
        self.sp_scale.setRange(0.1, 3.0)
        self.sp_scale.setSingleStep(0.05)
        self.sp_scale.setValue(1.0)
        self.sp_rot = QDoubleSpinBox()
        self.sp_rot.setRange(-180.0, 360.0)
        self.sp_rot.setSingleStep(5.0)
        fm_i.addRow("Immagine:", row_i)
        fm_i.addRow("Offset X norm:", self.sp_off_x)
        fm_i.addRow("Offset Y norm:", self.sp_off_y)
        fm_i.addRow("Scala:", self.sp_scale)
        fm_i.addRow("Rotazione (deg):", self.sp_rot)
        g_lay.addWidget(gb_i)
        g_lay.addStretch()
        self.left_tabs.addTab(tab_geom, "1. Modello & Artwork")

        # Tab 2: Filamenti (1..8)
        tab_fil = QWidget()
        f_lay = QVBoxLayout(tab_fil)
        self.fil_table = QTableWidget(0, 4)
        self.fil_table.setHorizontalHeaderLabels(["Slot", "Nome", "RGB", "TD (mm)"])
        self.fil_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.fil_table.cellDoubleClicked.connect(self._edit_filament_color)
        f_lay.addWidget(QLabel("Doppio click su cella colore per modificare. Filamenti attivi (1..8):"))
        f_lay.addWidget(self.fil_table, 1)
        row_fbtn = QHBoxLayout()
        btn_add_f = QPushButton("+ Aggiungi Slot (max 8)")
        btn_add_f.clicked.connect(self._add_filament_slot)
        btn_rem_f = QPushButton("- Rimuovi Ultimo")
        btn_rem_f.clicked.connect(self._remove_filament_slot)
        row_fbtn.addWidget(btn_add_f)
        row_fbtn.addWidget(btn_rem_f)
        f_lay.addLayout(row_fbtn)
        self.left_tabs.addTab(tab_fil, "2. Filamenti (1-8)")

        # Tab 3: Preset Qualità, Protezione & Report Funzionale
        tab_opt = QWidget()
        o_lay = QVBoxLayout(tab_opt)
        gb_opt = QGroupBox("Motore Non-Distruttivo, Preset & Stampa")
        fm_opt = QFormLayout(gb_opt)
        self.cb_preset = QComboBox()
        self.cb_preset.addItems(["FAST", "BALANCED", "ULTRA_DETAIL"])
        self.cb_preset.currentTextChanged.connect(self._on_preset_changed)
        self.chk_nondestructive = QCheckBox("Motore Booleano Non-Distruttivo Esatto (manifold3d)")
        self.chk_nondestructive.setChecked(True)
        self.sp_min_wall = QDoubleSpinBox()
        self.sp_min_wall.setRange(0.8, 5.0)
        self.sp_min_wall.setSingleStep(0.1)
        self.sp_min_wall.setValue(1.60)
        self.cb_mode = QComboBox()
        self.cb_mode.addItems([
            "hybrid_adaptive_roi",
            "direct_bg_optical_roi",
            "hybrid",
            "optical_conformal",
            "direct",
        ])
        self.cb_nozzle = QComboBox()
        self.cb_nozzle.addItems(["0.40 mm (Anycubic Kobra 3)", "0.20 mm (Anycubic Kobra 3)"])
        self.cb_lh = QComboBox()
        self.cb_lh.addItems(["0.12 mm", "0.08 mm", "0.16 mm", "0.10 mm"])
        self.cb_infill = QComboBox()
        self.cb_infill.addItems(["25%", "15%", "100%"])
        self.chk_split = QCheckBox("Suddivisione automatica piatto Kobra 3 (250x250 mm)")
        self.chk_split.setChecked(True)
        self.ed_outdir = QLineEdit()

        fm_opt.addRow("Preset Qualità:", self.cb_preset)
        fm_opt.addRow(self.chk_nondestructive)
        fm_opt.addRow("Parete minima (mm):", self.sp_min_wall)
        fm_opt.addRow("Modalità Ottica:", self.cb_mode)
        fm_opt.addRow("Ugello:", self.cb_nozzle)
        fm_opt.addRow("Altezza Layer:", self.cb_lh)
        fm_opt.addRow("Infill Strutturale:", self.cb_infill)
        fm_opt.addRow(self.chk_split)
        fm_opt.addRow("Cartella Export 3MF:", self.ed_outdir)
        o_lay.addWidget(gb_opt)

        gb_rep = QGroupBox("Report Verifica Funzionale, Geometria & Slicing Offline")
        r_lay = QVBoxLayout(gb_rep)
        self.txt_report = QTextEdit()
        self.txt_report.setReadOnly(True)
        r_lay.addWidget(self.txt_report)
        o_lay.addWidget(gb_rep, 1)
        self.left_tabs.addTab(tab_opt, "3. Qualità, Check & Slicer")

        # Right Workspace Tabs
        self.right_tabs = QTabWidget()
        splitter.addWidget(self.right_tabs)

        self.viewport3d = Viewport3DWidget()
        self.viewport3d.file_dropped.connect(self._handle_dropped_file)
        self.viewport3d.image_transform_changed.connect(self._on_viewport_image_transform)
        self.right_tabs.addTab(self.viewport3d, "Anteprima 3D Non-Distruttiva")

        cmp_widget = QWidget()
        c_lay = QHBoxLayout(cmp_widget)
        self.lbl_orig_img = QLabel("Originale")
        self.lbl_orig_img.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_sim_img = QLabel("Risultato SurfaceForge")
        self.lbl_sim_img.setAlignment(Qt.AlignmentFlag.AlignCenter)
        c_lay.addWidget(self.lbl_orig_img, 1)
        c_lay.addWidget(self.lbl_sim_img, 1)
        self.right_tabs.addTab(cmp_widget, "Confronto Originale / Risultato")

        self.calibration_tab = CalibrationTabWidget()
        self.right_tabs.addTab(self.calibration_tab, "Database Filamenti & Calibrazione")

        self.statusBar().showMessage(f"SurfaceForge Studio v{STUDIO_VERSION} pronto (autosave attivo, slicing solo offline).")

    def _on_preset_changed(self, pname: str) -> None:
        try:
            pr = get_quality_preset(pname)
        except KeyError:
            return
        idx_m = self.cb_mode.findText(pr.optical_mode)
        if idx_m >= 0:
            self.cb_mode.setCurrentIndex(idx_m)
        lh_txt = f"{pr.layer_height_mm:.2f} mm"
        idx_l = self.cb_lh.findText(lh_txt)
        if idx_l >= 0:
            self.cb_lh.setCurrentIndex(idx_l)
        idx_i = self.cb_infill.findText(pr.infill_density)
        if idx_i >= 0:
            self.cb_infill.setCurrentIndex(idx_i)

    def _on_viewport_image_transform(self, off_x: float, off_y: float, rot_deg: float) -> None:
        self.sp_off_x.setValue(off_x)
        self.sp_off_y.setValue(off_y)
        self.sp_rot.setValue(rot_deg)

    def dragEnterEvent(self, event) -> None:  # noqa: N802
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:  # noqa: N802
        for url in event.mimeData().urls():
            lp = url.toLocalFile()
            if lp:
                self._handle_dropped_file(lp)

    def _handle_dropped_file(self, path_str: str) -> None:
        p = Path(path_str)
        suf = p.suffix.lower()
        if suf in {".stl", ".obj", ".3mf"}:
            self._push_undo_snapshot()
            self.ed_model.setText(str(p))
            try:
                mesh = trimesh.load(p)
                self.viewport3d.set_trimesh(mesh, info_text=f"Modello: {p.name}")
            except Exception as exc:
                QMessageBox.warning(self, "Errore Mesh", str(exc))
        elif suf in {".png", ".jpg", ".jpeg"}:
            self._push_undo_snapshot()
            self.ed_image.setText(str(p))
            self.lbl_orig_img.setPixmap(QPixmap(str(p)).scaled(440, 560, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))
        elif path_str.endswith(".sfproj.json"):
            self._push_undo_snapshot()
            self.project = StudioProject.load(p)
            self._sync_ui_from_project()

    def _push_undo_snapshot(self) -> None:
        if self._suppress_history:
            return
        self._sync_project_from_ui()
        snap = self.project.to_dict()
        if not self._undo_stack or self._undo_stack[-1] != snap:
            self._undo_stack.append(snap)
            if len(self._undo_stack) > 30:
                self._undo_stack.pop(0)
            self._redo_stack.clear()
        self._write_autosave()

    def _write_autosave(self) -> None:
        try:
            self.project.save(AUTOSAVE_PATH)
        except Exception:
            pass

    def undo(self) -> bool:
        if len(self._undo_stack) <= 1:
            return False
        cur = self._undo_stack.pop()
        self._redo_stack.append(cur)
        self._suppress_history = True
        self.project = StudioProject.from_dict(self._undo_stack[-1])
        self._sync_ui_from_project()
        self._suppress_history = False
        self.statusBar().showMessage("Annulla eseguito.")
        return True

    def redo(self) -> bool:
        if not self._redo_stack:
            return False
        nxt = self._redo_stack.pop()
        self._undo_stack.append(nxt)
        self._suppress_history = True
        self.project = StudioProject.from_dict(nxt)
        self._sync_ui_from_project()
        self._suppress_history = False
        self.statusBar().showMessage("Ripeti eseguito.")
        return True

    def _sync_ui_from_project(self) -> None:
        self.ed_model.setText(self.project.model_path)
        self.ed_image.setText(self.project.image_path)
        idx_ax = self.cb_axis.findText(self.project.decorable_axis)
        self.cb_axis.setCurrentIndex(idx_ax if idx_ax >= 0 else 0)
        self.sp_off_x.setValue(float(self.project.image_offset_xy[0]))
        self.sp_off_y.setValue(float(self.project.image_offset_xy[1]))
        self.sp_scale.setValue(float(self.project.image_scale))
        self.sp_rot.setValue(float(self.project.image_rotation_deg))
        self.viewport3d.set_image_transform_state(self.sp_off_x.value(), self.sp_off_y.value(), self.sp_rot.value())
        idx_pr = self.cb_preset.findText(self.project.quality_preset)
        if idx_pr >= 0:
            self.cb_preset.blockSignals(True)
            self.cb_preset.setCurrentIndex(idx_pr)
            self.cb_preset.blockSignals(False)
        self.chk_nondestructive.setChecked(self.project.use_nondestructive_engine)
        self.sp_min_wall.setValue(float(self.project.min_structural_wall_mm))
        idx_m = self.cb_mode.findText(self.project.optical_mode)
        if idx_m >= 0:
            self.cb_mode.setCurrentIndex(idx_m)
        self.cb_nozzle.setCurrentIndex(1 if abs(self.project.nozzle_mm - 0.2) < 0.05 else 0)
        lh_txt = f"{self.project.layer_height_mm:.2f} mm"
        idx_l = self.cb_lh.findText(lh_txt)
        if idx_l >= 0:
            self.cb_lh.setCurrentIndex(idx_l)
        idx_inf = self.cb_infill.findText(self.project.infill_density)
        if idx_inf >= 0:
            self.cb_infill.setCurrentIndex(idx_inf)
        self.chk_split.setChecked(self.project.auto_split_kobra3)
        self.ed_outdir.setText(self.project.output_dir)
        self._refresh_filament_table()

    def _sync_project_from_ui(self) -> None:
        self.project.model_path = self.ed_model.text().strip()
        self.project.image_path = self.ed_image.text().strip()
        self.project.decorable_axis = self.cb_axis.currentText()
        self.project.image_offset_xy = [self.sp_off_x.value(), self.sp_off_y.value()]
        self.project.image_scale = self.sp_scale.value()
        self.project.image_rotation_deg = self.sp_rot.value()
        self.project.quality_preset = self.cb_preset.currentText()
        self.project.use_nondestructive_engine = self.chk_nondestructive.isChecked()
        self.project.min_structural_wall_mm = self.sp_min_wall.value()
        self.project.optical_mode = self.cb_mode.currentText()
        self.project.nozzle_mm = 0.2 if "0.20" in self.cb_nozzle.currentText() else 0.4
        self.project.layer_height_mm = float(self.cb_lh.currentText().split()[0])
        self.project.infill_density = self.cb_infill.currentText()
        self.project.auto_split_kobra3 = self.chk_split.isChecked()
        self.project.output_dir = self.ed_outdir.text().strip() or "evidence/studio_exports"
        for r in range(min(len(self.project.filaments), self.fil_table.rowCount())):
            try:
                self.project.filaments[r].td_mm = float(self.fil_table.item(r, 3).text())
            except (AttributeError, ValueError):
                pass

    def _refresh_filament_table(self) -> None:
        self.fil_table.setRowCount(len(self.project.filaments))
        for r, f in enumerate(self.project.filaments):
            it_s = QTableWidgetItem(str(f.slot))
            it_n = QTableWidgetItem(f.name)
            it_c = QTableWidgetItem(f"({f.rgb[0]},{f.rgb[1]},{f.rgb[2]})")
            it_c.setBackground(QColor(*f.rgb))
            lum = 0.299 * f.rgb[0] + 0.587 * f.rgb[1] + 0.114 * f.rgb[2]
            it_c.setForeground(QColor(15, 15, 18) if lum > 140 else QColor(245, 245, 250))
            it_td = QTableWidgetItem(f"{f.td_mm:.2f}")
            for c, item in enumerate((it_s, it_n, it_c, it_td)):
                if c in (0, 2):
                    item.setFlags(item.flags() ^ Qt.ItemFlag.ItemIsEditable)
                self.fil_table.setItem(r, c, item)

    def _edit_filament_color(self, row: int, col: int) -> None:
        if col != 2 or not (0 <= row < len(self.project.filaments)):
            return
        cur = QColor(*self.project.filaments[row].rgb)
        chosen = QColorDialog.getColor(cur, self, f"Scegli Colore Slot {row + 1}")
        if chosen.isValid():
            self._push_undo_snapshot()
            self.project.filaments[row].rgb = [chosen.red(), chosen.green(), chosen.blue()]
            self._refresh_filament_table()

    def _add_filament_slot(self) -> None:
        if len(self.project.filaments) >= 8:
            QMessageBox.information(self, "Limite Slot", "Anycubic Kobra 3 + 2x ACE Pro supporta massimo 8 filamenti.")
            return
        self._push_undo_snapshot()
        n = len(self.project.filaments) + 1
        self.project.filaments.append(FilamentSlotConfig(slot=n, name=f"PLA Custom {n}", rgb=[200, 200, 200], td_mm=2.0))
        self._refresh_filament_table()

    def _remove_filament_slot(self) -> None:
        if len(self.project.filaments) <= 1:
            return
        self._push_undo_snapshot()
        self.project.filaments.pop()
        self._refresh_filament_table()

    def _browse_model(self) -> None:
        p, _ = QFileDialog.getOpenFileName(self, "Seleziona Modello 3D", str(ROOT), "3D Models (*.stl *.obj *.3mf)")
        if p:
            self._handle_dropped_file(p)

    def _browse_image(self) -> None:
        p, _ = QFileDialog.getOpenFileName(self, "Seleziona Immagine", str(ROOT), "Images (*.png *.jpg *.jpeg)")
        if p:
            self._handle_dropped_file(p)

    def _load_initial_visuals(self) -> None:
        img_p = Path(self.project.image_path)
        if not img_p.is_absolute():
            img_p = ROOT / img_p
        if img_p.is_file():
            self.lbl_orig_img.setPixmap(QPixmap(str(img_p)).scaled(440, 560, Qt.AspectRatioMode.KeepAspectRatio))
        m_p = Path(self.project.model_path)
        if not m_p.is_absolute():
            m_p = ROOT / m_p
        if m_p.is_file():
            try:
                self.viewport3d.set_trimesh(trimesh.load(m_p), info_text=f"Modello: {m_p.name}")
            except Exception:
                pass

    def _on_new_project(self) -> None:
        self._push_undo_snapshot()
        self.project = StudioProject()
        self.project.filaments = StudioProject.default_vice_city_8slot().filaments[:2]
        self._sync_ui_from_project()

    def _on_load_demo(self) -> None:
        self._push_undo_snapshot()
        self.project = StudioProject.default_vice_city_8slot()
        self._sync_ui_from_project()
        self._load_initial_visuals()

    def _on_open_project(self) -> None:
        p, _ = QFileDialog.getOpenFileName(self, "Apri Progetto SurfaceForge", str(ROOT), "SurfaceForge Project (*.sfproj.json)")
        if not p:
            return
        try:
            self._push_undo_snapshot()
            self.project = StudioProject.load(p)
            self.current_project_path = Path(p)
            self._sync_ui_from_project()
            self._load_initial_visuals()
            self.statusBar().showMessage(f"Progetto caricato: {p}")
        except Exception as exc:
            QMessageBox.critical(self, "Errore Apertura", str(exc))

    def _on_save_project(self) -> None:
        self._sync_project_from_ui()
        p, _ = QFileDialog.getSaveFileName(self, "Salva Progetto SurfaceForge", str(ROOT / "examples" / "project.sfproj.json"), "SurfaceForge Project (*.sfproj.json)")
        if not p:
            return
        self.project.save(p)
        self.current_project_path = Path(p)
        self.statusBar().showMessage(f"Progetto salvato in: {p}")

    def _set_busy(self, busy: bool) -> None:
        self.btn_run_engine.setEnabled(not busy)
        self.btn_slice_offline.setEnabled(not busy)
        self.btn_cancel.setEnabled(busy)

    def _on_run_engine(self) -> None:
        self._push_undo_snapshot()
        self._last_exported_3mfs = []
        self._last_module_layouts = []
        self._last_preview_3mfs = []
        self._set_busy(True)
        self.progress.setValue(0)
        self._engine_worker = EngineRunWorker(self.project)
        self._engine_worker.progress.connect(self._on_worker_progress)
        self._engine_worker.finished_ok.connect(self._on_engine_finished)
        self._engine_worker.failed.connect(self._on_worker_error)
        self._engine_worker.cancelled.connect(self._on_worker_cancelled)
        self._engine_worker.start()

    def _on_slice_offline(self) -> None:
        if not self._last_exported_3mfs:
            p, _ = QFileDialog.getOpenFileName(self, "Seleziona 3MF da sliciare offline", str(ROOT / "evidence"), "3MF (*.3mf)")
            if not p:
                return
            targets: list[tuple[Path, dict | None]] = [(Path(p), None)]
            source_kind = "external_diagnostic_3mf"
        else:
            targets = [
                (Path(p), self._last_module_layouts[i] if i < len(self._last_module_layouts) else None)
                for i, p in enumerate(self._last_exported_3mfs)
            ]
            source_kind = "verified_session_export"
        self._sync_project_from_ui()
        self._set_busy(True)
        self.progress.setValue(0)
        self._slicer_worker = OfflineSlicerWorker(targets, self.project, source_kind=source_kind)
        self._slicer_worker.progress.connect(self._on_worker_progress)
        self._slicer_worker.finished_ok.connect(self._on_slicer_finished)
        self._slicer_worker.failed.connect(self._on_worker_error)
        self._slicer_worker.cancelled.connect(self._on_worker_cancelled)
        self._slicer_worker.start()

    def _on_cancel(self) -> None:
        if self._engine_worker and self._engine_worker.isRunning():
            self._engine_worker.cancel()
        if self._slicer_worker and self._slicer_worker.isRunning():
            self._slicer_worker.cancel()
        self.statusBar().showMessage(
            "Annullamento cooperativo richiesto (attesa completamento passo/subprocess corrente; nessun successo verrà emesso)..."
        )

    def _on_worker_cancelled(self) -> None:
        self._set_busy(False)
        from desktop.workers import OfflineSlicerWorker
        if not isinstance(self.sender(), OfflineSlicerWorker):
            self._last_exported_3mfs = []
            self._last_module_layouts = []
        self.progress.setValue(0)
        self.statusBar().showMessage("Operazione annullata cooperativamente dall'utente (nessun risultato emesso).")

    def _on_worker_progress(self, val: int, msg: str) -> None:
        self.progress.setValue(val)
        self.statusBar().showMessage(msg)

    def _on_engine_finished(self, res: dict) -> None:
        self._set_busy(False)
        is_functional = bool(res.get("is_functional_printable", False))

        self.lbl_orig_img.setPixmap(_np_to_pixmap(res["target_srgb"]))
        self.lbl_sim_img.setPixmap(_np_to_pixmap(res["simulated_srgb"]))
        self.viewport3d.set_uv_image(res["simulated_srgb"])
        self.viewport3d.set_mesh_data(
            res["pts_3d"],
            res["cols_3d"],
            res["nrms_3d"],
            info_text=f"Studio v{STUDIO_VERSION} ({res['engine_used']}) | ΔE2000={res['metrics']['mean_delta_e_2000']:.2f} | SSIM={res['metrics']['ssim']:.3f}",
        )
        self.viewport3d.set_material_layers(res.get("material_layers", {}), protected_points=res.get("protected_pts"))

        if not is_functional:
            self._last_exported_3mfs = []
            self._last_module_layouts = []
            self._last_preview_3mfs = list(res.get("exported_3mf", []))
            rep_txt = (
                f"=== ANTEPRIMA OTTICA NON-FUNZIONALE (NON VALIDATA / NON STAMPABILE) ===\n"
                f"Engine: {res['engine_used']} ({res['elapsed_s']} s)\n"
                f"AVVISO: Le clip posteriori e gli spessori strutturali NON sono preservati.\n"
                f"Collisioni & Conservazione Volume:\n{json.dumps(res.get('collision_audit', {}), indent=2)}\n\n"
                f"Metriche Ottiche (simulated):\n{json.dumps(res['metrics'], indent=2)}\n\n"
                f"3MF Anteprima Non-Funzionale:\n" + "\n".join(self._last_preview_3mfs)
            )
            self.txt_report.setPlainText(rep_txt)
            self.statusBar().showMessage("Anteprima non-funzionale completata (NON validata per stampa funzionale).")
            return

        self._last_exported_3mfs = list(res["exported_3mf"])
        self._last_module_layouts = list(res.get("split_summary", {}).get("modules", []))
        self._last_preview_3mfs = []
        self.project.last_metrics = res["metrics"]
        self.project.last_collision_audit = res.get("collision_audit", {})
        self.project.last_thickness_audit = res.get("thickness_audit", {})
        self._write_autosave()

        rep_txt = (
            f"=== REPORT VERIFICA FUNZIONALE ({res['elapsed_s']} s | {res['engine_used']}) ===\n"
            f"Collisioni & Conservazione Volume:\n{json.dumps(res.get('collision_audit', {}), indent=2)}\n\n"
            f"Spessori & Pareti Sottili:\n{json.dumps(res.get('thickness_audit', {}), indent=2)}\n\n"
            f"Metriche Ottiche (simulated):\n{json.dumps(res['metrics'], indent=2)}\n\n"
            f"3MF Esportati:\n" + "\n".join(res["exported_3mf"])
        )
        self.txt_report.setPlainText(rep_txt)
        LOGGER.info("Engine completato in %.2fs -> %s", res["elapsed_s"], self._last_exported_3mfs)
        self.statusBar().showMessage(f"Esportazione non-distruttiva completata in {res['elapsed_s']} s.")

    def _on_slicer_finished(self, res: dict) -> None:
        self._set_busy(False)
        self.project.last_slicer_report = {k: v for k, v in res.items() if k != "per_extruder_model_net"}
        self._write_autosave()
        n_mod = int(res.get("module_count", 1))
        t_tot = str(res.get("total_time_normal", res.get("time_normal", "UNKNOWN")))
        t_status = str(res.get("time_estimate_status", "UNKNOWN"))
        g_tot = res.get("total_slicer_filament_g")
        swaps_tot = res.get("tool_changes")
        source_kind = str(res.get("source_kind", "external_diagnostic_3mf"))
        origin_label = (
            "EXPORT VERIFICATO SESSIONE"
            if source_kind == "verified_session_export"
            else "DIAGNOSTICO ESTERNO (NON VALIDATO COME EXPORT CORRENTE)"
        )
        per_mod_lines = [
            f"  - Modulo {m.get('module_index')}: {Path(str(m.get('threemf', ''))).name} | "
            f"tempo stimato={m.get('time_normal', 'UNKNOWN')} ({m.get('estimated_time_status', 'UNKNOWN')}) | "
            f"slot modello={m.get('actual_model_extruded_slots')}"
            for m in (res.get("modules") or [])
        ]
        summary_hdr = (
            f"=== SLICING OFFLINE ANYCUBIC ({origin_label}) ===\n"
            f"Moduli: {n_mod} | Tempo totale stimato slicer (NON misurato): {t_tot} [{t_status}]\n"
            f"Filamento totale stimato: {g_tot} g | Cambi colore totali: {swaps_tot}\n"
            + ("\n".join(per_mod_lines) + "\n" if per_mod_lines else "")
        )
        prev = self.txt_report.toPlainText()
        self.txt_report.setPlainText(
            prev + "\n\n" + summary_hdr + json.dumps(res, indent=2)
        )
        LOGGER.info(
            "Slicing offline OK [%s] (%d mod): stimato %s (%sg)",
            source_kind,
            n_mod,
            t_tot,
            g_tot,
        )
        self.statusBar().showMessage(
            f"Slicing offline OK ({n_mod} mod | stimato slicer non misurato: {t_tot} | {g_tot} g)"
        )

    def _on_worker_error(self, msg: str) -> None:
        self._set_busy(False)
        self._last_exported_3mfs = []
        self._last_module_layouts = []
        self.progress.setValue(0)
        LOGGER.error("Errore worker: %s", msg)
        if os.environ.get("SURFACEFORGE_NO_DIALOGS") != "1":
            QMessageBox.critical(self, "Errore SurfaceForge", msg)
        self.statusBar().showMessage("Operazione interrotta con errore.")
