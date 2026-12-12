"""Main window for SurfaceForge Studio v0.2 Alpha (PySide6 GUI + Non-Destructive Engine)."""

from __future__ import annotations

import gc
import json
import logging
import os
from pathlib import Path
import numpy as np
from PySide6.QtCore import QSettings, Qt, QTimer
from PySide6.QtGui import QAction, QColor, QIcon, QImage, QKeySequence, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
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
from desktop.build_info import get_build_metadata
from desktop.calibration_tab import CalibrationTabWidget
from desktop.project_io import DecorRegionProjectConfig, FilamentSlotConfig, StudioProject
from desktop.runtime_paths import (
    get_autosave_path,
    get_default_exports_dir,
    get_user_data_dir,
    resolve_output_dir,
    resolve_resource_path,
)
from desktop.viewport3d import Viewport3DWidget
from desktop.workers import (
    EngineRunWorker,
    MeshPrepWorker,
    OfflineSlicerWorker,
    OptionalPlateSplitWorker,
    ParetoBenchmarkWorker,
    resolve_project_printer_profile,
)
from engine.compute.gpu_backend import detect_compute_devices
from engine.compute.resource_monitor import (
    ResourceBudget,
    read_gpu_memory_mb,
    read_process_memory_mb,
    read_process_tree_memory_mb,
    read_system_memory_gb,
    trim_process_working_set_best_effort,
)
from engine.geometry.raycast_accel import SharedMeshRaycaster
from engine.geometry.surface_selection import (
    clear_mesh_selection_index_cache,
    compute_mesh_identity,
    select_faces_by_axis,
)
from engine.optics.quality_presets import get_quality_preset
from engine.optics.smart_hybrid import SMART_HYBRID_CANDIDATES
from engine.printability.printer_profile import BUILTIN_PRINTER_PROFILES

LOGGER = logging.getLogger("surfaceforge.studio")

_SMART_PROFILE_ITEMS = [
    ("SMART_QUALITY", "SMART_QUALITY (Consigliato)"),
    ("SMART_BALANCED", "SMART_BALANCED (Avviso sfondo)"),
    ("SMART_FAST", "SMART_FAST (Avviso sfondo)"),
    ("P0_BASELINE", "P0_BASELINE (Riferimento)"),
    ("CUSTOM", "CUSTOM (Peso manuale)"),
]


class _ScaledPixmapLabel(QLabel):
    """QLabel that keeps an unscaled source QPixmap and rescales smoothly inside splitters."""

    def __init__(self, text: str = "", parent: QWidget | None = None) -> None:
        super().__init__(text, parent)
        self._src_pixmap: QPixmap | None = None
        self.setMinimumSize(140, 140)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)

    def setPixmap(self, pixmap: QPixmap) -> None:  # noqa: N802
        self._src_pixmap = QPixmap(pixmap) if pixmap is not None and not pixmap.isNull() else None
        self._apply_scaled()

    def _apply_scaled(self) -> None:
        if self._src_pixmap is None or self._src_pixmap.isNull():
            return
        w = max(80, self.width() - 8)
        h = max(80, self.height() - 8)
        scaled = self._src_pixmap.scaled(
            w,
            h,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        super().setPixmap(scaled)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._apply_scaled()


def _np_to_pixmap(arr: np.ndarray, max_w: int | None = None, max_h: int | None = None) -> QPixmap:
    u8 = np.round(np.flipud(np.clip(arr, 0.0, 1.0)) * 255.0).astype(np.uint8)
    h, w, _ = u8.shape
    qimg = QImage(u8.data, w, h, w * 3, QImage.Format.Format_RGB888).copy()
    pix = QPixmap.fromImage(qimg)
    if max_w is not None and max_h is not None:
        return pix.scaled(max_w, max_h, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
    return pix


class MainWindow(QMainWindow):
    """SurfaceForge Studio v0.2 Beta Candidate Main Window."""

    def __init__(self, initial_project: StudioProject | None = None) -> None:
        super().__init__()
        self.build_meta = get_build_metadata()
        self.setWindowTitle(
            f"NoLimits3D SurfaceForge Studio v{STUDIO_VERSION} (Core {__version__} · build {self.build_meta['build_sha']})"
        )
        icon_p = resolve_resource_path("desktop/assets/surfaceforge_icon.ico")
        if icon_p.is_file():
            self.setWindowIcon(QIcon(str(icon_p)))
        self.resize(1380, 880)
        self.setAcceptDrops(True)

        self.project = initial_project or StudioProject.default_vice_city_8slot()
        self.current_project_path: Path | None = None
        self._engine_worker: EngineRunWorker | None = None
        self._mesh_prep_worker: MeshPrepWorker | None = None
        self._slicer_worker: OfflineSlicerWorker | None = None
        self._pareto_worker: ParetoBenchmarkWorker | None = None
        self._split_worker: OptionalPlateSplitWorker | None = None
        self._last_nd_result = None
        self._last_part_tolerances: dict[str, float] = {}
        self._loaded_mesh: trimesh.Trimesh | None = None
        self._loaded_raycaster: SharedMeshRaycaster | None = None
        self._loaded_model_path: Path | None = None
        self._pending_model_path: Path | None = None
        self._last_failed_model_msg: str = ""
        self._last_failed_diagnostic: dict | None = None
        self._native_state_tainted: bool = False
        self._last_crash_diagnostic_path: Path | None = None
        self._last_worker_isolation_mode: str = ""
        self._active_region_idx: int = 0 if self.project.decor_regions else -1
        self._syncing_region_ui = False
        self._last_exported_3mfs: list[str] = []
        self._last_module_layouts: list[dict] = []
        self._last_preview_3mfs: list[str] = []
        self._undo_stack: list[dict] = []
        self._redo_stack: list[dict] = []
        self._suppress_history = False
        self._fullscreen_3d = False
        self._saved_splitter_sizes: list[int] | None = None
        self._hw_devices = detect_compute_devices()

        self._apply_dark_theme()
        self._build_menu()
        self._build_layout()
        self._restore_layout()
        self._sync_ui_from_project()
        self._load_initial_visuals()
        self._push_undo_snapshot()

        self._hw_timer = QTimer(self)
        self._hw_timer.setInterval(1500)
        self._hw_timer.timeout.connect(self._refresh_hw_telemetry)
        self._hw_timer.start()
        self._refresh_hw_telemetry()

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
        act_demo = QAction("Carica Demo Guscio Curvo 8-Slot", self)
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

        # Guided 5-step workflow bar
        step_bar = QHBoxLayout()
        step_bar.setContentsMargins(0, 0, 0, 2)
        self._step_labels: list[QLabel] = []
        for idx_s, step_title in enumerate((
            "1. Importa Mesh",
            "2. Seleziona Superficie",
            "3. Immagine & Live",
            "4. Genera Solidi",
            "5. Esporta / Split",
        )):
            lbl_s = QLabel(step_title)
            lbl_s.setAlignment(Qt.AlignmentFlag.AlignCenter)
            lbl_s.setStyleSheet(
                "background-color: #1e293b; color: #94a3b8; border: 1px solid #334155; "
                "border-radius: 4px; padding: 3px 8px; font-size: 11px; font-weight: 600;"
            )
            self._step_labels.append(lbl_s)
            step_bar.addWidget(lbl_s, 1)
            if idx_s < 4:
                arr_lbl = QLabel("→")
                arr_lbl.setStyleSheet("color: #475569; font-weight: bold;")
                step_bar.addWidget(arr_lbl)
        root_lay.addLayout(step_bar)

        top_bar = QHBoxLayout()
        self.btn_run_engine = QPushButton("Genera + Esporta 3MF")
        self.btn_run_engine.setObjectName("primaryBtn")
        self.btn_run_engine.clicked.connect(self._on_run_engine)
        self.btn_split_plates = QPushButton("Prepara Piatti / Split (Opzionale)")
        self.btn_split_plates.setEnabled(False)
        self.btn_split_plates.setToolTip("Suddivide l'ultima decorazione non-distruttiva valida sui piatti della stampante selezionata.")
        self.btn_split_plates.clicked.connect(self._on_split_plates)
        self.btn_slice_offline = QPushButton("Slice Offline Anycubic 8-Color")
        self.btn_slice_offline.clicked.connect(self._on_slice_offline)
        self.btn_cancel = QPushButton("Annulla")
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self._on_cancel)
        self.btn_fullscreen_3d = QPushButton("Schermo Intero 3D (F11)")
        self.btn_fullscreen_3d.setCheckable(True)
        self.btn_fullscreen_3d.setShortcut(QKeySequence("F11"))
        self.btn_fullscreen_3d.toggled.connect(self._toggle_fullscreen_3d)
        self.btn_reset_layout = QPushButton("Ripristina Layout")
        self.btn_reset_layout.clicked.connect(self.reset_layout)
        self.progress = QProgressBar()
        self.progress.setMaximumHeight(18)
        self.progress.setValue(0)
        top_bar.addWidget(self.btn_run_engine)
        top_bar.addWidget(self.btn_split_plates)
        top_bar.addWidget(self.btn_slice_offline)
        top_bar.addWidget(self.btn_cancel)
        top_bar.addWidget(self.btn_fullscreen_3d)
        top_bar.addWidget(self.btn_reset_layout)
        top_bar.addWidget(self.progress, 1)
        root_lay.addLayout(top_bar)

        self.main_splitter = QSplitter(Qt.Orientation.Horizontal)
        self.main_splitter.setChildrenCollapsible(True)
        self.main_splitter.setHandleWidth(6)
        root_lay.addWidget(self.main_splitter, 1)

        self.left_tabs = QTabWidget()
        self.left_tabs.setMinimumWidth(240)
        self.left_tabs.setMaximumWidth(16777215)
        self.left_tabs.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)
        self.main_splitter.addWidget(self.left_tabs)

        # Tab 1: Modello 3D, Superfici & Artwork (dentro QScrollArea)
        tab_geom_scroll = QScrollArea()
        tab_geom_scroll.setWidgetResizable(True)
        tab_geom = QWidget()
        g_lay = QVBoxLayout(tab_geom)
        gb_m = QGroupBox("Modello 3D (STL / OBJ / 3MF — Qualsiasi Dimensione)")
        fm_m = QFormLayout(gb_m)
        self.ed_model = QLineEdit()
        btn_bm = QPushButton("Sfoglia...")
        btn_bm.clicked.connect(self._browse_model)
        row_m = QHBoxLayout()
        row_m.addWidget(self.ed_model, 1)
        row_m.addWidget(btn_bm)
        self.lbl_mesh_info = QLabel("Dimensioni CAD: - | Identità SHA256: -")
        self.lbl_mesh_info.setStyleSheet("color: #93c5fd; font-size: 11px;")
        self.cb_axis = QComboBox()
        self.cb_axis.addItems(["+Z", "+X", "-Z", "-X", "+Y", "-Y", "cylindrical_radial"])
        self.btn_select_by_axis = QPushButton("Seleziona per Asse (Shortcut)")
        self.btn_select_by_axis.setToolTip("Popola o aggiorna la regione attiva selezionando le facce orientate lungo l'asse scelto.")
        self.btn_select_by_axis.clicked.connect(self._on_select_faces_by_axis)
        row_ax = QHBoxLayout()
        row_ax.addWidget(self.cb_axis, 1)
        row_ax.addWidget(self.btn_select_by_axis)
        self.sp_res_mm_px = QDoubleSpinBox()
        self.sp_res_mm_px.setRange(0.0, 5.0)
        self.sp_res_mm_px.setSingleStep(0.1)
        self.sp_res_mm_px.setSpecialValueText("Auto (Griglia base)")
        self.sp_res_mm_px.setValue(0.0)
        self.sp_ram_budget_mb = QSpinBox()
        self.sp_ram_budget_mb.setRange(256, 32768)
        self.sp_ram_budget_mb.setSingleStep(256)
        self.sp_ram_budget_mb.setValue(2048)
        fm_m.addRow("Mesh:", row_m)
        fm_m.addRow("Info CAD:", self.lbl_mesh_info)
        fm_m.addRow("Shortcut Asse:", row_ax)
        fm_m.addRow("Risoluzione (mm/px):", self.sp_res_mm_px)
        fm_m.addRow("Budget RAM (MB):", self.sp_ram_budget_mb)
        g_lay.addWidget(gb_m)

        gb_reg = QGroupBox("Regioni Selezionate 3D & Grafica Indipendente")
        reg_lay = QVBoxLayout(gb_reg)
        self.lbl_region_hint = QLabel("Clicca sul modello 3D con Patch Curva / Triangolo / Pennello / Lazo per selezionare.")
        self.lbl_region_hint.setWordWrap(True)
        self.lbl_region_hint.setStyleSheet("color: #a5b4fc; font-size: 11px;")
        reg_lay.addWidget(self.lbl_region_hint)
        self.lbl_selection_coverage = QLabel("Copertura selezione: 0 facce | 0.0 mm² (0.00%) — seleziona una superficie 3D.")
        self.lbl_selection_coverage.setWordWrap(True)
        self.lbl_selection_coverage.setStyleSheet(
            "color: #fbbf24; background-color: #1f2432; border: 1px solid #475569; "
            "border-radius: 4px; padding: 4px 6px; font-size: 11px;"
        )
        reg_lay.addWidget(self.lbl_selection_coverage)
        self.tbl_decor_regions = QTableWidget(0, 4)
        self.tbl_decor_regions.setHorizontalHeaderLabels(["Regione", "Facce", "Proiezione", "Grafica / Fit"])
        self.tbl_decor_regions.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.tbl_decor_regions.setMaximumHeight(115)
        self.tbl_decor_regions.itemSelectionChanged.connect(self._on_decor_region_table_selected)
        reg_lay.addWidget(self.tbl_decor_regions)
        reg_btns = QHBoxLayout()
        self.btn_add_decor_region = QPushButton("+ Regione")
        self.btn_add_decor_region.clicked.connect(self._on_add_decor_region)
        self.btn_rem_decor_region = QPushButton("- Rimuovi")
        self.btn_rem_decor_region.clicked.connect(self._on_remove_decor_region)
        self.btn_clear_decor_regions = QPushButton("Pulisci Tutte")
        self.btn_clear_decor_regions.clicked.connect(self._on_clear_decor_regions)
        reg_btns.addWidget(self.btn_add_decor_region)
        reg_btns.addWidget(self.btn_rem_decor_region)
        reg_btns.addWidget(self.btn_clear_decor_regions)
        reg_lay.addLayout(reg_btns)
        ov_row = QHBoxLayout()
        ov_row.addWidget(QLabel("Sovrapposizione Regioni:"))
        self.cb_overlap_policy = QComboBox()
        self.cb_overlap_policy.addItem("Rifiuta overlap (fail-closed)", userData="reject")
        self.cb_overlap_policy.addItem("Priorità ordine regione", userData="priority")
        ov_row.addWidget(self.cb_overlap_policy, 1)
        reg_lay.addLayout(ov_row)
        g_lay.addWidget(gb_reg)

        gb_i = QGroupBox("Immagine & Trasformazione Regione Attiva (Anteprima Live 3D)")
        fm_i = QFormLayout(gb_i)
        self.ed_image = QLineEdit()
        self.ed_image.editingFinished.connect(self._on_active_region_params_changed)
        btn_bi = QPushButton("Sfoglia...")
        btn_bi.clicked.connect(self._browse_image)
        row_i = QHBoxLayout()
        row_i.addWidget(self.ed_image, 1)
        row_i.addWidget(btn_bi)
        self.cb_proj_mode = QComboBox()
        self.cb_proj_mode.addItems(["auto", "planar_local", "cylindrical_local"])
        self.cb_proj_mode.currentTextChanged.connect(self._on_active_region_params_changed)
        self.cb_fit_mode = QComboBox()
        self.cb_fit_mode.addItems(["contain", "cover", "stretch"])
        self.cb_fit_mode.currentTextChanged.connect(self._on_active_region_params_changed)
        self.sp_off_x = QDoubleSpinBox()
        self.sp_off_x.setRange(-2.0, 2.0)
        self.sp_off_x.setSingleStep(0.05)
        self.sp_off_x.valueChanged.connect(self._on_active_region_params_changed)
        self.sp_off_y = QDoubleSpinBox()
        self.sp_off_y.setRange(-2.0, 2.0)
        self.sp_off_y.setSingleStep(0.05)
        self.sp_off_y.valueChanged.connect(self._on_active_region_params_changed)
        self.sp_scale = QDoubleSpinBox()
        self.sp_scale.setRange(0.1, 5.0)
        self.sp_scale.setSingleStep(0.05)
        self.sp_scale.setValue(1.0)
        self.sp_scale.valueChanged.connect(self._on_active_region_params_changed)
        self.sp_rot = QDoubleSpinBox()
        self.sp_rot.setRange(-180.0, 360.0)
        self.sp_rot.setSingleStep(5.0)
        self.sp_rot.valueChanged.connect(self._on_active_region_params_changed)
        crop_row = QHBoxLayout()
        self.sp_crop_u0 = QDoubleSpinBox(); self.sp_crop_u0.setRange(0.0, 0.99); self.sp_crop_u0.setSingleStep(0.05); self.sp_crop_u0.setValue(0.0)
        self.sp_crop_v0 = QDoubleSpinBox(); self.sp_crop_v0.setRange(0.0, 0.99); self.sp_crop_v0.setSingleStep(0.05); self.sp_crop_v0.setValue(0.0)
        self.sp_crop_u1 = QDoubleSpinBox(); self.sp_crop_u1.setRange(0.01, 1.0); self.sp_crop_u1.setSingleStep(0.05); self.sp_crop_u1.setValue(1.0)
        self.sp_crop_v1 = QDoubleSpinBox(); self.sp_crop_v1.setRange(0.01, 1.0); self.sp_crop_v1.setSingleStep(0.05); self.sp_crop_v1.setValue(1.0)
        for lbl_c, sp_c in (("U0", self.sp_crop_u0), ("V0", self.sp_crop_v0), ("U1", self.sp_crop_u1), ("V1", self.sp_crop_v1)):
            sp_c.valueChanged.connect(self._on_active_region_params_changed)
            crop_row.addWidget(QLabel(lbl_c))
            crop_row.addWidget(sp_c)
        fm_i.addRow("Immagine:", row_i)
        fm_i.addRow("Proiezione UV:", self.cb_proj_mode)
        fm_i.addRow("Adattamento (Fit):", self.cb_fit_mode)
        fm_i.addRow("Offset X norm:", self.sp_off_x)
        fm_i.addRow("Offset Y norm:", self.sp_off_y)
        fm_i.addRow("Scala:", self.sp_scale)
        fm_i.addRow("Rotazione (deg):", self.sp_rot)
        fm_i.addRow("Crop UV:", crop_row)
        g_lay.addWidget(gb_i)

        gb_roi = QGroupBox("Zone Alta Definizione — ROI Esplicita SMART HYBRID")
        roi_lay = QVBoxLayout(gb_roi)
        self.lbl_roi_status = QLabel("Nessuna ROI (ottimizzazione UNIFORME su tutta la superficie)")
        roi_lay.addWidget(self.lbl_roi_status)
        r_coords = QHBoxLayout()
        self.sp_roi_u0 = QDoubleSpinBox(); self.sp_roi_u0.setRange(0.0, 1.0); self.sp_roi_u0.setSingleStep(0.05); self.sp_roi_u0.setValue(0.25)
        self.sp_roi_v0 = QDoubleSpinBox(); self.sp_roi_v0.setRange(0.0, 1.0); self.sp_roi_v0.setSingleStep(0.05); self.sp_roi_v0.setValue(0.25)
        self.sp_roi_u1 = QDoubleSpinBox(); self.sp_roi_u1.setRange(0.0, 1.0); self.sp_roi_u1.setSingleStep(0.05); self.sp_roi_u1.setValue(0.75)
        self.sp_roi_v1 = QDoubleSpinBox(); self.sp_roi_v1.setRange(0.0, 1.0); self.sp_roi_v1.setSingleStep(0.05); self.sp_roi_v1.setValue(0.75)
        for lbl_t, sp_w in (("U0:", self.sp_roi_u0), ("V0:", self.sp_roi_v0), ("U1:", self.sp_roi_u1), ("V1:", self.sp_roi_v1)):
            r_coords.addWidget(QLabel(lbl_t))
            r_coords.addWidget(sp_w)
        roi_lay.addLayout(r_coords)
        r_btns = QHBoxLayout()
        self.btn_add_roi_rect = QPushButton("+ ROI Rect")
        self.btn_add_roi_rect.clicked.connect(self._on_add_roi_rect)
        self.btn_rem_roi = QPushButton("- Rimuovi ROI")
        self.btn_rem_roi.clicked.connect(self._on_remove_roi)
        self.btn_clear_roi = QPushButton("Pulisci (Uniforme)")
        self.btn_clear_roi.clicked.connect(self._on_clear_rois)
        r_btns.addWidget(self.btn_add_roi_rect)
        r_btns.addWidget(self.btn_rem_roi)
        r_btns.addWidget(self.btn_clear_roi)
        roi_lay.addLayout(r_btns)
        self.roi_table = QTableWidget(0, 3)
        self.roi_table.setHorizontalHeaderLabels(["Nome", "Forma", "Coordinate UV [0..1]"])
        self.roi_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.roi_table.setMaximumHeight(100)
        roi_lay.addWidget(self.roi_table)
        g_lay.addWidget(gb_roi)
        g_lay.addStretch()
        tab_geom_scroll.setWidget(tab_geom)
        self.left_tabs.addTab(tab_geom_scroll, "1. Modello & Superfici")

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
        btn_sugg_f = QPushButton("Suggerisci Palette da Immagine...")
        btn_sugg_f.clicked.connect(self._suggest_palette_for_active_image)
        row_fbtn.addWidget(btn_add_f)
        row_fbtn.addWidget(btn_rem_f)
        row_fbtn.addWidget(btn_sugg_f)
        f_lay.addLayout(row_fbtn)
        self.left_tabs.addTab(tab_fil, "2. Filamenti")

        # Tab 3: Preset Qualità, Stampante & Slicer
        tab_opt_scroll = QScrollArea()
        tab_opt_scroll.setWidgetResizable(True)
        tab_opt = QWidget()
        o_lay = QVBoxLayout(tab_opt)
        gb_opt = QGroupBox("Motore Non-Distruttivo, Export & Profilo Stampante")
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
            "smart_hybrid",
            "hybrid_adaptive_roi",
            "direct_bg_optical_roi",
            "hybrid",
            "optical_conformal",
            "direct",
        ])
        self.cb_smart_profile = QComboBox()
        for code, label in _SMART_PROFILE_ITEMS:
            self.cb_smart_profile.addItem(label, userData=code)
        self.cb_smart_profile.currentIndexChanged.connect(self._on_smart_profile_changed)
        self.lbl_smart_profile_hint = QLabel()
        self.lbl_smart_profile_hint.setWordWrap(True)
        self.sp_swap_weight = QDoubleSpinBox()
        self.sp_swap_weight.setRange(0.0, 6.0)
        self.sp_swap_weight.setSingleStep(0.1)
        self.sp_swap_weight.setValue(1.2)
        self.cb_nozzle = QComboBox()
        self.cb_nozzle.addItems(["0.40 mm (Ugello standard)", "0.20 mm (Dettaglio)"])
        self.cb_lh = QComboBox()
        self.cb_lh.addItems(["0.12 mm", "0.08 mm", "0.16 mm", "0.10 mm"])
        self.cb_infill = QComboBox()
        self.cb_infill.addItems(["25%", "15%", "100%"])

        self.cb_export_mode = QComboBox()
        self.cb_export_mode.addItem("Integrale (Scala Originale — Senza Vincoli Piatto)", userData="integral")
        self.cb_export_mode.addItem("Preparazione Piatti (Split per Stampante)", userData="split_for_printer")
        self.cb_export_mode.currentIndexChanged.connect(self._on_export_mode_changed)

        self.chk_split = QCheckBox("Split automatico stampante su workflow legacy senza regioni")
        self.chk_split.setChecked(True)

        self.cb_printer_profile = QComboBox()
        for p_name in BUILTIN_PRINTER_PROFILES:
            self.cb_printer_profile.addItem(p_name, userData=p_name)
        self.cb_printer_profile.addItem("Custom (Dimensioni Manuali)", userData="Custom")
        self.cb_printer_profile.currentIndexChanged.connect(self._on_printer_profile_changed)

        bed_grid = QGridLayout()
        bed_grid.setContentsMargins(0, 0, 0, 0)
        self.sp_bed_x = QDoubleSpinBox(); self.sp_bed_x.setRange(50.0, 2000.0); self.sp_bed_x.setValue(250.0); self.sp_bed_x.setSuffix(" mm"); self.sp_bed_x.setMinimumWidth(88)
        self.sp_bed_y = QDoubleSpinBox(); self.sp_bed_y.setRange(50.0, 2000.0); self.sp_bed_y.setValue(250.0); self.sp_bed_y.setSuffix(" mm"); self.sp_bed_y.setMinimumWidth(88)
        self.sp_bed_z = QDoubleSpinBox(); self.sp_bed_z.setRange(50.0, 2000.0); self.sp_bed_z.setValue(250.0); self.sp_bed_z.setSuffix(" mm"); self.sp_bed_z.setMinimumWidth(88)
        self.sp_bed_border = QDoubleSpinBox(); self.sp_bed_border.setRange(0.0, 25.0); self.sp_bed_border.setValue(2.5); self.sp_bed_border.setSuffix(" mm"); self.sp_bed_border.setMinimumWidth(88)
        bed_grid.addWidget(QLabel("X:"), 0, 0); bed_grid.addWidget(self.sp_bed_x, 0, 1)
        bed_grid.addWidget(QLabel("Y:"), 0, 2); bed_grid.addWidget(self.sp_bed_y, 0, 3)
        bed_grid.addWidget(QLabel("Z:"), 1, 0); bed_grid.addWidget(self.sp_bed_z, 1, 1)
        bed_grid.addWidget(QLabel("Marg:"), 1, 2); bed_grid.addWidget(self.sp_bed_border, 1, 3)

        self.ed_outdir = QLineEdit()

        self.cb_compute_backend = QComboBox()
        self.cb_compute_backend.addItem("Auto (GPU sopra soglia / CPU leggero)", userData="gpu_auto")
        self.cb_compute_backend.addItem("Forza GPU OpenGL 4.3 Compute (RTX)", userData="gpu_force")
        self.cb_compute_backend.addItem("Solo CPU (NumPy Multicore)", userData="cpu_numpy")
        self.cb_compute_backend.currentIndexChanged.connect(lambda _idx: self._refresh_hw_telemetry())

        budget_grid = QGridLayout()
        budget_grid.setContentsMargins(0, 0, 0, 0)
        self.sp_ram_preview_gb = QDoubleSpinBox(); self.sp_ram_preview_gb.setRange(2.0, 64.0); self.sp_ram_preview_gb.setValue(8.0); self.sp_ram_preview_gb.setSuffix(" GB"); self.sp_ram_preview_gb.setMinimumWidth(84)
        self.sp_ram_final_gb = QDoubleSpinBox(); self.sp_ram_final_gb.setRange(4.0, 64.0); self.sp_ram_final_gb.setValue(16.0); self.sp_ram_final_gb.setSuffix(" GB"); self.sp_ram_final_gb.setMinimumWidth(84)
        self.sp_ram_min_free_gb = QDoubleSpinBox(); self.sp_ram_min_free_gb.setRange(1.0, 32.0); self.sp_ram_min_free_gb.setValue(6.0); self.sp_ram_min_free_gb.setSuffix(" GB"); self.sp_ram_min_free_gb.setMinimumWidth(84)
        self.sp_vram_budget_gb = QDoubleSpinBox(); self.sp_vram_budget_gb.setRange(1.0, 32.0); self.sp_vram_budget_gb.setValue(6.0); self.sp_vram_budget_gb.setSuffix(" GB"); self.sp_vram_budget_gb.setMinimumWidth(84)
        budget_grid.addWidget(QLabel("Prev:"), 0, 0); budget_grid.addWidget(self.sp_ram_preview_gb, 0, 1)
        budget_grid.addWidget(QLabel("Max:"), 0, 2); budget_grid.addWidget(self.sp_ram_final_gb, 0, 3)
        budget_grid.addWidget(QLabel("Libera≥:"), 1, 0); budget_grid.addWidget(self.sp_ram_min_free_gb, 1, 1)
        budget_grid.addWidget(QLabel("VRAM:"), 1, 2); budget_grid.addWidget(self.sp_vram_budget_gb, 1, 3)

        fm_opt.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        fm_opt.addRow("Preset Qualità:", self.cb_preset)
        fm_opt.addRow(self.chk_nondestructive)
        fm_opt.addRow("Parete minima (mm):", self.sp_min_wall)
        fm_opt.addRow("Modalità Ottica:", self.cb_mode)
        fm_opt.addRow("Backend Calcolo:", self.cb_compute_backend)
        fm_opt.addRow("Budget RAM / VRAM:", budget_grid)
        fm_opt.addRow("Profilo SMART HYBRID:", self.cb_smart_profile)
        fm_opt.addRow("", self.lbl_smart_profile_hint)
        fm_opt.addRow("Peso Riduzione Cambi (SMART):", self.sp_swap_weight)
        fm_opt.addRow("Ugello:", self.cb_nozzle)
        fm_opt.addRow("Altezza Layer:", self.cb_lh)
        fm_opt.addRow("Infill Strutturale:", self.cb_infill)
        fm_opt.addRow("Modalità Export 3MF:", self.cb_export_mode)
        fm_opt.addRow(self.chk_split)
        fm_opt.addRow("Profilo Stampante (Split):", self.cb_printer_profile)
        fm_opt.addRow("Volume Piatto:", bed_grid)
        fm_opt.addRow("Cartella Export 3MF:", self.ed_outdir)
        self.btn_compare_pareto = QPushButton("Confronta Pareto SMART HYBRID vs Baseline P0")
        self.btn_compare_pareto.clicked.connect(self._on_compare_pareto)
        fm_opt.addRow(self.btn_compare_pareto)
        o_lay.addWidget(gb_opt)

        gb_rep = QGroupBox("Report Verifica Funzionale, Geometria & Slicing Offline")
        r_lay = QVBoxLayout(gb_rep)
        self.txt_report = QTextEdit()
        self.txt_report.setReadOnly(True)
        self.txt_report.setMinimumHeight(200)
        r_lay.addWidget(self.txt_report)
        o_lay.addWidget(gb_rep, 1)
        tab_opt_scroll.setWidget(tab_opt)
        self.left_tabs.addTab(tab_opt_scroll, "3. Qualità & Risorse")

        # Right Workspace Tabs
        self.right_tabs = QTabWidget()
        self.right_tabs.setMinimumWidth(320)
        self.main_splitter.addWidget(self.right_tabs)
        self.main_splitter.setStretchFactor(0, 0)
        self.main_splitter.setStretchFactor(1, 1)
        self.main_splitter.setSizes([430, 950])

        self.viewport3d = Viewport3DWidget()
        self.viewport3d.file_dropped.connect(self._handle_dropped_file)
        self.viewport3d.image_transform_changed.connect(self._on_viewport_image_transform)
        self.viewport3d.roi_regions_changed.connect(self._on_viewport_roi_changed)
        self.viewport3d.region_faces_picked.connect(self._on_viewport_region_faces_picked)
        self.right_tabs.addTab(self.viewport3d, "Anteprima 3D Non-Distruttiva")

        cmp_widget = QWidget()
        c_lay = QVBoxLayout(cmp_widget)
        c_lay.setContentsMargins(4, 4, 4, 4)
        self.compare_splitter = QSplitter(Qt.Orientation.Horizontal)
        self.compare_splitter.setHandleWidth(6)
        self.lbl_orig_img = _ScaledPixmapLabel("Originale")
        self.lbl_orig_img.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_orig_img.setStyleSheet("background-color: #111622; border: 1px solid #2b3344; border-radius: 4px;")
        self.lbl_sim_img = _ScaledPixmapLabel("Risultato SurfaceForge")
        self.lbl_sim_img.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_sim_img.setStyleSheet("background-color: #111622; border: 1px solid #2b3344; border-radius: 4px;")
        self.compare_splitter.addWidget(self.lbl_orig_img)
        self.compare_splitter.addWidget(self.lbl_sim_img)
        self.compare_splitter.setSizes([460, 460])
        c_lay.addWidget(self.compare_splitter, 1)
        self.right_tabs.addTab(cmp_widget, "Confronto Originale / Risultato")

        self.calibration_tab = CalibrationTabWidget()
        self.right_tabs.addTab(self.calibration_tab, "Database Filamenti & Calibrazione")

        self.lbl_hw_telemetry = QLabel("RAM App: - | Libera: - | VRAM: - | Backend: -")
        self.lbl_hw_telemetry.setStyleSheet("color: #93c5fd; font-size: 11px; padding: 0 8px;")
        self.statusBar().addPermanentWidget(self.lbl_hw_telemetry)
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

    def _update_smart_profile_hint(self, prof_code: str) -> None:
        if prof_code == "SMART_QUALITY":
            self.lbl_smart_profile_hint.setStyleSheet("color: #7ee787; font-size: 11px;")
            self.lbl_smart_profile_hint.setText(
                "Consigliato: riduce i cambi preservando ROI e guardia ΔE sfondo (<= +4.5 vs P0)."
            )
        elif prof_code == "SMART_BALANCED":
            self.lbl_smart_profile_hint.setStyleSheet("color: #f6cf70; font-size: 11px;")
            self.lbl_smart_profile_hint.setText(
                "AVVISO SFONDO (opt-in): taglio cambi elevato con degrado ΔE sfondo atteso > +4.5."
            )
        elif prof_code == "SMART_FAST":
            self.lbl_smart_profile_hint.setStyleSheet("color: #ff9f6e; font-size: 11px;")
            self.lbl_smart_profile_hint.setText(
                "AVVISO SFONDO (opt-in): sfondo diretto senza blending, massimo risparmio e alto ΔE globale."
            )
        elif prof_code == "P0_BASELINE":
            self.lbl_smart_profile_hint.setStyleSheet("color: #9bb8ff; font-size: 11px;")
            self.lbl_smart_profile_hint.setText(
                "Riferimento P0 completo su tutta la superficie (massimi cambi filamento)."
            )
        else:
            self.lbl_smart_profile_hint.setStyleSheet("color: #cbd5e1; font-size: 11px;")
            self.lbl_smart_profile_hint.setText(
                "Modalità manuale: usa il peso riduzione cambi configurato sotto."
            )

    def _on_smart_profile_changed(self, _index: int) -> None:
        code = str(self.cb_smart_profile.currentData() or "SMART_QUALITY")
        if code in SMART_HYBRID_CANDIDATES:
            cfg = SMART_HYBRID_CANDIDATES[code]
            self.sp_swap_weight.blockSignals(True)
            self.sp_swap_weight.setValue(float(cfg.bg_swap_penalty_de))
            self.sp_swap_weight.blockSignals(False)
            self.project.smart_hybrid_bg_max_top_layers = int(cfg.bg_max_top_layers)
        self.project.smart_hybrid_profile = code
        self._update_smart_profile_hint(code)

    def _on_viewport_image_transform(self, off_x: float, off_y: float, rot_deg: float) -> None:
        self.sp_off_x.setValue(off_x)
        self.sp_off_y.setValue(off_y)
        self.sp_rot.setValue(rot_deg)

    def _on_export_mode_changed(self, _index: int) -> None:
        mode = str(self.cb_export_mode.currentData() or "integral")
        self.project.export_mode = mode

    def _on_printer_profile_changed(self, _index: int) -> None:
        prof_name = str(self.cb_printer_profile.currentData() or "Anycubic Kobra 3")
        self.project.printer_profile_name = prof_name
        is_custom = prof_name.lower() == "custom"
        for sp in (self.sp_bed_x, self.sp_bed_y, self.sp_bed_z, self.sp_bed_border):
            sp.setEnabled(is_custom)
        if not is_custom:
            prof = resolve_project_printer_profile(self.project)
            self.sp_bed_x.blockSignals(True)
            self.sp_bed_y.blockSignals(True)
            self.sp_bed_z.blockSignals(True)
            self.sp_bed_border.blockSignals(True)
            self.sp_bed_x.setValue(float(prof.bed_x_mm))
            self.sp_bed_y.setValue(float(prof.bed_y_mm))
            self.sp_bed_z.setValue(float(prof.max_z_mm))
            self.sp_bed_border.setValue(float(prof.exclude_border_mm))
            self.sp_bed_x.blockSignals(False)
            self.sp_bed_y.blockSignals(False)
            self.sp_bed_z.blockSignals(False)
            self.sp_bed_border.blockSignals(False)

    def _refresh_hw_telemetry(self) -> None:
        try:
            pm = read_process_memory_mb()
            ptree = read_process_tree_memory_mb()
            sm = read_system_memory_gb()
            gm = read_gpu_memory_mb()
            mem_app = float(ptree.get("working_set_mb", pm.get("working_set_mb", 0.0)))
            child_cnt = int(ptree.get("child_count", 0))
            sys_free_gb = float(sm.get("available_gb", 0.0))
            sys_tot_gb = float(sm.get("total_gb", 0.0))
            gl_tag = (
                f"GPU ({self.viewport3d.gpu_renderer_name().split('/')[0]})"
                if self.viewport3d.is_gpu_rendering_active()
                else "CPU"
            )
            be_code = str(self.cb_compute_backend.currentData() or "gpu_auto") if hasattr(self, "cb_compute_backend") else "gpu_auto"
            be_short = {
                "gpu_auto": "Auto GL 4.3",
                "gpu_force": "Forza GL 4.3",
                "cpu_numpy": "Solo CPU",
            }.get(be_code, be_code)
            if gm.get("available"):
                vram_txt = f"{float(gm['used_mb']):.0f}/{float(gm['total_mb']):.0f} MB"
            elif self.viewport3d.is_gpu_rendering_active():
                vram_txt = f"{self.viewport3d.vram_used_mb():.0f} MB GL"
            else:
                vram_txt = "N/A"
            min_free = float(self.sp_ram_min_free_gb.value()) if hasattr(self, "sp_ram_min_free_gb") else 6.0
            if sys_tot_gb > 0 and sys_free_gb < 1.50:
                warn_color = "#ef4444"
                mem_tag = " [CRITICA <1.5 GB]"
            elif sys_tot_gb > 0 and sys_free_gb < min_free:
                warn_color = "#f59e0b"
                mem_tag = " [Bassa RAM]"
            else:
                warn_color = "#93c5fd"
                mem_tag = ""
            tree_note = f"+{child_cnt} child" if child_cnt > 0 else "tree"
            self.lbl_hw_telemetry.setStyleSheet(f"color: {warn_color}; font-size: 11px; padding: 0 8px;")
            self.lbl_hw_telemetry.setText(
                f"RAM Tree ({tree_note}): {mem_app / 1024.0:.2f} GB | Libera: {sys_free_gb:.1f}/{sys_tot_gb:.1f} GB{mem_tag} | "
                f"VRAM: {vram_txt} | Render: {gl_tag} | Calcolo: {be_short}"
            )
        except Exception:
            pass

    def _update_workflow_stepper(self) -> None:
        if not hasattr(self, "_step_labels") or not self._step_labels:
            return
        has_mesh = self._loaded_mesh is not None and len(self._loaded_mesh.faces) > 0
        tot_faces = sum(len(getattr(r, "face_ids", []) or []) for r in list(getattr(self.project, "decor_regions", []) or []))
        has_img = bool(self.ed_image.text().strip()) or any(bool(getattr(r, "image_path", "")) for r in list(getattr(self.project, "decor_regions", []) or []))
        has_result = self._last_nd_result is not None
        has_export = bool(self._last_exported_3mfs)

        if has_export:
            active = 4
        elif has_result:
            active = 3
        elif tot_faces > 0 and has_img:
            active = 2
        elif has_mesh and tot_faces == 0:
            active = 1
        elif has_mesh:
            active = 2
        else:
            active = 0

        for idx_s, lbl in enumerate(self._step_labels):
            if idx_s < active:
                lbl.setStyleSheet(
                    "background-color: #064e3b; color: #6ee7b7; border: 1px solid #10b981; "
                    "border-radius: 4px; padding: 3px 8px; font-size: 11px; font-weight: 600;"
                )
            elif idx_s == active:
                lbl.setStyleSheet(
                    "background-color: #0e7490; color: #ecfeff; border: 1px solid #22d3ee; "
                    "border-radius: 4px; padding: 3px 8px; font-size: 11px; font-weight: 700;"
                )
            else:
                lbl.setStyleSheet(
                    "background-color: #1e293b; color: #94a3b8; border: 1px solid #334155; "
                    "border-radius: 4px; padding: 3px 8px; font-size: 11px; font-weight: 600;"
                )

    def _toggle_fullscreen_3d(self, checked: bool) -> None:
        self._fullscreen_3d = bool(checked)
        if checked:
            self._saved_splitter_sizes = self.main_splitter.sizes()
            self.left_tabs.hide()
            self.main_splitter.setSizes([0, max(600, self.width())])
            self.right_tabs.setCurrentIndex(0)
        else:
            self.left_tabs.show()
            if self._saved_splitter_sizes and sum(self._saved_splitter_sizes) > 0 and self._saved_splitter_sizes[0] > 0:
                self.main_splitter.setSizes(self._saved_splitter_sizes)
            else:
                self.main_splitter.setSizes([430, max(500, self.width() - 430)])

    def reset_layout(self) -> None:
        if self.btn_fullscreen_3d.isChecked():
            self.btn_fullscreen_3d.setChecked(False)
        self.left_tabs.show()
        self.main_splitter.setSizes([430, max(520, self.width() - 430)])
        self.compare_splitter.setSizes([460, 460])
        self._save_layout()

    def _is_headless_or_nodialog(self) -> bool:
        return os.environ.get("SURFACEFORGE_NO_DIALOGS") == "1" or "offscreen" in os.environ.get("QT_QPA_PLATFORM", "").lower()

    def _save_layout(self) -> None:
        if self._is_headless_or_nodialog():
            return
        try:
            st = QSettings("SurfaceForge", "Studio")
            st.setValue("main_splitter_state", self.main_splitter.saveState())
            st.setValue("compare_splitter_state", self.compare_splitter.saveState())
        except Exception:
            pass

    def _restore_layout(self) -> None:
        if self._is_headless_or_nodialog():
            return
        try:
            st = QSettings("SurfaceForge", "Studio")
            ms = st.value("main_splitter_state")
            if ms is not None:
                self.main_splitter.restoreState(ms)
            cs = st.value("compare_splitter_state")
            if cs is not None:
                self.compare_splitter.restoreState(cs)
        except Exception:
            pass

    def closeEvent(self, event) -> None:  # noqa: N802
        try:
            self._save_layout()
            if hasattr(self, "_hw_timer") and self._hw_timer is not None:
                self._hw_timer.stop()
            for w in (self._mesh_prep_worker, self._engine_worker, self._slicer_worker, self._pareto_worker, self._split_worker):
                if w is not None and w.isRunning():
                    if hasattr(w, "cancel"):
                        w.cancel()
                    w.wait(2500)
            self.viewport3d.release_gpu_resources()
        except Exception:
            pass
        super().closeEvent(event)

    def _handle_mesh_load_failure(self, failed_path: Path | None, reason: str) -> None:
        """Roll back pending model path and visibly warn while keeping any prior active mesh intact."""
        active_path_str = str(self._loaded_model_path) if self._loaded_model_path is not None else str(self.project.model_path or "")
        self.ed_model.setText(active_path_str)
        self.project.model_path = active_path_str
        self._pending_model_path = None
        self._last_failed_model_msg = str(reason)
        failed_name = failed_path.name if failed_path is not None else "modello"
        short_reason = str(reason).strip().splitlines()[0][:140] if reason else "errore sconosciuto"
        if self._loaded_model_path is not None and self._loaded_mesh is not None:
            banner = (
                f"ERRORE: Caricamento '{failed_name}' FALLITO ({short_reason}) "
                f"— ancora visualizzato: '{self._loaded_model_path.name}'"
            )
        else:
            banner = f"ERRORE: Caricamento '{failed_name}' FALLITO ({short_reason}) — nessuna mesh attiva"
        self.lbl_mesh_info.setStyleSheet("color: #fca5a5; font-weight: bold;")
        self.lbl_mesh_info.setText(banner)
        self.statusBar().showMessage(banner)
        self._refresh_hw_telemetry()

    def _on_mesh_prep_failed(self, failed_path: Path, msg: str) -> None:
        self._set_busy(False)
        self.progress.setValue(0)
        self._handle_mesh_load_failure(failed_path, msg)
        LOGGER.error("Caricamento mesh fallito (%s): %s", failed_path, msg)
        if os.environ.get("SURFACEFORGE_NO_DIALOGS") != "1":
            QMessageBox.critical(self, "Errore Caricamento Mesh", f"{msg}\n\nLa mesh precedente rimane attiva.")

    def _load_mesh_into_studio(self, mesh_path: Path, *, check_invalidation: bool = False, sync: bool = False) -> None:
        file_mb = mesh_path.stat().st_size / (1024.0 * 1024.0) if mesh_path.is_file() else 0.0
        self._pending_model_path = mesh_path
        if not sync and file_mb > 15.0 and not self._is_headless_or_nodialog():
            if self._mesh_prep_worker is not None and self._mesh_prep_worker.isRunning():
                self._mesh_prep_worker.cancel()
                self._mesh_prep_worker.wait(1000)
            self._mesh_prep_worker = MeshPrepWorker(
                mesh_path,
                ram_limit_gb=float(getattr(self.project, "ram_preview_budget_gb", 8.0)),
                min_free_gb=float(getattr(self.project, "ram_min_free_gb", 6.0)),
            )
            self._mesh_prep_worker.progress.connect(self._on_worker_progress)
            self._mesh_prep_worker.finished_ok.connect(lambda res: self._on_mesh_prep_finished(res, check_invalidation=check_invalidation))
            self._mesh_prep_worker.failed.connect(lambda err, mp=mesh_path: self._on_mesh_prep_failed(mp, err))
            self._mesh_prep_worker.start()
            return

        try:
            budget = ResourceBudget(
                preview_ram_limit_gb=float(getattr(self.project, "ram_preview_budget_gb", 8.0)),
                final_ram_limit_gb=float(getattr(self.project, "ram_final_budget_gb", 16.0)),
                min_system_free_gb=float(getattr(self.project, "ram_min_free_gb", 6.0)),
                vram_budget_gb=float(getattr(self.project, "vram_budget_gb", 6.0)),
            )
            budget.preflight_check("mesh_load", estimated_mb=max(64.0, file_mb * 4.0), mode="preview")
            mesh = trimesh.load(mesh_path, force="mesh")
            if isinstance(mesh, trimesh.Scene):
                parts = [g for g in mesh.geometry.values() if len(g.vertices) > 0]
                mesh = trimesh.util.concatenate(parts) if parts else trimesh.Trimesh()
            if hasattr(mesh, "_cache"):
                mesh._cache.clear()
            raycaster = SharedMeshRaycaster(mesh)
            self._apply_loaded_mesh(mesh, mesh_path, raycaster=raycaster, check_invalidation=check_invalidation)
        except Exception as exc:
            self._handle_mesh_load_failure(mesh_path, str(exc))
            raise

    def _on_mesh_prep_finished(self, res: dict, *, check_invalidation: bool = False) -> None:
        mesh = res.get("mesh")
        raycaster = res.get("raycaster")
        mesh_path = Path(str(res.get("model_path", self._pending_model_path or self.project.model_path)))
        if mesh is not None:
            try:
                self._apply_loaded_mesh(mesh, mesh_path, raycaster=raycaster, check_invalidation=check_invalidation)
                self.progress.setValue(100)
            except Exception as exc:
                self._handle_mesh_load_failure(mesh_path, str(exc))

    def _apply_loaded_mesh(
        self,
        mesh: trimesh.Trimesh,
        mesh_path: Path,
        *,
        raycaster: SharedMeshRaycaster | None = None,
        check_invalidation: bool = False,
    ) -> None:
        ident = compute_mesh_identity(mesh)
        new_sha = str(ident["mesh_sha256"])
        old_sha = str(getattr(self.project, "mesh_sha256", "") or "")
        ext = ident["extents_mm"]
        self.viewport3d.set_trimesh(
            mesh,
            info_text=f"Modello: {mesh_path.name} ({ext[0]:.0f}x{ext[1]:.0f}x{ext[2]:.0f} mm)",
            raycaster=raycaster,
        )
        # Commit transactionally ONLY after GPU/viewport upload & identity succeeded
        self._loaded_mesh = mesh
        self._loaded_raycaster = raycaster
        self._loaded_model_path = mesh_path
        self._pending_model_path = None
        self._last_failed_model_msg = ""
        self.ed_model.setText(str(mesh_path))
        self.project.model_path = str(mesh_path)
        self.project.mesh_sha256 = new_sha
        self.lbl_mesh_info.setStyleSheet("")
        self.lbl_mesh_info.setText(
            f"{ext[0]:.1f}x{ext[1]:.1f}x{ext[2]:.1f} mm ({ident['face_count']:,} tri) | SHA256: {new_sha[:12]}"
        )
        if check_invalidation and old_sha and old_sha != new_sha and self.project.decor_regions:
            self.project.decor_regions = []
            self._active_region_idx = -1
            self._last_nd_result = None
            self._last_part_tolerances = {}
            self.btn_split_plates.setEnabled(False)
            self.statusBar().showMessage(
                f"Mesh sostituita ({new_sha[:10]}): selezioni 3D precedenti invalidate per cambio geometria."
            )
        self._refresh_decor_regions_table()
        self._update_live_viewport_overlays()
        self._refresh_hw_telemetry()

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
            try:
                self._load_mesh_into_studio(p, check_invalidation=True)
            except Exception as exc:
                if os.environ.get("SURFACEFORGE_NO_DIALOGS") != "1":
                    QMessageBox.warning(self, "Errore Mesh", f"{exc}\n\nLa mesh precedente rimane attiva.")
        elif suf in {".png", ".jpg", ".jpeg"}:
            self._push_undo_snapshot()
            self.ed_image.setText(str(p))
            self._on_active_region_params_changed()
            self.lbl_orig_img.setPixmap(QPixmap(str(p)))
            self._update_workflow_stepper()
        elif path_str.endswith(".sfproj.json"):
            self._push_undo_snapshot()
            self.project = StudioProject.load(p)
            self._sync_ui_from_project()
            self._load_initial_visuals()

    def _push_undo_snapshot(self) -> None:
        if self._suppress_history:
            return
        self._sync_project_from_ui()
        snap = self.project.to_dict()
        if not self._undo_stack or self._undo_stack[-1] != snap:
            self._undo_stack.append(snap)
            if len(self._undo_stack) > 15:
                self._undo_stack.pop(0)
            self._redo_stack.clear()
        self._write_autosave()

    def _write_autosave(self) -> None:
        try:
            self.project.save(get_autosave_path())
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
        self._syncing_region_ui = True
        try:
            self.ed_model.setText(self.project.model_path)
            idx_ax = self.cb_axis.findText(self.project.decorable_axis)
            self.cb_axis.setCurrentIndex(idx_ax if idx_ax >= 0 else 0)
            res_px = getattr(self.project, "resolution_mm_per_px", None)
            self.sp_res_mm_px.setValue(float(res_px) if res_px is not None else 0.0)
            self.sp_ram_budget_mb.setValue(int(getattr(self.project, "ram_budget_mb", 2048)))

            ov_pol = str(getattr(self.project, "region_overlap_policy", "reject") or "reject")
            idx_ov = self.cb_overlap_policy.findData(ov_pol)
            self.cb_overlap_policy.setCurrentIndex(idx_ov if idx_ov >= 0 else 0)

            regs = list(getattr(self.project, "decor_regions", []) or [])
            if regs:
                if not (0 <= self._active_region_idx < len(regs)):
                    self._active_region_idx = 0
                act = regs[self._active_region_idx]
                self.ed_image.setText(act.image_path or self.project.image_path)
                self.sp_off_x.setValue(float(act.image_offset_xy[0]))
                self.sp_off_y.setValue(float(act.image_offset_xy[1]))
                self.sp_scale.setValue(float(act.image_scale))
                self.sp_rot.setValue(float(act.image_rotation_deg))
                idx_pm = self.cb_proj_mode.findText(str(act.projection_mode))
                self.cb_proj_mode.setCurrentIndex(idx_pm if idx_pm >= 0 else 0)
                idx_fm = self.cb_fit_mode.findText(str(act.image_fit_mode))
                self.cb_fit_mode.setCurrentIndex(idx_fm if idx_fm >= 0 else 0)
                crop = list(act.image_crop_uv or [0.0, 0.0, 1.0, 1.0])
                self.sp_crop_u0.setValue(float(crop[0]))
                self.sp_crop_v0.setValue(float(crop[1]))
                self.sp_crop_u1.setValue(float(crop[2]))
                self.sp_crop_v1.setValue(float(crop[3]))
            else:
                self._active_region_idx = -1
                self.ed_image.setText(self.project.image_path)
                self.sp_off_x.setValue(float(self.project.image_offset_xy[0]))
                self.sp_off_y.setValue(float(self.project.image_offset_xy[1]))
                self.sp_scale.setValue(float(self.project.image_scale))
                self.sp_rot.setValue(float(self.project.image_rotation_deg))
                self.cb_proj_mode.setCurrentIndex(0)
                self.cb_fit_mode.setCurrentIndex(0)
                self.sp_crop_u0.setValue(0.0)
                self.sp_crop_v0.setValue(0.0)
                self.sp_crop_u1.setValue(1.0)
                self.sp_crop_v1.setValue(1.0)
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

            exp_mode = str(getattr(self.project, "export_mode", "integral") or "integral")
            idx_em = self.cb_export_mode.findData(exp_mode)
            self.cb_export_mode.blockSignals(True)
            self.cb_export_mode.setCurrentIndex(idx_em if idx_em >= 0 else 0)
            self.cb_export_mode.blockSignals(False)
            self.chk_split.setChecked(self.project.auto_split_kobra3)

            pp_name = str(getattr(self.project, "printer_profile_name", "Anycubic Kobra 3") or "Anycubic Kobra 3")
            idx_pp = self.cb_printer_profile.findData(pp_name)
            self.cb_printer_profile.blockSignals(True)
            self.cb_printer_profile.setCurrentIndex(idx_pp if idx_pp >= 0 else 0)
            self.cb_printer_profile.blockSignals(False)
            if pp_name.lower() == "custom":
                bed_xyz = list(getattr(self.project, "custom_printer_bed_xyz_mm", [250.0, 250.0, 250.0]) or [250.0, 250.0, 250.0])
                self.sp_bed_x.setValue(float(bed_xyz[0]))
                self.sp_bed_y.setValue(float(bed_xyz[1]))
                self.sp_bed_z.setValue(float(bed_xyz[2]))
                self.sp_bed_border.setValue(float(getattr(self.project, "custom_printer_border_mm", 2.5)))
            self._on_printer_profile_changed(self.cb_printer_profile.currentIndex())

            prof_code = str(getattr(self.project, "smart_hybrid_profile", "SMART_QUALITY") or "SMART_QUALITY").upper()
            idx_sp = self.cb_smart_profile.findData(prof_code)
            self.cb_smart_profile.blockSignals(True)
            self.cb_smart_profile.setCurrentIndex(idx_sp if idx_sp >= 0 else 0)
            self.cb_smart_profile.blockSignals(False)
            self._update_smart_profile_hint(str(self.cb_smart_profile.currentData() or "SMART_QUALITY"))
            self.sp_swap_weight.setValue(float(getattr(self.project, "smart_hybrid_swap_weight", 1.2)))
            self.ed_outdir.setText(self.project.output_dir)

            be_code = str(getattr(self.project, "compute_backend", "gpu_auto") or "gpu_auto")
            idx_be = self.cb_compute_backend.findData(be_code)
            self.cb_compute_backend.setCurrentIndex(idx_be if idx_be >= 0 else 0)
            self.sp_ram_preview_gb.setValue(float(getattr(self.project, "ram_preview_budget_gb", 8.0)))
            self.sp_ram_final_gb.setValue(float(getattr(self.project, "ram_final_budget_gb", 16.0)))
            self.sp_ram_min_free_gb.setValue(float(getattr(self.project, "ram_min_free_gb", 6.0)))
            self.sp_vram_budget_gb.setValue(float(getattr(self.project, "vram_budget_gb", 6.0)))
        finally:
            self._syncing_region_ui = False
        self._refresh_filament_table()
        self._refresh_roi_table()
        self._refresh_decor_regions_table()
        self._update_live_viewport_overlays()

    def _sync_project_from_ui(self) -> None:
        self.project.model_path = self.ed_model.text().strip()
        self.project.decorable_axis = self.cb_axis.currentText()
        res_v = float(self.sp_res_mm_px.value())
        self.project.resolution_mm_per_px = res_v if res_v > 0.0 else None
        self.project.ram_budget_mb = int(self.sp_ram_budget_mb.value())
        self.project.region_overlap_policy = str(self.cb_overlap_policy.currentData() or "reject")

        if 0 <= self._active_region_idx < len(self.project.decor_regions):
            act = self.project.decor_regions[self._active_region_idx]
            act.image_path = self.ed_image.text().strip()
            act.image_offset_xy = [float(self.sp_off_x.value()), float(self.sp_off_y.value())]
            act.image_scale = float(self.sp_scale.value())
            act.image_rotation_deg = float(self.sp_rot.value())
            act.projection_mode = self.cb_proj_mode.currentText()
            act.image_fit_mode = self.cb_fit_mode.currentText()
            act.image_crop_uv = [
                float(self.sp_crop_u0.value()),
                float(self.sp_crop_v0.value()),
                max(float(self.sp_crop_u0.value()) + 0.01, float(self.sp_crop_u1.value())),
                max(float(self.sp_crop_v0.value()) + 0.01, float(self.sp_crop_v1.value())),
            ]
        self.project.image_path = self.ed_image.text().strip()
        self.project.image_offset_xy = [self.sp_off_x.value(), self.sp_off_y.value()]
        self.project.image_scale = self.sp_scale.value()
        self.project.image_rotation_deg = self.sp_rot.value()

        self.project.quality_preset = self.cb_preset.currentText()
        self.project.use_nondestructive_engine = self.chk_nondestructive.isChecked()
        self.project.min_structural_wall_mm = self.sp_min_wall.value()
        self.project.optical_mode = self.cb_mode.currentText()
        prof_code = str(self.cb_smart_profile.currentData() or "SMART_QUALITY")
        self.project.smart_hybrid_profile = prof_code
        if prof_code in SMART_HYBRID_CANDIDATES:
            self.project.smart_hybrid_bg_max_top_layers = int(SMART_HYBRID_CANDIDATES[prof_code].bg_max_top_layers)
        self.project.smart_hybrid_swap_weight = float(self.sp_swap_weight.value())
        self.project.nozzle_mm = 0.2 if "0.20" in self.cb_nozzle.currentText() else 0.4
        self.project.layer_height_mm = float(self.cb_lh.currentText().split()[0])
        self.project.infill_density = self.cb_infill.currentText()
        self.project.export_mode = str(self.cb_export_mode.currentData() or "integral")
        self.project.auto_split_kobra3 = self.chk_split.isChecked()
        self.project.printer_profile_name = str(self.cb_printer_profile.currentData() or "Anycubic Kobra 3")
        self.project.custom_printer_bed_xyz_mm = [
            float(self.sp_bed_x.value()),
            float(self.sp_bed_y.value()),
            float(self.sp_bed_z.value()),
        ]
        self.project.custom_printer_border_mm = float(self.sp_bed_border.value())
        self.project.output_dir = self.ed_outdir.text().strip() or "evidence/studio_exports"
        self.project.compute_backend = str(self.cb_compute_backend.currentData() or "gpu_auto")
        self.project.ram_preview_budget_gb = float(self.sp_ram_preview_gb.value())
        self.project.ram_final_budget_gb = float(self.sp_ram_final_gb.value())
        self.project.ram_min_free_gb = float(self.sp_ram_min_free_gb.value())
        self.project.vram_budget_gb = float(self.sp_vram_budget_gb.value())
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

    def _suggest_palette_for_active_image(self) -> None:
        from PIL import Image

        from engine.optics.beer_lambert import Filament
        from engine.optics.palette_advisor import suggest_palette_for_image

        img_str = ""
        if self.project.decor_regions:
            idx = max(0, min(self._active_region_index(), len(self.project.decor_regions) - 1))
            img_str = str(self.project.decor_regions[idx].image_path or "")
        if not img_str:
            img_str = str(self.project.image_path or "")
        img_p = resolve_resource_path(img_str) if img_str else Path("")
        if not img_str or not img_p.is_file():
            QMessageBox.warning(self, "Nessuna Immagine", "Seleziona prima un'immagine valida sul progetto o sulla regione.")
            return

        cur_fils = [
            Filament(f.name, tuple(int(c) for c in f.rgb), td_mm=float(f.td_mm))
            for f in self.project.filaments[:8]
        ]
        try:
            with Image.open(img_p) as im:
                report = suggest_palette_for_image(
                    im.convert("RGB"),
                    current_filaments=cur_fils,
                    max_slots=8,
                    fixed_core_filament=cur_fils[0] if cur_fils else None,
                    layer_height_mm=float(getattr(self.project, "layer_height_mm", 0.12) or 0.12),
                )
        except Exception as exc:
            QMessageBox.warning(self, "Analisi Palette Fallita", f"Errore durante l'analisi immagine: {exc}")
            return

        cur_m = report.get("current_metrics_simulated") or {}
        sug_m = report["suggested_metrics_simulated"]
        lines = [f"{s['slot']}. {s['name']} RGB{tuple(s['rgb'])} (TD {s['td_mm']:.2f} mm)" for s in report["suggested_specs"]]
        msg = (
            "Analisi cromatica SIMULATED da prior PLA di letteratura (non calibrata fisicamente):\n\n"
            f"- Palette attuale ΔE2000 medio stimato: {cur_m.get('mean_delta_e_2000', 'n/a')}\n"
            f"- Palette suggerita (candidati PLA reali): {sug_m['mean_delta_e_2000']} "
            f"(miglioramento: {report.get('delta_e_improvement')})\n\n"
            "Combinazione suggerita:\n" + "\n".join(lines) + "\n\nApplicare questi filamenti agli slot 1..8?"
        )
        ans = QMessageBox.question(
            self,
            "Suggerisci Palette da Immagine (Conferma Utente)",
            msg,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if ans != QMessageBox.StandardButton.Yes:
            return
        self._push_undo_snapshot()
        self.project.filaments = [
            FilamentSlotConfig(
                slot=int(s["slot"]),
                name=str(s["name"]),
                rgb=[int(c) for c in s["rgb"]],
                td_mm=float(s["td_mm"]),
                material="PLA",
                brand="Candidate/Simulated",
                calibration_source="simulated",
            )
            for s in report["suggested_specs"]
        ]
        self._refresh_filament_table()
        self._save_autosave()

    def _browse_model(self) -> None:
        p, _ = QFileDialog.getOpenFileName(
            self, "Seleziona Modello 3D", str(resolve_resource_path("examples")), "3D Models (*.stl *.obj *.3mf)"
        )
        if p:
            self._handle_dropped_file(p)

    def _browse_image(self) -> None:
        p, _ = QFileDialog.getOpenFileName(
            self, "Seleziona Immagine", str(resolve_resource_path("examples")), "Images (*.png *.jpg *.jpeg)"
        )
        if p:
            self._handle_dropped_file(p)

    def _load_initial_visuals(self) -> None:
        img_p = resolve_resource_path(self.project.image_path)
        if img_p.is_file():
            self.lbl_orig_img.setPixmap(QPixmap(str(img_p)))
        m_p = resolve_resource_path(self.project.model_path)
        if m_p.is_file():
            try:
                self._load_mesh_into_studio(m_p, check_invalidation=False, sync=True)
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
        p, _ = QFileDialog.getOpenFileName(
            self, "Apri Progetto SurfaceForge", str(resolve_resource_path("examples")), "SurfaceForge Project (*.sfproj.json)"
        )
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
        p, _ = QFileDialog.getSaveFileName(
            self,
            "Salva Progetto SurfaceForge",
            str(get_default_exports_dir().parent / "project.sfproj.json"),
            "SurfaceForge Project (*.sfproj.json)",
        )
        if not p:
            return
        self.project.save(p)
        self.current_project_path = Path(p)
        self.statusBar().showMessage(f"Progetto salvato in: {p}")

    def _set_busy(self, busy: bool) -> None:
        self.btn_run_engine.setEnabled(not busy)
        has_export = (self._last_nd_result is not None) or bool(self._last_exported_3mfs)
        self.btn_split_plates.setEnabled((not busy) and has_export)
        self.btn_slice_offline.setEnabled(not busy)
        self.btn_compare_pareto.setEnabled(not busy)
        self.btn_cancel.setEnabled(busy)
        self.viewport3d.set_interaction_locked(busy)

    def _refresh_decor_regions_table(self) -> None:
        regs = list(getattr(self.project, "decor_regions", []) or [])
        self.tbl_decor_regions.blockSignals(True)
        self.tbl_decor_regions.setRowCount(len(regs))
        for r_i, reg in enumerate(regs):
            img_name = Path(reg.image_path).name if reg.image_path else "(nessuna)"
            self.tbl_decor_regions.setItem(r_i, 0, QTableWidgetItem(str(reg.name)))
            self.tbl_decor_regions.setItem(r_i, 1, QTableWidgetItem(str(len(reg.face_ids))))
            self.tbl_decor_regions.setItem(r_i, 2, QTableWidgetItem(str(reg.projection_mode)))
            self.tbl_decor_regions.setItem(r_i, 3, QTableWidgetItem(f"{img_name} [{reg.image_fit_mode}]"))
        if 0 <= self._active_region_idx < len(regs):
            self.tbl_decor_regions.selectRow(self._active_region_idx)
        self.tbl_decor_regions.blockSignals(False)

        tot_faces = sum(len(r.face_ids) for r in regs)
        wf_mode = str(getattr(self.project, "selection_workflow_mode", "selected_surfaces") or "selected_surfaces")
        area_mm2 = 0.0
        pct_mesh = 0.0
        if self._loaded_mesh is not None and len(self._loaded_mesh.faces) > 0:
            all_fids = sorted({int(f) for r in regs for f in (r.face_ids or []) if 0 <= int(f) < len(self._loaded_mesh.faces)})
            if all_fids:
                area_mm2 = float(np.sum(self._loaded_mesh.area_faces[np.asarray(all_fids, dtype=np.int64)]))
            tot_area = float(self._loaded_mesh.area) or 1.0
            pct_mesh = 100.0 * area_mm2 / tot_area

        if tot_faces > 0:
            self.lbl_region_hint.setText(f"{len(regs)} regioni attive | {tot_faces:,} triangoli selezionati")
            self.lbl_selection_coverage.setStyleSheet(
                "color: #6ee7b7; background-color: #064e3b; border: 1px solid #10b981; "
                "border-radius: 4px; padding: 4px 6px; font-size: 11px;"
            )
            self.lbl_selection_coverage.setText(
                f"Copertura selezione: {tot_faces:,} facce | {area_mm2:.1f} mm² ({pct_mesh:.1f}% mesh)"
            )
        elif wf_mode == "legacy_axis":
            self.lbl_region_hint.setText(
                "Modalità legacy asse attiva (proiezione su asse). Consigliato selezionare superfici 3D."
            )
            self.lbl_selection_coverage.setStyleSheet(
                "color: #93c5fd; background-color: #1e293b; border: 1px solid #475569; "
                "border-radius: 4px; padding: 4px 6px; font-size: 11px;"
            )
            self.lbl_selection_coverage.setText("Copertura selezione: modalità asse legacy attiva.")
        else:
            self.lbl_region_hint.setText(
                "BLOCCO ATTIVO: Nessuna superficie 3D selezionata (0 facce). Clicca sul modello 3D prima di generare."
            )
            self.lbl_selection_coverage.setStyleSheet(
                "color: #fca5a5; background-color: #450a0a; border: 1px solid #dc2626; "
                "border-radius: 4px; padding: 4px 6px; font-size: 11px; font-weight: bold;"
            )
            self.lbl_selection_coverage.setText(
                "ATTENZIONE: 0 facce selezionate! Il fallback silenzioso +Z è disabilitato (fail-closed)."
            )
        self._update_workflow_stepper()

    def _update_live_viewport_overlays(self) -> None:
        regs = list(getattr(self.project, "decor_regions", []) or [])
        overlays: list[dict] = []
        active_fids: list[int] = []
        for idx, reg in enumerate(regs):
            if not getattr(reg, "enabled", True) or not reg.face_ids:
                continue
            if idx == self._active_region_idx:
                active_fids = list(reg.face_ids)
            img_str = reg.image_path or self.project.image_path
            img_res = str(resolve_resource_path(img_str)) if img_str else ""
            off_t = tuple(float(v) for v in reg.image_offset_xy)
            crop_t = tuple(float(v) for v in reg.image_crop_uv)
            overlays.append({
                "name": reg.name,
                "face_ids": list(reg.face_ids),
                "image_path": img_res,
                "offset_xy": off_t,
                "image_offset_xy": off_t,
                "scale": float(reg.image_scale),
                "image_scale": float(reg.image_scale),
                "rotation_deg": float(reg.image_rotation_deg),
                "image_rotation_deg": float(reg.image_rotation_deg),
                "fit_mode": str(reg.image_fit_mode),
                "image_fit_mode": str(reg.image_fit_mode),
                "crop_uv": crop_t,
                "image_crop_uv": crop_t,
                "projection_mode": str(reg.projection_mode),
            })
        if not active_fids and regs and 0 <= self._active_region_idx < len(regs):
            active_fids = list(regs[self._active_region_idx].face_ids)
        self.viewport3d.set_selected_faces(active_fids)
        self.viewport3d.set_live_region_overlays(overlays)

    def _ensure_active_region(self) -> DecorRegionProjectConfig:
        if not self.project.decor_regions:
            reg = DecorRegionProjectConfig(
                region_id="reg_1",
                name="Regione_1",
                face_ids=[],
                image_path=self.ed_image.text().strip() or self.project.image_path,
                image_offset_xy=[self.sp_off_x.value(), self.sp_off_y.value()],
                image_scale=self.sp_scale.value(),
                image_rotation_deg=self.sp_rot.value(),
                image_fit_mode=self.cb_fit_mode.currentText(),
                projection_mode=self.cb_proj_mode.currentText(),
                image_crop_uv=[
                    self.sp_crop_u0.value(),
                    self.sp_crop_v0.value(),
                    self.sp_crop_u1.value(),
                    self.sp_crop_v1.value(),
                ],
                priority=1,
            )
            self.project.decor_regions.append(reg)
            self._active_region_idx = 0
            return reg
        if not (0 <= self._active_region_idx < len(self.project.decor_regions)):
            self._active_region_idx = 0
        return self.project.decor_regions[self._active_region_idx]

    def _on_add_decor_region(self) -> None:
        self._push_undo_snapshot()
        idx_num = len(self.project.decor_regions) + 1
        reg = DecorRegionProjectConfig(
            region_id=f"reg_{idx_num}",
            name=f"Regione_{idx_num}",
            face_ids=[],
            image_path=self.ed_image.text().strip() or self.project.image_path,
            image_offset_xy=[0.0, 0.0],
            image_scale=1.0,
            image_rotation_deg=0.0,
            image_fit_mode="contain",
            projection_mode="auto",
            image_crop_uv=[0.0, 0.0, 1.0, 1.0],
            priority=idx_num,
        )
        self.project.decor_regions.append(reg)
        self._active_region_idx = len(self.project.decor_regions) - 1
        self._sync_ui_from_project()

    def _on_remove_decor_region(self) -> None:
        if not self.project.decor_regions:
            return
        self._push_undo_snapshot()
        idx = self._active_region_idx if 0 <= self._active_region_idx < len(self.project.decor_regions) else (len(self.project.decor_regions) - 1)
        self.project.decor_regions.pop(idx)
        self._active_region_idx = min(idx, len(self.project.decor_regions) - 1)
        self._sync_ui_from_project()

    def _on_clear_decor_regions(self) -> None:
        if not self.project.decor_regions:
            return
        self._push_undo_snapshot()
        self.project.decor_regions = []
        self._active_region_idx = -1
        self._sync_ui_from_project()

    def _on_decor_region_table_selected(self) -> None:
        if self._syncing_region_ui:
            return
        row = self.tbl_decor_regions.currentRow()
        if 0 <= row < len(self.project.decor_regions) and row != self._active_region_idx:
            self._active_region_idx = row
            self._sync_ui_from_project()

    def _on_active_region_params_changed(self, *_args) -> None:
        if self._syncing_region_ui:
            return
        if 0 <= self._active_region_idx < len(self.project.decor_regions):
            act = self.project.decor_regions[self._active_region_idx]
            act.image_path = self.ed_image.text().strip()
            act.image_offset_xy = [float(self.sp_off_x.value()), float(self.sp_off_y.value())]
            act.image_scale = float(self.sp_scale.value())
            act.image_rotation_deg = float(self.sp_rot.value())
            act.projection_mode = self.cb_proj_mode.currentText()
            act.image_fit_mode = self.cb_fit_mode.currentText()
            act.image_crop_uv = [
                float(self.sp_crop_u0.value()),
                float(self.sp_crop_v0.value()),
                max(float(self.sp_crop_u0.value()) + 0.01, float(self.sp_crop_u1.value())),
                max(float(self.sp_crop_v0.value()) + 0.01, float(self.sp_crop_v1.value())),
            ]
            self._refresh_decor_regions_table()
            self._update_live_viewport_overlays()
        self.viewport3d.set_image_transform_state(self.sp_off_x.value(), self.sp_off_y.value(), self.sp_rot.value())

    def _on_viewport_region_faces_picked(self, face_ids: list, op: str) -> None:
        self._push_undo_snapshot()
        act = self._ensure_active_region()
        cur_set = set(int(f) for f in act.face_ids)
        incoming = [int(f) for f in (face_ids or [])]
        if op == "clear":
            cur_set.clear()
        elif op in {"set", "replace"}:
            cur_set = set(incoming)
        elif op == "add":
            cur_set.update(incoming)
        elif op == "remove":
            cur_set.difference_update(incoming)
        act.face_ids = sorted(cur_set)
        if act.face_ids:
            self.project.selection_workflow_mode = "selected_surfaces"
        self._refresh_decor_regions_table()
        self._update_live_viewport_overlays()

    def _on_select_faces_by_axis(self) -> None:
        if self._loaded_mesh is None:
            m_p = resolve_resource_path(self.project.model_path)
            if m_p.is_file():
                self._load_mesh_into_studio(m_p, check_invalidation=False)
        if self._loaded_mesh is None:
            return
        axis_mode = self.cb_axis.currentText()
        be = str(self.cb_compute_backend.currentData() or getattr(self.project, "compute_backend", "gpu_auto") or "gpu_auto")
        fids = select_faces_by_axis(self._loaded_mesh, axis_mode, min_normal_cos=0.25, compute_backend=be)
        self._push_undo_snapshot()
        act = self._ensure_active_region()
        act.face_ids = sorted(set(int(f) for f in fids))
        self._refresh_decor_regions_table()
        self._update_live_viewport_overlays()
        self.statusBar().showMessage(f"Shortcut asse '{axis_mode}': {len(act.face_ids)} triangoli selezionati in {act.name}.")

    def _refresh_roi_table(self) -> None:
        regs = list(getattr(self.project, "roi_regions", []) or [])
        self.roi_table.setRowCount(len(regs))
        for r, reg in enumerate(regs):
            cs_label = reg.get("coord_space") or self.project.roi_coord_space
            self.roi_table.setItem(r, 0, QTableWidgetItem(str(reg.get("name", f"ROI_{r+1}"))))
            self.roi_table.setItem(r, 1, QTableWidgetItem(f"{reg.get('shape', 'rect')} [{cs_label}]"))
            self.roi_table.setItem(r, 2, QTableWidgetItem(json.dumps(reg.get("points", []))))
        if regs:
            self.lbl_roi_status.setText(f"{len(regs)} ROI esplicite attive ({self.project.roi_coord_space})")
        else:
            self.lbl_roi_status.setText("Nessuna ROI (ottimizzazione UNIFORME su tutta la superficie)")
        self.viewport3d.set_roi_regions(regs)

    def _on_add_roi_rect(self) -> None:
        from engine.optics.roi import validate_roi_regions
        u0, v0 = float(self.sp_roi_u0.value()), float(self.sp_roi_v0.value())
        u1, v1 = float(self.sp_roi_u1.value()), float(self.sp_roi_v1.value())
        cand = {
            "name": f"ROI_{len(self.project.roi_regions) + 1}",
            "shape": "rect",
            "points": [[min(u0, u1), min(v0, v1)], [max(u0, u1), max(v0, v1)]],
            "priority_weight": 1.0,
            "enabled": True,
            "coord_space": str(self.project.roi_coord_space),
        }
        try:
            validated = validate_roi_regions([cand])[0]
        except Exception as exc:
            if os.environ.get("SURFACEFORGE_NO_DIALOGS") != "1":
                QMessageBox.warning(self, "ROI Non Valida", str(exc))
            return
        self._push_undo_snapshot()
        self.project.roi_regions.append(validated.to_dict())
        self._refresh_roi_table()

    def _on_remove_roi(self) -> None:
        if not self.project.roi_regions:
            return
        row = self.roi_table.currentRow()
        idx = row if 0 <= row < len(self.project.roi_regions) else (len(self.project.roi_regions) - 1)
        self._push_undo_snapshot()
        self.project.roi_regions.pop(idx)
        self._refresh_roi_table()

    def _on_clear_rois(self) -> None:
        if not self.project.roi_regions:
            return
        self._push_undo_snapshot()
        self.project.roi_regions = []
        self._refresh_roi_table()

    def _on_viewport_roi_changed(self, regions: list) -> None:
        self._push_undo_snapshot()
        self.project.roi_regions = [dict(r) for r in regions]
        self._refresh_roi_table()

    def _on_compare_pareto(self) -> None:
        self._sync_project_from_ui()
        self._set_busy(True)
        self.progress.setValue(0)
        self._pareto_worker = ParetoBenchmarkWorker(self.project)
        self._pareto_worker.progress.connect(self._on_worker_progress)
        self._pareto_worker.finished_ok.connect(self._on_pareto_finished)
        self._pareto_worker.failed.connect(self._on_worker_error)
        self._pareto_worker.cancelled.connect(self._on_worker_cancelled)
        self._pareto_worker.start()

    def _on_pareto_finished(self, report: dict) -> None:
        self._set_busy(False)
        self.project.last_pareto_report = report
        self._write_autosave()
        rows = list(report.get("candidates") or [])
        lines = [
            "=== CONFRONTO PARETO SMART HYBRID vs BASELINE P0 (SIMULATED / ESTIMATED POST-CLAMP) ===",
            f"Note: {report.get('estimation_note')} | Fonte ottica: {report.get('calibration_source')}",
            "Profilo | Non-Dominata | ROI/Glob dE2000 | Glob dE2000 | Swap Z st. | dSwap vs P0 | Scarto g | Gate P0",
        ]
        for r in rows:
            lines.append(
                f"{r['name']} | {r['is_pareto_nondominated']} | {r['roi_or_global_delta_e']} | "
                f"{r['global_delta_e']} | {r['estimated_total_swaps']} | {r.get('delta_swaps_vs_p0', 0)} | "
                f"{r['estimated_flush_waste_g']} | {r['gate_passed']}"
            )
        prev = self.txt_report.toPlainText()
        self.txt_report.setPlainText(("\n\n".join([prev, "\n".join(lines)]) if prev else "\n".join(lines)))
        self.statusBar().showMessage("Confronto Pareto SMART HYBRID vs Baseline P0 completato (stimato post-clamp).")

    def _on_run_engine(
        self,
        _checked: bool = False,
        *,
        conservative_extra_margin_mm: float = 0.0,
        inject_fault_mode: str = "",
        isolate_override: bool | None = None,
    ) -> None:
        isolate_proc = (
            bool(isolate_override)
            if isolate_override is not None
            else (os.environ.get("SURFACEFORGE_ISOLATE_ENGINE_WORKER", "1") != "0")
        )
        if self._native_state_tainted and not isolate_proc:
            msg = (
                "Stato nativo in-process invalidato dopo una precedente eccezione di memoria.\n\n"
                "Chiudi e riavvia SurfaceForge Studio prima di eseguire una nuova elaborazione."
            )
            self.statusBar().showMessage("Bloccato fail-closed: stato nativo invalidato, riavvio richiesto.")
            if not self._is_headless_or_nodialog():
                QMessageBox.critical(self, "Riavvio Richiesto", msg)
            return
        self._push_undo_snapshot()
        wf_mode = str(getattr(self.project, "selection_workflow_mode", "selected_surfaces") or "selected_surfaces")
        has_sel_faces = any(
            bool(getattr(r, "enabled", True)) and len(getattr(r, "face_ids", []) or []) > 0
            for r in list(getattr(self.project, "decor_regions", []) or [])
        )
        if self.project.use_nondestructive_engine and wf_mode == "selected_surfaces" and not has_sel_faces:
            msg = (
                "Nessuna superficie 3D selezionata (0 facce).\n\n"
                "Seleziona la zona da decorare cliccando sul modello 3D con Patch Curva, Pennello o Lazo "
                "prima di avviare la generazione: il fallback automatico sull'asse +Z è disabilitato."
            )
            self.statusBar().showMessage("Bloccato fail-closed: nessuna superficie 3D selezionata.")
            if not self._is_headless_or_nodialog():
                QMessageBox.warning(self, "Selezione Superficie Mancante", msg)
            return

        self._last_exported_3mfs = []
        self._last_module_layouts = []
        self._last_preview_3mfs = []
        self._last_nd_result = None
        self._last_part_tolerances = {}
        self._last_failed_diagnostic = None
        self._last_worker_isolation_mode = "isolated_subprocess" if isolate_proc else "in_process"
        self.viewport3d.clear_final_solid_meshes()
        self.viewport3d.set_problem_cells(None, None, None)
        trim_info: dict[str, object] | None = None
        if isolate_proc:
            trim_info = self.release_transient_caches_for_isolated_run()
        else:
            gc.collect()
        self.btn_split_plates.setEnabled(False)
        self._set_busy(True)
        self.progress.setValue(0)
        sel_faces_total = sum(
            len(getattr(r, "face_ids", []) or [])
            for r in list(getattr(self.project, "decor_regions", []) or [])
            if bool(getattr(r, "enabled", True))
        )
        LOGGER.info(
            "Avvio EngineRunWorker (pid=%d, build=%s, isolated=%s, res=%s, backend=%s, sel_faces=%d, trim_info=%s)",
            os.getpid(),
            self.build_meta.get("build_sha", "unknown"),
            isolate_proc,
            getattr(self.project, "resolution_mm_per_px", None),
            getattr(self.project, "compute_backend", "gpu_auto"),
            sel_faces_total,
            json.dumps(trim_info) if trim_info is not None else "none",
        )
        self._engine_worker = EngineRunWorker(
            self.project,
            preloaded_mesh=None if isolate_proc else self._loaded_mesh,
            preloaded_raycaster=None if isolate_proc else self._loaded_raycaster,
            conservative_extra_margin_mm=float(conservative_extra_margin_mm),
            isolate_process=isolate_proc,
            inject_fault_mode=str(inject_fault_mode or ""),
        )
        self._engine_worker.progress.connect(self._on_worker_progress)
        self._engine_worker.finished_ok.connect(self._on_engine_finished)
        self._engine_worker.failed_diagnostic.connect(self._on_engine_failed_diagnostic)
        self._engine_worker.failed.connect(self._on_worker_error)
        self._engine_worker.cancelled.connect(self._on_worker_cancelled)
        self._engine_worker.start()

    def _on_engine_failed_diagnostic(self, diag: dict) -> None:
        """Preserve active mesh/selection/live artwork and highlight offending zones on 3D geometry gate failure."""
        self._last_failed_diagnostic = dict(diag or {})
        reduced = self._last_failed_diagnostic.get("reduced_cells_world_xyz") or []
        excluded = self._last_failed_diagnostic.get("excluded_cells_world_xyz") or []
        failed = self._last_failed_diagnostic.get("failed_cells_world_xyz") or []
        self.viewport3d.set_problem_cells(reduced, excluded, failed)
        awr = self._last_failed_diagnostic.get("adaptive_wall_repair") or {}
        ca = self._last_failed_diagnostic.get("collision_audit") or {}
        ra = self._last_failed_diagnostic.get("region_audit") or []
        ra0 = ra[0] if isinstance(ra, list) and ra and isinstance(ra[0], dict) else {}
        gi0 = ra0.get("grid_info") if isinstance(ra0.get("grid_info"), dict) else {}
        rep_txt = (
            "=== GATE GEOMETRICO FALLITO (EXPORT 3MF BLOCCATO) ===\n"
            f"Selezione 3D e anteprima live preservate (nessun export obsoleto emesso).\n"
            f"Backend calcolo effettivo: {self._last_failed_diagnostic.get('compute_backend_used', 'N/D')} "
            f"(richiesto={self._last_failed_diagnostic.get('compute_backend_requested', 'N/D')})\n"
            f"Copertura su celle valide: {ra0.get('painted_coverage_pct', 'N/D')}% | "
            f"Celle non decorabili (parete/pendenza nativa): {ra0.get('unpaintable_cells', 'N/D')} | "
            f"Perdita da riparazione adattiva locale: {awr.get('coverage_loss_pct', 'N/D')}% "
            f"(escluse adattive={awr.get('excluded_cells_count', 'N/D')})\n"
            f"Risoluzione richiesta vs effettiva: {gi0.get('requested_mm_per_px', 'N/D')} mm/px -> "
            f"{gi0.get('effective_mm_per_px_u', 'N/D')}x{gi0.get('effective_mm_per_px_v', 'N/D')} mm/px "
            f"(clamped_by_budget={gi0.get('clamped_by_budget', False)})\n"
            f"Zone Critiche evidenziate in 3D: ridotte={len(reduced)}, escluse={len(excluded)}, fallite={len(failed)}.\n"
            f"Errori:\n" + "\n".join(f" - {f}" for f in (self._last_failed_diagnostic.get("failures") or [])) + "\n\n"
            f"Adattamento Locale Spessore:\n{json.dumps({k: v for k, v in awr.items() if 'world_xyz' not in k}, indent=2)}\n\n"
            f"Audit Volumi & Complementarità:\n{json.dumps(ca, indent=2)}\n"
        )
        self.txt_report.setPlainText(rep_txt)
        self.statusBar().showMessage(
            f"Gate geometrico fallito: evidenziate {len(failed)} celle critiche in 3D (anteprima preservata)."
        )

    def save_last_diagnostic_report(self, out_dir: Path | str | None = None) -> Path | None:
        """Persist last failed diagnostic bundle cleanly inside local user data directory."""
        if not self._last_failed_diagnostic:
            return None
        target_dir = Path(out_dir) if out_dir is not None else (get_user_data_dir() / "diagnostics")
        target_dir.mkdir(parents=True, exist_ok=True)
        out_path = target_dir / "last_geometry_gate_diagnostic.json"
        out_path.write_text(json.dumps(self._last_failed_diagnostic, indent=2), encoding="utf-8")
        return out_path

    def release_transient_caches_for_isolated_run(self) -> dict[str, object]:
        """Release heavy CPU parent caches (BVH, CSR adjacency, viewport caches, undo bloat) before spawning child."""
        pre_mem = read_process_memory_mb()
        self.viewport3d.release_transient_caches(keep_gpu_visuals=True)
        if self._loaded_raycaster is not None:
            try:
                self._loaded_raycaster.release_bvh()
            except Exception:
                pass
        if self._loaded_mesh is not None:
            clear_mesh_selection_index_cache(self._loaded_mesh)
            if hasattr(self._loaded_mesh, "_cache"):
                try:
                    self._loaded_mesh._cache.clear()
                except Exception:
                    pass
        if len(self._undo_stack) > 5:
            self._undo_stack = self._undo_stack[-5:]
        gc.collect()
        trimmed_os = trim_process_working_set_best_effort()
        return {
            "pre_trim_mb": pre_mem,
            "post_trim_mb": read_process_memory_mb(),
            "os_ws_trimmed": bool(trimmed_os),
            "system_memory_gb": read_system_memory_gb(),
        }

    def release_final_result_memory(self) -> dict[str, object]:
        """Release cached final solids/meshes from GUI memory and report post-release tree RAM."""
        self._last_nd_result = None
        self.viewport3d.clear_final_solid_meshes()
        gc.collect()
        return {
            "process_tree_mb": read_process_tree_memory_mb(),
            "system_memory_gb": read_system_memory_gb(),
        }

    def _on_split_plates(self) -> None:
        fallback_3mf = Path(self._last_exported_3mfs[0]) if self._last_exported_3mfs else None
        if self._last_nd_result is None and (fallback_3mf is None or not fallback_3mf.is_file()):
            return
        self._sync_project_from_ui()
        self._set_busy(True)
        self.progress.setValue(0)
        self._split_worker = OptionalPlateSplitWorker(
            self._last_nd_result,
            self.project,
            self.project.output_dir,
            integral_3mf_path=fallback_3mf,
            part_tolerances=self._last_part_tolerances,
        )
        self._split_worker.progress.connect(self._on_worker_progress)
        self._split_worker.finished_ok.connect(self._on_split_finished)
        self._split_worker.failed.connect(self._on_worker_error)
        self._split_worker.cancelled.connect(self._on_worker_cancelled)
        self._split_worker.start()

    def _on_split_finished(self, res: dict) -> None:
        self._set_busy(False)
        self._last_exported_3mfs = list(res.get("exported_3mf") or [])
        self._last_module_layouts = list((res.get("split_summary") or {}).get("modules", []))
        split_summary = res.get("split_summary") or {}
        hdr = (
            f"\n\n=== PREPARAZIONE PIATTI OPZIONALE ({res.get('printer_profile')} | {res.get('elapsed_s')} s) ===\n"
            f"Modalità: split_for_printer | Certificazione fit macchina: {res.get('machine_fit_certified')}\n"
            f"Split Info:\n{json.dumps({k: v for k, v in split_summary.items() if k != 'exported_paths'}, indent=2)}\n"
            f"3MF Moduli Piatti:\n" + "\n".join(self._last_exported_3mfs)
        )
        self.txt_report.setPlainText((self.txt_report.toPlainText() + hdr).strip())
        self.statusBar().showMessage(
            f"Preparazione piatti completata ({len(self._last_exported_3mfs)} 3MF su {res.get('printer_profile')})."
        )

    def _on_slice_offline(self) -> None:
        if not self._last_exported_3mfs:
            p, _ = QFileDialog.getOpenFileName(
                self, "Seleziona 3MF da sliciare offline", str(resolve_output_dir(self.project.output_dir)), "3MF (*.3mf)"
            )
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
        if self._pareto_worker and self._pareto_worker.isRunning():
            self._pareto_worker.cancel()
        if self._split_worker and self._split_worker.isRunning():
            self._split_worker.cancel()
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
        self._last_nd_result = res.get("nd_result")
        self._last_part_tolerances = dict(res.get("part_tolerances") or {})
        self._set_busy(False)
        is_functional = bool(res.get("is_functional_printable", False))

        self.lbl_orig_img.setPixmap(_np_to_pixmap(res["target_srgb"]))
        self.lbl_sim_img.setPixmap(_np_to_pixmap(res["simulated_srgb"]))
        self.viewport3d.set_uv_image(res["simulated_srgb"])
        info_txt = (
            f"Studio v{STUDIO_VERSION} ({res['engine_used']} | {res.get('compute_backend_used', 'cpu')}) | "
            f"ΔE2000={res['metrics']['mean_delta_e_2000']:.2f} | SSIM={res['metrics']['ssim']:.3f}"
        )
        final_meshes = res.get("final_meshes") or {}
        if final_meshes:
            self.viewport3d._info_text = info_txt
            self.viewport3d.set_final_solid_meshes(
                final_meshes,
                res.get("filament_colors_rgb01"),
            )
        else:
            self.viewport3d.set_mesh_data(
                res["pts_3d"],
                res["cols_3d"],
                res["nrms_3d"],
                info_text=info_txt,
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

        stage_prof = res.get("stage_profile") or {}
        be_details = res.get("compute_backend_details") or {}
        cov_audit = res.get("coverage_audit") or {}
        awr_ok = res.get("adaptive_wall_repair") or {}
        self._last_failed_diagnostic = None
        self.viewport3d.set_problem_cells(
            awr_ok.get("reduced_cells_world_xyz"),
            awr_ok.get("excluded_cells_world_xyz"),
            awr_ok.get("failed_cells_world_xyz"),
        )
        awr_summary = {k: v for k, v in awr_ok.items() if "world_xyz" not in k}
        rep_txt = (
            f"=== REPORT VERIFICA FUNZIONALE ({res['elapsed_s']} s | {res['engine_used']} | backend={res.get('compute_backend_used', 'cpu')}) ===\n"
            f"Export Kind: {res.get('export_kind', 'unknown')} | Fit Macchina Certificato: {res.get('machine_fit_certified', False)}\n"
            f"Backend Calcolo (dettaglio): {json.dumps(be_details, indent=2)}\n"
            f"RAM Process Tree WS: {stage_prof.get('process_tree_ws_mb', 'N/D')} MB | Low-Memory Mode: {cov_audit.get('low_memory_mode', False)}\n"
            f"Backend per Fase: {json.dumps(stage_prof.get('per_stage_backends', {}), indent=2)}\n"
            f"Copertura vs Adattamento: decorata={cov_audit.get('painted_coverage_pct', 'N/D')}% | "
            f"non decorabili={cov_audit.get('unpaintable_cells', 'N/D')} celle | "
            f"perdita adattiva={awr_summary.get('coverage_loss_pct', 'N/D')}% ({awr_summary.get('excluded_cells_count', 'N/D')} escluse adattive)\n"
            f"Risoluzione richiesta vs effettiva: {cov_audit.get('requested_mm_per_px', 'N/D')} mm/px -> "
            f"{cov_audit.get('effective_mm_per_px_u', 'N/D')}x{cov_audit.get('effective_mm_per_px_v', 'N/D')} mm/px "
            f"(clamped_by_budget={cov_audit.get('clamped_by_budget', False)})\n"
            f"Adattamento Locale Spessore: {json.dumps(awr_summary, indent=2)}\n\n"
            f"Copertura Proiezione:\n{json.dumps(cov_audit, indent=2)}\n\n"
            f"Profilo Risorse & Fasi:\n{json.dumps(stage_prof, indent=2)}\n\n"
            f"Regioni & Facce Intatte:\n{json.dumps({'region_audit': res.get('region_audit', {}), 'unselected_faces_intact': res.get('unselected_faces_intact', {})}, indent=2)}\n\n"
            f"ROI Esplicita:\n{json.dumps(res.get('roi_summary', {}), indent=2)}\n\n"
            f"Ottica Post-Clamp (da solidi finali — SIMULATED):\n{json.dumps(res.get('post_clamp_optics', {}), indent=2)}\n\n"
            f"Costi Sezioni Layer Z (ESTIMATED, NON misurati):\n{json.dumps(res.get('layer_cost_estimate', {}), indent=2)}\n\n"
            f"Collisioni & Conservazione Volume:\n{json.dumps(res.get('collision_audit', {}), indent=2)}\n\n"
            f"Spessori & Pareti Sottili:\n{json.dumps(res.get('thickness_audit', {}), indent=2)}\n\n"
            f"Metriche Ottiche (post-clamp SIMULATED):\n{json.dumps(res['metrics'], indent=2)}\n\n"
            f"3MF Esportati:\n" + "\n".join(res["exported_3mf"])
        )
        self.txt_report.setPlainText(rep_txt)
        self._update_workflow_stepper()
        self._refresh_hw_telemetry()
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
        worker_obj = self.sender()
        if getattr(worker_obj, "native_state_tainted", False):
            self._native_state_tainted = True
            self._loaded_raycaster = None
            if self._loaded_mesh is not None and hasattr(self._loaded_mesh, "_cache"):
                self._loaded_mesh._cache.clear()
        crash_p = getattr(worker_obj, "last_crash_diagnostic_path", None)
        if crash_p is not None:
            self._last_crash_diagnostic_path = crash_p
        self._set_busy(False)
        self._last_exported_3mfs = []
        self._last_module_layouts = []
        self.progress.setValue(0)
        LOGGER.error(
            "Errore worker (pid=%d, build=%s, isolation=%s, crash_diag=%s): %s",
            os.getpid(),
            self.build_meta.get("build_sha", "unknown"),
            self._last_worker_isolation_mode or "unknown",
            str(crash_p) if crash_p is not None else "none",
            msg,
        )
        if os.environ.get("SURFACEFORGE_NO_DIALOGS") != "1":
            if self._last_failed_diagnostic is not None:
                box = QMessageBox(self)
                box.setIcon(QMessageBox.Icon.Critical)
                box.setWindowTitle("Gate Geometrico Bloccato — Azioni Diagnostiche")
                box.setText(
                    "L'esportazione 3MF è stata bloccata per proteggere l'integrità strutturale.\n"
                    "Le zone critiche sono evidenziate in rosso/ambra nella vista 3D e la selezione resta attiva.\n\n"
                    + msg
                )
                btn_recalc = box.addButton("Ricalcola Conservativamente (+0.10 mm)", QMessageBox.ButtonRole.AcceptRole)
                btn_save = box.addButton("Salva Report Diagnostico Locale", QMessageBox.ButtonRole.ActionRole)
                box.addButton("Chiudi", QMessageBox.ButtonRole.RejectRole)
                box.exec()
                clicked = box.clickedButton()
                if clicked is btn_save:
                    saved_p = self.save_last_diagnostic_report()
                    if saved_p is not None:
                        self.statusBar().showMessage(f"Report diagnostico locale salvato: {saved_p}")
                elif clicked is btn_recalc:
                    self._on_run_engine(conservative_extra_margin_mm=0.10)
                    return
            else:
                QMessageBox.critical(self, "Errore SurfaceForge", msg)
        self.statusBar().showMessage("Operazione interrotta con errore.")
