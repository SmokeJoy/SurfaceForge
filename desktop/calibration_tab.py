"""Filament Optics Database & Calibration Tab for SurfaceForge Studio v0.2 Alpha."""

from __future__ import annotations

import json
from pathlib import Path
from PySide6.QtGui import QColor
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)
from PIL import Image

from calibration.fit_optical_params import evaluate_holdout_validation, load_coupon_measurements
from calibration.generate_coupon_v2_8color import generate_coupon_v2
from calibration.photo_extractor import extract_grid_coupon_photo
from desktop.runtime_paths import resolve_resource_path

DEFAULT_DB_PATH = resolve_resource_path("calibration/coupon_v2/filament_optics_db.json")


class CalibrationTabWidget(QWidget):
    """Displays simulated vs measured filament DB and guides Coupon V1/V2 physical calibration."""

    def __init__(self, db_path: Path = DEFAULT_DB_PATH, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.db_path = db_path
        self._build_ui()
        self.refresh_table()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)

        self._banner = QLabel(
            "Database Ottico Filamenti (Stato: SIMULATED fino a stampa e misura reale Coupon V1/V2 — nessun dato fisico artificiale)"
        )
        self._banner.setWordWrap(True)
        self._banner.setStyleSheet("padding: 8px; background: #2c2416; color: #f6cf70; border: 1px solid #6b521e; border-radius: 4px; font-weight: bold;")
        layout.addWidget(self._banner)

        self.table = QTableWidget(0, 8)
        self.table.setHorizontalHeaderLabels([
            "Slot", "Marca", "Materiale", "Colore", "TD (mm)", "Layer Cal.", "Origine", "Stato",
        ])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        layout.addWidget(self.table, 1)

        btn_row = QHBoxLayout()
        btn_gen_v2 = QPushButton("Genera / Verifica Coupon V2 (8 Colori)")
        btn_gen_v2.clicked.connect(self._on_generate_v2)
        btn_photo = QPushButton("Estrai Patch da Foto Coupon...")
        btn_photo.clicked.connect(self._on_extract_coupon_photo)
        btn_import_csv = QPushButton("Importa Misure CSV + Hold-Out Fit")
        btn_import_csv.clicked.connect(self._on_import_csv)
        btn_refresh = QPushButton("Aggiorna Tabella DB")
        btn_refresh.clicked.connect(self.refresh_table)
        btn_row.addWidget(btn_gen_v2)
        btn_row.addWidget(btn_photo)
        btn_row.addWidget(btn_import_csv)
        btn_row.addWidget(btn_refresh)
        layout.addLayout(btn_row)

        self._fit_log = QTextEdit()
        self._fit_log.setReadOnly(True)
        self._fit_log.setMaximumHeight(160)
        self._fit_log.setPlaceholderText(
            "Procedura guidata:\n"
            "1) Stampare Coupon V1 (1h30m B/N) o Coupon V2 (3h06m 8-colori) previa autorizzazione.\n"
            "2) Usare 'Estrai Patch da Foto Coupon...' (rettifica omografica + bilanciamento bianco + controllo glare) oppure CSV.\n"
            "3) Cliccare 'Importa Misure CSV + Hold-Out Fit' per calcolare TD, K/S e RMSE hold-out reale."
        )
        layout.addWidget(self._fit_log)

    def refresh_table(self) -> None:
        if not self.db_path.is_file():
            self.table.setRowCount(0)
            return
        db = json.loads(self.db_path.read_text(encoding="utf-8"))
        status = db.get("calibration_status", "simulated").upper()
        self._banner.setText(
            f"Database Filamenti ({self.db_path.name}) — Stato Globale: {status} | "
            "Parametri simulated provengono da letteratura e NON sostituiscono misure fisiche."
        )
        fils = db.get("filaments", [])
        self.table.setRowCount(len(fils))
        for r, entry in enumerate(fils):
            rgb = entry.get("srgb_255", [128, 128, 128])
            vals = [
                str(entry.get("slot_default", r + 1)),
                str(entry.get("brand", "Generic")),
                str(entry.get("material", "PLA")),
                str(entry.get("color_name", "")),
                f"{entry.get('beer_lambert_td_mm', 0.0):.2f}",
                "0.08 / 0.12 mm",
                "Literature prior" if entry.get("calibration_source") == "simulated" else str(entry.get("measured_date", "Measured")),
                str(entry.get("calibration_source", "simulated")).upper(),
            ]
            for c, txt in enumerate(vals):
                item = QTableWidgetItem(txt)
                if c == 3:
                    item.setBackground(QColor(rgb[0], rgb[1], rgb[2]))
                    lum = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
                    item.setForeground(QColor(15, 15, 18) if lum > 140 else QColor(245, 245, 250))
                if c == 7:
                    is_sim = entry.get("calibration_source", "simulated") == "simulated"
                    item.setForeground(QColor("#f6cf70") if is_sim else QColor("#6ee7b7"))
                item.setFlags(item.flags() ^ Qt.ItemFlag.ItemIsEditable)
                self.table.setItem(r, c, item)

    def _on_generate_v2(self) -> None:
        res = generate_coupon_v2()
        self.refresh_table()
        self._fit_log.setPlainText(
            f"Coupon V2 rigenerato con successo:\n"
            f"- 3MF: {res['threemf_path']}\n"
            f"- Patch: {res['patch_count']} su {res['part_count']} slot watertight\n"
            f"- DB: {res['db_path']}"
        )

    def _on_extract_coupon_photo(self) -> None:
        img_str, _ = QFileDialog.getOpenFileName(
            self, "Seleziona Foto Coupon V1/V2", str(resolve_resource_path("calibration")), "Images (*.png *.jpg *.jpeg)"
        )
        if not img_str:
            return
        try:
            with Image.open(img_str) as im:
                w, h = im.size
            out_csv = Path(img_str).with_suffix(".extracted.csv")
            # Default inset quad [TL, TR, BR, BL] over full coupon image (4 rows x 8 cols)
            quad = [(0.05 * w, 0.05 * h), (0.95 * w, 0.05 * h), (0.95 * w, 0.95 * h), (0.05 * w, 0.95 * h)]
            ext_res = extract_grid_coupon_photo(
                img_str, quad, rows=4, cols=8, out_csv_path=out_csv
            )
            self._fit_log.setPlainText(
                f"Estrazione fotografica completata ({len(ext_res['patches'])} patch) -> {out_csv}\n"
                f"Uniformità luce OK: {ext_res['wb_and_lighting']['lighting_uniformity_ok']} "
                f"(CV={ext_res['wb_and_lighting']['lighting_uniformity_cv']})\n"
                f"Patch con glare warning: {ext_res['glare_warnings_count']}\n"
                + json.dumps(ext_res["patches"][:4], indent=2)
            )
        except Exception as exc:
            QMessageBox.warning(self, "Estrazione Foto Coupon", f"Errore durante estrazione: {exc}")

    def _on_import_csv(self) -> None:
        path_str, _ = QFileDialog.getOpenFileName(
            self, "Seleziona CSV Misure Coupon V1/V2", str(resolve_resource_path("calibration")), "CSV Files (*.csv)"
        )
        if not path_str:
            return
        try:
            ts, labs = load_coupon_measurements(path_str)
            res = evaluate_holdout_validation(ts, labs)
            self._fit_log.setPlainText(
                f"Fitting Hold-Out completato su {path_str}:\n"
                + json.dumps(res, indent=2)
            )
        except Exception as exc:
            QMessageBox.warning(self, "Importazione Misure", f"Impossibile eseguire il fitting: {exc}")
