"""Lightweight Before/After Comparison and Microstock Quality Report Dialog."""

from pathlib import Path
from typing import Optional, Tuple
from PIL import Image
from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPixmap
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QScrollArea,
    QSplitter,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from stockpixel.config import (
    COLOR_BACKGROUND,
    COLOR_BORDER,
    COLOR_ERROR,
    COLOR_PRIMARY,
    COLOR_SUCCESS,
    COLOR_SURFACE,
    COLOR_TEXT_PRIMARY,
    COLOR_TEXT_SECONDARY,
    COLOR_WARNING,
)
from stockpixel.core.quality_checker import MicrostockQualityChecker, QualityReport
from stockpixel.core.queue_manager import ImageItem
from stockpixel.utils.logger import logger


class SyncScrollArea(QScrollArea):
    """QScrollArea that emits relative scroll changes to keep another pane synchronized."""

    relative_scrolled = Signal(float, float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWidgetResizable(True)
        self.setAlignment(Qt.AlignCenter)
        self._is_syncing = False

        self.horizontalScrollBar().valueChanged.connect(self._on_scroll)
        self.verticalScrollBar().valueChanged.connect(self._on_scroll)

    def _on_scroll(self):
        if self._is_syncing:
            return

        h_bar = self.horizontalScrollBar()
        v_bar = self.verticalScrollBar()

        h_rel = h_bar.value() / max(1, h_bar.maximum()) if h_bar.maximum() > 0 else 0.0
        v_rel = v_bar.value() / max(1, v_bar.maximum()) if v_bar.maximum() > 0 else 0.0

        self.relative_scrolled.emit(h_rel, v_rel)

    def set_relative_scroll(self, h_rel: float, v_rel: float):
        """Sets scrollbars to match relative position without infinite feedback."""
        self._is_syncing = True
        try:
            h_bar = self.horizontalScrollBar()
            v_bar = self.verticalScrollBar()

            h_bar.setValue(int(h_rel * h_bar.maximum()))
            v_bar.setValue(int(v_rel * v_bar.maximum()))
        finally:
            self._is_syncing = False



class _PreviewLoadWorker(QThread):
    """Loads proxy images and runs the quality check off the UI thread."""

    loaded = Signal(dict)

    def __init__(self, item: ImageItem, parent=None):
        super().__init__(parent)
        self._item = item

    @staticmethod
    def _proxy_qimage(path: Path, max_dim: int = 2048):
        try:
            with Image.open(path) as im:
                size = im.size
                work = im.convert("RGBA")
            work.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
            data = work.tobytes()
            qimg = QImage(data, work.width, work.height, work.width * 4, QImage.Format_RGBA8888).copy()
            del work
            return qimg, size
        except Exception as exc:
            logger.error(f"Preview proxy load failed for {path}: {exc}")
            return None, None

    def run(self):
        payload = {}
        item = self._item
        if item.path.exists():
            qimg, size = self._proxy_qimage(item.path)
            payload["orig_qimage"] = qimg
            payload["orig_size"] = size
        up_path = item.preferred_output_path
        if up_path is not None:
            qimg, size = self._proxy_qimage(up_path)
            payload["up_qimage"] = qimg
            payload["up_size"] = size
            payload["up_name"] = up_path.name
        target = up_path or item.path
        report = None
        if target is not None and Path(target).exists():
            try:
                report = MicrostockQualityChecker.analyze(Path(target))
            except Exception as exc:
                logger.error(f"Quality check failed in worker: {exc}")
        payload["report"] = report
        self.loaded.emit(payload)
class PreviewDialog(QDialog):
    """Before/After visual comparison and microstock quality validation dialog."""

    ZOOM_LEVELS = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0]

    def __init__(self, item: ImageItem, parent=None):
        super().__init__(parent)
        self.item = item
        self.setWindowTitle(f"StockPixel AI - Preview & Quality Check: {item.filename}")
        self.resize(1020, 720)
        self.setMinimumSize(850, 600)

        self.zoom_factor: float = 1.0
        self.original_pixmap: Optional[QPixmap] = None
        self.upscaled_pixmap: Optional[QPixmap] = None

        self._init_ui()
        self._start_async_load()

    def _init_ui(self):
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(16, 14, 16, 14)
        main_layout.setSpacing(10)

        # Tab Widget: Tab 1 = Comparison, Tab 2 = Quality Report
        self.tabs = QTabWidget(self)

        # Tab 1: Before / After Comparison
        tab_compare = QWidget()
        compare_layout = QVBoxLayout(tab_compare)
        compare_layout.setContentsMargins(8, 8, 8, 8)
        compare_layout.setSpacing(8)

        # Zoom Toolbar
        toolbar = QHBoxLayout()
        toolbar.setSpacing(8)

        self.btn_zoom_out = QPushButton("🔍− Zoom Out", self)
        self.btn_zoom_out.clicked.connect(self._zoom_out)
        toolbar.addWidget(self.btn_zoom_out)

        self.lbl_zoom = QLabel("100%", self)
        self.lbl_zoom.setStyleSheet("font-weight: 600; min-width: 50px;")
        self.lbl_zoom.setAlignment(Qt.AlignCenter)
        toolbar.addWidget(self.lbl_zoom)

        self.btn_zoom_in = QPushButton("🔍+ Zoom In", self)
        self.btn_zoom_in.clicked.connect(self._zoom_in)
        toolbar.addWidget(self.btn_zoom_in)

        self.btn_zoom_fit = QPushButton("Fit to Window", self)
        self.btn_zoom_fit.clicked.connect(self._zoom_fit)
        toolbar.addWidget(self.btn_zoom_fit)

        self.btn_zoom_100 = QPushButton("100% Actual", self)
        self.btn_zoom_100.clicked.connect(self._zoom_actual)
        toolbar.addWidget(self.btn_zoom_100)

        toolbar.addStretch()

        self.lbl_dimensions_info = QLabel("", self)
        self.lbl_dimensions_info.setObjectName("labelSecondary")
        toolbar.addWidget(self.lbl_dimensions_info)

        compare_layout.addLayout(toolbar)

        # Splitter housing Left (Original) and Right (Upscaled) Panes
        splitter = QSplitter(Qt.Horizontal, self)

        # Left Pane: Original
        left_box = QFrame(self)
        left_box.setObjectName("cardFrame")
        left_layout = QVBoxLayout(left_box)
        left_layout.setContentsMargins(6, 6, 6, 6)
        left_layout.setSpacing(4)

        self.lbl_title_orig = QLabel("Original (Before)", self)
        self.lbl_title_orig.setStyleSheet("font-weight: 600; color: #64748B;")
        left_layout.addWidget(self.lbl_title_orig)

        self.scroll_orig = SyncScrollArea(self)
        self.lbl_img_orig = QLabel(self)
        self.lbl_img_orig.setAlignment(Qt.AlignCenter)
        self.scroll_orig.setWidget(self.lbl_img_orig)
        left_layout.addWidget(self.scroll_orig)

        splitter.addWidget(left_box)

        # Right Pane: Upscaled
        right_box = QFrame(self)
        right_box.setObjectName("cardFrame")
        right_layout = QVBoxLayout(right_box)
        right_layout.setContentsMargins(6, 6, 6, 6)
        right_layout.setSpacing(4)

        self.lbl_title_upscaled = QLabel("Upscaled (After)", self)
        self.lbl_title_upscaled.setStyleSheet(f"font-weight: 600; color: {COLOR_PRIMARY};")
        right_layout.addWidget(self.lbl_title_upscaled)

        self.scroll_upscaled = SyncScrollArea(self)
        self.lbl_img_upscaled = QLabel(self)
        self.lbl_img_upscaled.setAlignment(Qt.AlignCenter)
        self.scroll_upscaled.setWidget(self.lbl_img_upscaled)
        right_layout.addWidget(self.scroll_upscaled)

        splitter.addWidget(right_box)
        splitter.setSizes([500, 500])

        # Synchronize Scrollbars
        self.scroll_orig.relative_scrolled.connect(self.scroll_upscaled.set_relative_scroll)
        self.scroll_upscaled.relative_scrolled.connect(self.scroll_orig.set_relative_scroll)

        compare_layout.addWidget(splitter, stretch=1)
        self.tabs.addTab(tab_compare, "🖼️ Visual Comparison")

        # Tab 2: Microstock Quality Report
        tab_quality = QWidget()
        quality_layout = QVBoxLayout(tab_quality)
        quality_layout.setContentsMargins(12, 12, 12, 12)
        quality_layout.setSpacing(10)

        # Header Summary Box
        self.summary_box = QFrame(self)
        self.summary_box.setObjectName("cardFrame")
        sum_layout = QHBoxLayout(self.summary_box)
        sum_layout.setContentsMargins(16, 12, 16, 12)
        sum_layout.setSpacing(20)

        self.lbl_quality_badge = QLabel("ANALYZING...", self)
        self.lbl_quality_badge.setStyleSheet(
            "font-size: 16px; font-weight: 700; padding: 6px 14px; border-radius: 6px; background-color: #E2E8F0;"
        )
        sum_layout.addWidget(self.lbl_quality_badge)

        self.lbl_quality_stats = QLabel("", self)
        self.lbl_quality_stats.setStyleSheet("font-size: 13px; font-weight: 500;")
        sum_layout.addWidget(self.lbl_quality_stats, stretch=1)

        quality_layout.addWidget(self.summary_box)

        # Quality Checklist Table
        self.table_checks = QTableWidget(self)
        self.table_checks.setColumnCount(4)
        self.table_checks.setHorizontalHeaderLabels(["Check Item", "Status", "Evaluation Details", "Suggested Correction"])
        self.table_checks.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.table_checks.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.table_checks.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        self.table_checks.horizontalHeader().setSectionResizeMode(3, QHeaderView.Stretch)
        self.table_checks.verticalHeader().setVisible(False)
        self.table_checks.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table_checks.setSelectionBehavior(QTableWidget.SelectRows)
        quality_layout.addWidget(self.table_checks, stretch=1)

        # Disclaimer Box
        self.lbl_disclaimer = QLabel("", self)
        self.lbl_disclaimer.setObjectName("labelSecondary")
        self.lbl_disclaimer.setWordWrap(True)
        self.lbl_disclaimer.setStyleSheet(
            f"background-color: #F8FAFC; border: 1px solid {COLOR_BORDER}; border-radius: 6px; padding: 10px; font-size: 11px;"
        )
        quality_layout.addWidget(self.lbl_disclaimer)

        self.tabs.addTab(tab_quality, "📋 Microstock Quality Report")

        main_layout.addWidget(self.tabs, stretch=1)

        # Bottom Close Button
        btn_box = QHBoxLayout()
        btn_box.addStretch()
        btn_close = QPushButton("Close", self)
        btn_close.clicked.connect(self.accept)
        btn_box.addWidget(btn_close)
        main_layout.addLayout(btn_box)

    def _start_async_load(self):
        self.lbl_title_orig.setText("Loading preview...")
        self._load_worker = _PreviewLoadWorker(self.item, self)
        self._load_worker.loaded.connect(self._on_preview_loaded)
        self._load_worker.start()

    def _on_preview_loaded(self, payload):
        orig_q = payload.get("orig_qimage")
        if orig_q is not None:
            self.original_pixmap = QPixmap.fromImage(orig_q)
            w, h = payload.get("orig_size") or (self.original_pixmap.width(), self.original_pixmap.height())
            self.lbl_title_orig.setText(f"Original: {w} \u00d7 {h} px")
        up_q = payload.get("up_qimage")
        if up_q is not None:
            self.upscaled_pixmap = QPixmap.fromImage(up_q)
            w, h = payload.get("up_size") or (self.upscaled_pixmap.width(), self.upscaled_pixmap.height())
            up_name = payload.get("up_name", "")
            self.lbl_title_upscaled.setText(f"Upscaled: {w} \u00d7 {h} px ({up_name})")
            if payload.get("orig_size"):
                ow, oh = payload["orig_size"]
                self.lbl_dimensions_info.setText(f"Original: {ow} \u00d7 {oh} \u2192 Upscaled: {w} \u00d7 {h}")
        else:
            self.lbl_title_upscaled.setText("Upscaled (Not yet processed)")
            self.lbl_img_upscaled.setText("This image has not been upscaled yet.\nStart upscaling to view the enhanced result.")
            self.lbl_img_upscaled.setStyleSheet("color: #64748B; font-weight: 500;")
        report = payload.get("report")
        if report is not None:
            self._apply_quality_report(report)
        self._render_zoom()
        QTimer.singleShot(50, self._zoom_fit)

    def closeEvent(self, event):
        worker = getattr(self, "_load_worker", None)
        if worker is not None and worker.isRunning():
            if worker.wait(30000):
                event.accept()
            else:
                event.ignore()
            return
        event.accept()

    def _render_zoom(self):
        """Scales and applies pixmaps according to current zoom factor."""
        self.lbl_zoom.setText(f"{int(self.zoom_factor * 100)}%")

        if self.original_pixmap and not self.original_pixmap.isNull():
            w = max(1, int(self.original_pixmap.width() * self.zoom_factor))
            h = max(1, int(self.original_pixmap.height() * self.zoom_factor))
            scaled = self.original_pixmap.scaled(
                w, h, Qt.KeepAspectRatio, Qt.SmoothTransformation
            )
            self.lbl_img_orig.setPixmap(scaled)

        if self.upscaled_pixmap and not self.upscaled_pixmap.isNull():
            w = max(1, int(self.upscaled_pixmap.width() * self.zoom_factor))
            h = max(1, int(self.upscaled_pixmap.height() * self.zoom_factor))
            scaled = self.upscaled_pixmap.scaled(
                w, h, Qt.KeepAspectRatio, Qt.SmoothTransformation
            )
            self.lbl_img_upscaled.setPixmap(scaled)

    def _zoom_in(self):
        current = self.zoom_factor
        for z in self.ZOOM_LEVELS:
            if z > current + 0.05:
                self.zoom_factor = z
                self._render_zoom()
                return
        self.zoom_factor = min(4.0, self.zoom_factor + 0.5)
        self._render_zoom()

    def _zoom_out(self):
        current = self.zoom_factor
        for z in reversed(self.ZOOM_LEVELS):
            if z < current - 0.05:
                self.zoom_factor = z
                self._render_zoom()
                return
        self.zoom_factor = max(0.25, self.zoom_factor - 0.25)
        self._render_zoom()

    def _zoom_actual(self):
        self.zoom_factor = 1.0
        self._render_zoom()

    def _zoom_fit(self):
        target_w = self.scroll_orig.viewport().width() - 20
        target_h = self.scroll_orig.viewport().height() - 20

        ref_pix = self.upscaled_pixmap if (self.upscaled_pixmap and not self.upscaled_pixmap.isNull()) else self.original_pixmap
        if ref_pix and not ref_pix.isNull():
            factor_w = target_w / max(1, ref_pix.width())
            factor_h = target_h / max(1, ref_pix.height())
            fit_factor = max(0.1, min(factor_w, factor_h, 1.0))
            self.zoom_factor = round(fit_factor, 2)
            self._render_zoom()

    def _apply_quality_report(self, report: QualityReport):
        # 1. Update Badge
        if report.overall_status == "PASS":
            self.lbl_quality_badge.setText("✅ PASSED")
            self.lbl_quality_badge.setStyleSheet(
                f"font-size: 15px; font-weight: 700; color: #FFFFFF; background-color: {COLOR_SUCCESS}; padding: 6px 14px; border-radius: 6px;"
            )
        elif report.overall_status == "WARNING":
            self.lbl_quality_badge.setText("⚠️ WARNINGS")
            self.lbl_quality_badge.setStyleSheet(
                f"font-size: 15px; font-weight: 700; color: #FFFFFF; background-color: {COLOR_WARNING}; padding: 6px 14px; border-radius: 6px;"
            )
        else:
            self.lbl_quality_badge.setText("❌ FAILED")
            self.lbl_quality_badge.setStyleSheet(
                f"font-size: 15px; font-weight: 700; color: #FFFFFF; background-color: {COLOR_ERROR}; padding: 6px 14px; border-radius: 6px;"
            )

        # 2. Update Stats
        self.lbl_quality_stats.setText(
            f"File: <b>{report.filename}</b> | Resolution: <b>{report.dimensions_str}</b> ({report.megapixels:.2f} MP) | "
            f"Size: <b>{report.file_size_str}</b> | Format: <b>{report.format_name}</b><br>"
            f"Passed: <span style='color:{COLOR_SUCCESS}; font-weight:600;'>{report.passed_count}</span> | "
            f"Warnings: <span style='color:{COLOR_WARNING}; font-weight:600;'>{report.warning_count}</span> | "
            f"Failed: <span style='color:{COLOR_ERROR}; font-weight:600;'>{report.failed_count}</span>"
        )

        # 3. Populate Checklist Table
        self.table_checks.setRowCount(len(report.checks))
        for row, check in enumerate(report.checks):
            # Check Name
            name_item = QTableWidgetItem(check.name)
            name_item.setFont(QFont("Segoe UI", 9, QFont.Bold))
            self.table_checks.setItem(row, 0, name_item)

            # Status
            status_item = QTableWidgetItem(check.status)
            status_item.setTextAlignment(Qt.AlignCenter)
            if check.status == "PASS":
                status_item.setForeground(QColor(COLOR_SUCCESS))
            elif check.status == "WARNING":
                status_item.setForeground(QColor(COLOR_WARNING))
            else:
                status_item.setForeground(QColor(COLOR_ERROR))
            self.table_checks.setItem(row, 1, status_item)

            # Message
            msg_item = QTableWidgetItem(check.message)
            self.table_checks.setItem(row, 2, msg_item)

            # Suggestion
            sug_item = QTableWidgetItem(check.suggestion or "—")
            self.table_checks.setItem(row, 3, sug_item)

        # 4. Disclaimer
        self.lbl_disclaimer.setText(report.disclaimer)
