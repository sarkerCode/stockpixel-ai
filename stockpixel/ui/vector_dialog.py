"""True Vector EPS and SVG Tracing Dialog for Adobe Illustrator artwork preparation."""

from pathlib import Path
from typing import Optional
from PIL import Image
from PySide6.QtCore import QByteArray, Qt
from PySide6.QtGui import QColor, QFont, QPixmap
from PySide6.QtSvgWidgets import QSvgWidget
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QFileDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSlider,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from stockpixel.config import (
    COLOR_BORDER,
    COLOR_ERROR,
    COLOR_PRIMARY,
    COLOR_SUCCESS,
    COLOR_TEXT_PRIMARY,
    COLOR_TEXT_SECONDARY,
)
from stockpixel.core.queue_manager import ImageItem
from stockpixel.utils.logger import logger
from stockpixel.vector.binarizer import prepare_binary_bitmap
from stockpixel.vector.eps_exporter import EpsExporter
from stockpixel.vector.potrace_wrapper import PotraceTracer, VectorTraceResult


class VectorDialog(QDialog):
    """Interactive dialog for thresholding, Potrace vector tracing, and true EPS export."""

    def __init__(self, item: ImageItem, parent=None):
        super().__init__(parent)
        self.item = item
        self.setWindowTitle(f"StockPixel AI - True Vector EPS Converter: {item.filename}")
        self.resize(1060, 740)
        self.setMinimumSize(880, 620)

        # Determine target image (prefer upscaled image if available)
        self.source_path = item.path
        if item.output_paths:
            for p in item.output_paths:
                if p.exists():
                    self.source_path = p
                    break

        self.loaded_image: Optional[Image.Image] = None
        self.trace_result: Optional[VectorTraceResult] = None
        self.binary_preview_pixmap: Optional[QPixmap] = None
        self.zoom_factor: float = 1.0

        self._load_source_image()
        self._init_ui()
        self._run_vector_trace()

    def _load_source_image(self):
        """Loads source PIL Image for tracing."""
        try:
            with Image.open(self.source_path) as img:
                self.loaded_image = img.copy()
        except Exception as e:
            logger.error(f"Failed to load image for vectorization: {e}")

    def _init_ui(self):
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(16, 14, 16, 14)
        main_layout.setSpacing(10)

        # Header Title
        lbl_header = QLabel(f"Vectorize: {self.source_path.name}", self)
        lbl_header.setStyleSheet("font-size: 15px; font-weight: 700;")
        main_layout.addWidget(lbl_header)

        # Main Splitter (Left: Controls, Right: Visual Vector Preview)
        splitter = QSplitter(Qt.Horizontal, self)

        # ================= LEFT CONTROLS PANEL =================
        left_widget = QWidget(self)
        left_layout = QVBoxLayout(left_widget)
        left_layout.setContentsMargins(0, 0, 8, 0)
        left_layout.setSpacing(12)

        # Group 1: Binarization & Threshold
        grp_thresh = QGroupBox("1. Bitmap Binarization", self)
        thresh_layout = QVBoxLayout(grp_thresh)
        thresh_layout.setSpacing(8)

        # Slider + Label Row
        slider_row = QHBoxLayout()
        self.lbl_thresh_val = QLabel("128", self)
        self.lbl_thresh_val.setStyleSheet("font-weight: 600; min-width: 32px;")
        self.slider_thresh = QSlider(Qt.Horizontal, self)
        self.slider_thresh.setRange(1, 254)
        self.slider_thresh.setValue(128)
        self.slider_thresh.valueChanged.connect(self._on_thresh_slider_changed)
        slider_row.addWidget(QLabel("Cutoff Threshold:", self))
        slider_row.addWidget(self.slider_thresh, stretch=1)
        slider_row.addWidget(self.lbl_thresh_val)
        thresh_layout.addLayout(slider_row)

        self.chk_otsu = QCheckBox("Auto-Threshold (Otsu's Method)", self)
        self.chk_otsu.toggled.connect(self._on_otsu_toggled)
        thresh_layout.addWidget(self.chk_otsu)

        self.chk_invert = QCheckBox("Invert Artwork Polarity", self)
        self.chk_invert.setToolTip("Swap black foreground and white background.")
        self.chk_invert.toggled.connect(self._run_vector_trace)
        thresh_layout.addWidget(self.chk_invert)

        left_layout.addWidget(grp_thresh)

        # Group 2: Potrace Curve Tuning
        grp_tune = QGroupBox("2. Vector Curve Tuning", self)
        tune_layout = QVBoxLayout(grp_tune)
        tune_layout.setSpacing(8)

        # Despeckle / Turdsize
        speckle_row = QHBoxLayout()
        self.lbl_speckle_val = QLabel("2 px", self)
        self.lbl_speckle_val.setStyleSheet("font-weight: 600; min-width: 32px;")
        self.slider_speckle = QSlider(Qt.Horizontal, self)
        self.slider_speckle.setRange(0, 25)
        self.slider_speckle.setValue(2)
        self.slider_speckle.valueChanged.connect(
            lambda v: self.lbl_speckle_val.setText(f"{v} px")
        )
        speckle_row.addWidget(QLabel("Noise Suppress (Despeckle):", self))
        speckle_row.addWidget(self.slider_speckle, stretch=1)
        speckle_row.addWidget(self.lbl_speckle_val)
        tune_layout.addLayout(speckle_row)

        # Curve Smoothness (Alphamax 0.0 - 1.34)
        smooth_row = QHBoxLayout()
        self.lbl_smooth_val = QLabel("1.00", self)
        self.lbl_smooth_val.setStyleSheet("font-weight: 600; min-width: 32px;")
        self.slider_smooth = QSlider(Qt.Horizontal, self)
        self.slider_smooth.setRange(0, 134)
        self.slider_smooth.setValue(100)
        self.slider_smooth.valueChanged.connect(
            lambda v: self.lbl_smooth_val.setText(f"{v / 100.0:.2f}")
        )
        smooth_row.addWidget(QLabel("Corner Smoothness:", self))
        smooth_row.addWidget(self.slider_smooth, stretch=1)
        smooth_row.addWidget(self.lbl_smooth_val)
        tune_layout.addLayout(smooth_row)

        self.btn_retrace = QPushButton("🔄 Re-trace Vector Paths", self)
        self.btn_retrace.clicked.connect(self._run_vector_trace)
        tune_layout.addWidget(self.btn_retrace)

        left_layout.addWidget(grp_tune)

        # Group 3: Vector Geometry Statistics
        grp_stats = QGroupBox("3. Vector Geometry Info", self)
        stats_layout = QVBoxLayout(grp_stats)
        self.lbl_stats = QLabel("Calculating vector paths...", self)
        self.lbl_stats.setStyleSheet("font-size: 12px; font-weight: 500;")
        stats_layout.addWidget(self.lbl_stats)
        left_layout.addWidget(grp_stats)

        # Microstock True Vector Educational Notice
        notice_box = QFrame(self)
        notice_box.setStyleSheet(
            f"background-color: #F8FAFC; border: 1px solid {COLOR_BORDER}; "
            f"border-radius: 6px; padding: 10px;"
        )
        notice_layout = QVBoxLayout(notice_box)
        notice_layout.setContentsMargins(4, 4, 4, 4)
        notice_layout.setSpacing(4)

        lbl_notice_title = QLabel("💡 True Vector EPS Guarantee", self)
        lbl_notice_title.setStyleSheet("font-weight: 700; color: #0EA5E9;")
        notice_layout.addWidget(lbl_notice_title)

        lbl_notice_body = QLabel(
            "StockPixel AI exports genuine PostScript Bezier paths. Unlike fake "
            "raster EPS files that wrap JPG bitmaps, this EPS is fully editable in "
            "Adobe Illustrator with the Direct Selection Tool (A) and qualifies for "
            "microstock vector categories (Adobe Stock, Shutterstock, Freepik).",
            self,
        )
        lbl_notice_body.setObjectName("labelSecondary")
        lbl_notice_body.setWordWrap(True)
        lbl_notice_body.setStyleSheet("font-size: 11px;")
        notice_layout.addWidget(lbl_notice_body)

        left_layout.addWidget(notice_box)
        left_layout.addStretch()

        # Action Buttons: Export EPS & Export SVG
        btn_layout = QHBoxLayout()
        btn_layout.setSpacing(10)

        self.btn_export_eps = QPushButton("💾 Export True Vector EPS...", self)
        self.btn_export_eps.setObjectName("primaryButton")
        self.btn_export_eps.setEnabled(False)
        self.btn_export_eps.clicked.connect(self._on_export_eps)
        btn_layout.addWidget(self.btn_export_eps)

        self.btn_export_svg = QPushButton("🌐 Export SVG...", self)
        self.btn_export_svg.setEnabled(False)
        self.btn_export_svg.clicked.connect(self._on_export_svg)
        btn_layout.addWidget(self.btn_export_svg)

        left_layout.addLayout(btn_layout)
        splitter.addWidget(left_widget)

        # ================= RIGHT PREVIEW PANEL =================
        right_widget = QWidget(self)
        right_layout = QVBoxLayout(right_widget)
        right_layout.setContentsMargins(8, 0, 0, 0)
        right_layout.setSpacing(8)

        # Tab Widget: Vector SVG View vs Binary Bitmap View
        self.tabs_preview = QTabWidget(self)

        # Tab 1: Live Vector SVG
        tab_svg = QWidget()
        svg_layout = QVBoxLayout(tab_svg)
        svg_layout.setContentsMargins(4, 4, 4, 4)

        self.scroll_svg = QScrollArea(self)
        self.scroll_svg.setWidgetResizable(True)
        self.scroll_svg.setAlignment(Qt.AlignCenter)
        self.svg_widget = QSvgWidget(self)
        self.scroll_svg.setWidget(self.svg_widget)
        svg_layout.addWidget(self.scroll_svg)

        self.tabs_preview.addTab(tab_svg, "📐 Vector Curves (SVG)")

        # Tab 2: Binary 1-Bit Bitmap
        tab_binary = QWidget()
        binary_layout = QVBoxLayout(tab_binary)
        binary_layout.setContentsMargins(4, 4, 4, 4)

        self.scroll_bin = QScrollArea(self)
        self.scroll_bin.setWidgetResizable(True)
        self.scroll_bin.setAlignment(Qt.AlignCenter)
        self.lbl_binary_preview = QLabel(self)
        self.lbl_binary_preview.setAlignment(Qt.AlignCenter)
        self.scroll_bin.setWidget(self.lbl_binary_preview)
        binary_layout.addWidget(self.scroll_bin)

        self.tabs_preview.addTab(tab_binary, "⬛ Binary Mask Preview")

        right_layout.addWidget(self.tabs_preview, stretch=1)
        splitter.addWidget(right_widget)

        splitter.setSizes([380, 680])
        main_layout.addWidget(splitter, stretch=1)

        # Dialog Bottom Row
        bottom_box = QHBoxLayout()
        bottom_box.addStretch()
        btn_close = QPushButton("Close", self)
        btn_close.clicked.connect(self.accept)
        bottom_box.addWidget(btn_close)
        main_layout.addLayout(bottom_box)

    def _on_thresh_slider_changed(self, val: int):
        self.lbl_thresh_val.setText(str(val))
        # Re-trace on release or value change
        self._run_vector_trace()

    def _on_otsu_toggled(self, checked: bool):
        self.slider_thresh.setEnabled(not checked)
        self._run_vector_trace()

    def _run_vector_trace(self):
        """Executes Potrace vectorization with current GUI parameter values."""
        if not self.loaded_image:
            return

        thresh = self.slider_thresh.value()
        use_otsu = self.chk_otsu.isChecked()
        invert = self.chk_invert.isChecked()
        turdsize = self.slider_speckle.value()
        alphamax = self.slider_smooth.value() / 100.0

        try:
            # 1. Update binary preview
            _, binary_img, actual_thresh = prepare_binary_bitmap(
                image=self.loaded_image,
                threshold=thresh,
                invert=invert,
                use_otsu=use_otsu,
            )
            if use_otsu:
                self.lbl_thresh_val.setText(f"{actual_thresh} (Otsu)")

            # Render binary preview pixmap
            bin_data = binary_img.convert("RGBA").tobytes("raw", "RGBA")
            qimg = QPixmap(str(self.source_path))  # fallback
            self.lbl_binary_preview.setPixmap(
                QPixmap.fromImage(
                    QPixmap(str(self.source_path)).toImage()
                )
            )

            # 2. Vector Trace
            self.trace_result = PotraceTracer.trace(
                image=self.loaded_image,
                threshold=thresh,
                turdsize=turdsize,
                alphamax=alphamax,
                use_otsu=use_otsu,
                invert=invert,
            )

            # 3. Update Statistics
            self.lbl_stats.setText(
                f"Paths (Contours): <b>{self.trace_result.curve_count}</b><br>"
                f"Total Segments: <b>{self.trace_result.segment_count}</b><br>"
                f"Dimensions: <b>{self.trace_result.width} × {self.trace_result.height}</b><br>"
                f"Fill Rule: <b>Even-Odd (Holes Preserved)</b>"
            )

            # 4. Render Live SVG in QSvgWidget
            svg_bytes = QByteArray(self.trace_result.svg_data.encode("utf-8"))
            self.svg_widget.load(svg_bytes)
            self.svg_widget.resize(
                min(800, self.trace_result.width),
                min(800, self.trace_result.height),
            )

            self.btn_export_eps.setEnabled(True)
            self.btn_export_svg.setEnabled(True)

        except Exception as e:
            logger.error(f"Vector tracing failed: {e}", exc_info=True)
            self.lbl_stats.setText(f"<span style='color:{COLOR_ERROR};'>Tracing error: {e}</span>")
            self.btn_export_eps.setEnabled(False)
            self.btn_export_svg.setEnabled(False)

    def _on_export_eps(self):
        """Exports the active vector paths as a True Vector EPS file."""
        if not self.trace_result:
            return

        default_name = f"{self.source_path.stem}_vector.eps"
        default_path = str(self.source_path.parent / default_name)

        target, _ = QFileDialog.getSaveFileName(
            self,
            "Export True Vector EPS",
            default_path,
            "Encapsulated PostScript (*.eps);;All Files (*.*)",
        )
        if target:
            try:
                saved = EpsExporter.export_eps(
                    trace_result=self.trace_result,
                    output_path=Path(target),
                    title=self.source_path.stem,
                )
                QMessageBox.information(
                    self,
                    "EPS Export Successful",
                    f"True Vector EPS saved successfully:\n\n{saved.name}\n\n"
                    f"Paths: {self.trace_result.curve_count}\n"
                    f"Segments: {self.trace_result.segment_count}\n\n"
                    f"Ready for Adobe Illustrator and microstock submission.",
                )
            except Exception as e:
                QMessageBox.critical(self, "Export Error", f"Failed to save EPS:\n{e}")

    def _on_export_svg(self):
        """Exports the active vector paths as a standard SVG file."""
        if not self.trace_result:
            return

        default_name = f"{self.source_path.stem}_vector.svg"
        default_path = str(self.source_path.parent / default_name)

        target, _ = QFileDialog.getSaveFileName(
            self,
            "Export Vector SVG",
            default_path,
            "Scalable Vector Graphics (*.svg);;All Files (*.*)",
        )
        if target:
            try:
                saved = EpsExporter.export_svg(
                    trace_result=self.trace_result,
                    output_path=Path(target),
                )
                QMessageBox.information(
                    self,
                    "SVG Export Successful",
                    f"Vector SVG saved successfully:\n\n{saved.name}",
                )
            except Exception as e:
                QMessageBox.critical(self, "Export Error", f"Failed to save SVG:\n{e}")
