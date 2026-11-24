"""Full-color Vector EPS/SVG dialog with live preview and bulk queue export."""

from pathlib import Path
from typing import List, Optional, Tuple
from PIL import Image
from PySide6.QtCore import QByteArray, QThread, Qt, Signal
from PySide6.QtSvgWidgets import QSvgWidget
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from stockpixel.config import COLOR_BORDER, COLOR_ERROR, COLOR_TEXT_SECONDARY
from stockpixel.core.queue_manager import ImageItem, QueueManager
from stockpixel.engine.image_utils import load_image
from stockpixel.utils.logger import logger
from stockpixel.vector.color_vectorizer import (
    ColorVectorExporter,
    ColorVectorResult,
    trace_color,
)


class ColorTraceWorker(QThread):
    """Traces a color image in the background."""

    finished = Signal(object, int)  # ColorVectorResult, generation
    error = Signal(str)

    def __init__(
        self,
        image: Image.Image,
        max_colors: int,
        turdsize: int,
        alphamax: float,
        generation: int,
        parent=None,
    ):
        super().__init__(parent)
        self.image = image
        self.max_colors = max_colors
        self.turdsize = turdsize
        self.alphamax = alphamax
        self.generation = generation

    def run(self):
        if self.isInterruptionRequested():
            return
        try:
            result = trace_color(
                self.image,
                max_colors=self.max_colors,
                turdsize=self.turdsize,
                alphamax=self.alphamax,
            )
            if self.isInterruptionRequested():
                return
            self.finished.emit(result, self.generation)
        except Exception as exc:
            if not self.isInterruptionRequested():
                self.error.emit(str(exc))


class ColorBatchWorker(QThread):
    """Sequentially vectorizes many queued images into EPS + SVG files."""

    progress = Signal(int, int, str)
    finished = Signal(int, int)  # exported, failed

    def __init__(
        self,
        jobs: List[Tuple[Path, str]],
        output_dir: Path,
        max_colors: int,
        turdsize: int,
        alphamax: float,
        parent=None,
    ):
        super().__init__(parent)
        self.jobs = jobs
        self.output_dir = Path(output_dir)
        self.max_colors = max_colors
        self.turdsize = turdsize
        self.alphamax = alphamax
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    def run(self):
        exported = 0
        failed = 0
        total = len(self.jobs)
        try:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            for index, (path, label) in enumerate(self.jobs, start=1):
                if self._cancelled:
                    break
                self.progress.emit(index, total, label)
                try:
                    image, _ = load_image(path)
                    result = trace_color(
                        image,
                        max_colors=self.max_colors,
                        turdsize=self.turdsize,
                        alphamax=self.alphamax,
                    )
                    stem = Path(label).stem
                    ColorVectorExporter.export_eps(
                        result, self.output_dir / f"{stem}_color.eps", title=stem
                    )
                    ColorVectorExporter.export_svg(
                        result, self.output_dir / f"{stem}_color.svg"
                    )
                    exported += 1
                    del image, result
                except Exception as exc:
                    failed += 1
                    logger.error(f"Color vector batch failed for {label}: {exc}")
        finally:
            self.finished.emit(exported, failed)


class ColorVectorDialog(QDialog):
    """Dialog for tracing flat-color artwork into genuine multi-color vector files."""

    def __init__(self, item: ImageItem, queue_manager: Optional[QueueManager] = None, parent=None):
        super().__init__(parent)
        self.item = item
        self.queue_manager = queue_manager
        self.setWindowTitle(f"StockPixel AI - Color Vector: {item.filename}")
        self.resize(1000, 700)
        self.setMinimumSize(820, 540)

        self.source_path = item.path
        if item.output_paths:
            for path in item.output_paths:
                if path.exists():
                    self.source_path = path
                    break

        self.loaded_image: Optional[Image.Image] = None
        self.result: Optional[ColorVectorResult] = None
        self._worker: Optional[ColorTraceWorker] = None
        self._batch_worker: Optional[ColorBatchWorker] = None
        self._generation = 0
        self._pending = False

        self._load_source()
        self._init_ui()
        self._run_async()

    def _load_source(self):
        try:
            with Image.open(self.source_path) as img:
                self.loaded_image = img.copy()
        except Exception as exc:
            logger.error(f"Failed to load image for color vectorization: {exc}")

    def _init_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)

        title = QLabel(f"Color Vector: {self.source_path.name}", self)
        title.setStyleSheet("font-size: 15px; font-weight: 700;")
        root.addWidget(title)

        body = QHBoxLayout()
        body.setSpacing(14)

        controls = QWidget(self)
        form = QVBoxLayout(controls)
        form.setContentsMargins(0, 0, 0, 0)
        form.setSpacing(12)

        color_row = QHBoxLayout()
        self.lbl_colors = QLabel("8", self)
        self.lbl_colors.setStyleSheet("font-weight: 600; min-width: 26px;")
        self.slider_colors = QSlider(Qt.Horizontal, self)
        self.slider_colors.setRange(2, 16)
        self.slider_colors.setValue(8)
        self.slider_colors.valueChanged.connect(self._on_color_changed)
        color_row.addWidget(QLabel("Max Colors:", self))
        color_row.addWidget(self.slider_colors, stretch=1)
        color_row.addWidget(self.lbl_colors)
        form.addLayout(color_row)

        speckle_row = QHBoxLayout()
        self.lbl_speckle = QLabel("2", self)
        self.lbl_speckle.setStyleSheet("font-weight: 600; min-width: 26px;")
        self.slider_speckle = QSlider(Qt.Horizontal, self)
        self.slider_speckle.setRange(0, 10)
        self.slider_speckle.setValue(2)
        self.slider_speckle.valueChanged.connect(self._on_speckle_changed)
        speckle_row.addWidget(QLabel("Despeckle:", self))
        speckle_row.addWidget(self.slider_speckle, stretch=1)
        speckle_row.addWidget(self.lbl_speckle)
        form.addLayout(speckle_row)

        smooth_row = QHBoxLayout()
        self.lbl_smooth = QLabel("1.00", self)
        self.lbl_smooth.setStyleSheet("font-weight: 600; min-width: 38px;")
        self.slider_smooth = QSlider(Qt.Horizontal, self)
        self.slider_smooth.setRange(0, 134)
        self.slider_smooth.setValue(100)
        self.slider_smooth.valueChanged.connect(self._on_smooth_changed)
        smooth_row.addWidget(QLabel("Smoothness:", self))
        smooth_row.addWidget(self.slider_smooth, stretch=1)
        smooth_row.addWidget(self.lbl_smooth)
        form.addLayout(smooth_row)

        self.btn_retrace = QPushButton("🔄 Re-trace", self)
        self.btn_retrace.clicked.connect(self._run_async)
        form.addWidget(self.btn_retrace)

        self.lbl_stats = QLabel("⏳ Tracing color layers...", self)
        self.lbl_stats.setObjectName("labelSecondary")
        self.lbl_stats.setWordWrap(True)
        form.addWidget(self.lbl_stats)

        notice = QLabel(
            "Generates genuine multi-color Bezier EPS/SVG — no embedded raster. "
            "Best for flat-color clipart, stickers and vector-style illustrations.",
            self,
        )
        notice.setObjectName("labelSecondary")
        notice.setWordWrap(True)
        notice.setStyleSheet(f"font-size: 11px; color: {COLOR_TEXT_SECONDARY};")
        form.addWidget(notice)

        export_row = QHBoxLayout()
        self.btn_eps = QPushButton("💾 Color EPS...", self)
        self.btn_eps.setObjectName("primaryButton")
        self.btn_eps.setEnabled(False)
        self.btn_eps.clicked.connect(self._on_export_eps)
        export_row.addWidget(self.btn_eps)

        self.btn_svg = QPushButton("🌐 Color SVG...", self)
        self.btn_svg.setEnabled(False)
        self.btn_svg.clicked.connect(self._on_export_svg)
        export_row.addWidget(self.btn_svg)
        form.addLayout(export_row)

        self.btn_bulk = QPushButton("📦 Vectorize All in Queue...", self)
        self.btn_bulk.setEnabled(bool(self.queue_manager and len(self.queue_manager) > 1))
        self.btn_bulk.setToolTip("Batch-export color EPS + SVG for every queued image.")
        self.btn_bulk.clicked.connect(self._on_bulk)
        form.addWidget(self.btn_bulk)

        self.lbl_bulk = QLabel("", self)
        self.lbl_bulk.setObjectName("labelSecondary")
        self.lbl_bulk.setWordWrap(True)
        form.addWidget(self.lbl_bulk)

        form.addStretch()
        body.addWidget(controls, stretch=1)

        preview = QWidget(self)
        preview_layout = QVBoxLayout(preview)
        preview_layout.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setAlignment(Qt.AlignCenter)
        scroll.setStyleSheet(f"border: 1px solid {COLOR_BORDER}; border-radius: 8px;")
        self.svg_widget = QSvgWidget(self)
        scroll.setWidget(self.svg_widget)
        preview_layout.addWidget(scroll)
        body.addWidget(preview, stretch=2)

        root.addLayout(body, stretch=1)

        close_row = QHBoxLayout()
        close_row.addStretch()
        btn_close = QPushButton("Close", self)
        btn_close.clicked.connect(self.accept)
        close_row.addWidget(btn_close)
        root.addLayout(close_row)

    def _on_color_changed(self, value: int):
        self.lbl_colors.setText(str(value))
        self._run_async()

    def _on_speckle_changed(self, value: int):
        self.lbl_speckle.setText(str(value))
        self._run_async()

    def _on_smooth_changed(self, value: int):
        self.lbl_smooth.setText(f"{value / 100.0:.2f}")
        self._run_async()

    def _stop_worker(self, timeout_ms: int = 5000) -> None:
        worker = self._worker
        if not worker or not worker.isRunning():
            return
        worker.requestInterruption()
        try:
            worker.finished.disconnect()
            worker.error.disconnect()
        except (RuntimeError, TypeError):
            pass
        worker.wait(timeout_ms)

    def _run_async(self):
        if not self.loaded_image:
            return
        if self._worker and self._worker.isRunning():
            self._pending = True
            return

        self._generation += 1
        self.lbl_stats.setText("⏳ Tracing color layers... please wait.")
        self.btn_eps.setEnabled(False)
        self.btn_svg.setEnabled(False)
        self.btn_retrace.setEnabled(False)

        worker = ColorTraceWorker(
            image=self.loaded_image,
            max_colors=self.slider_colors.value(),
            turdsize=self.slider_speckle.value(),
            alphamax=self.slider_smooth.value() / 100.0,
            generation=self._generation,
            parent=self,
        )
        self._worker = worker
        worker.finished.connect(self._on_finished)
        worker.error.connect(self._on_error)
        worker.start()

    def _on_finished(self, result: ColorVectorResult, generation: int):
        if generation != self._generation:
            return
        self.result = result
        self.btn_retrace.setEnabled(True)
        self.lbl_stats.setText(
            f"<b>{result.color_count}</b> colors | <b>{result.segment_count}</b> segments<br>"
            f"Dimensions: <b>{result.width} × {result.height}</b><br>"
            f"Format: <b>True Color Vector (no raster)</b>"
        )
        self.svg_widget.load(QByteArray(result.svg_data.encode("utf-8")))
        self.svg_widget.setFixedSize(min(760, result.width), min(760, result.height))
        self.btn_eps.setEnabled(True)
        self.btn_svg.setEnabled(True)
        if self._pending:
            self._pending = False
            self._run_async()

    def _on_error(self, message: str):
        self.lbl_stats.setText(
            f"<span style='color:{COLOR_ERROR};'>Error: {message}</span>"
        )
        self.btn_retrace.setEnabled(True)
        self.btn_eps.setEnabled(False)
        self.btn_svg.setEnabled(False)
        self._pending = False

    def _on_export_eps(self):
        if not self.result:
            return
        default = str(self.source_path.parent / f"{self.source_path.stem}_color.eps")
        target, _ = QFileDialog.getSaveFileName(
            self, "Export Color Vector EPS", default, "EPS (*.eps);;All Files (*.*)"
        )
        if target:
            try:
                saved = ColorVectorExporter.export_eps(
                    self.result, Path(target), title=self.source_path.stem
                )
                QMessageBox.information(
                    self, "Export Successful", f"Color Vector EPS saved:\n\n{saved.name}"
                )
            except Exception as exc:
                QMessageBox.critical(self, "Export Error", str(exc))

    def _on_export_svg(self):
        if not self.result:
            return
        default = str(self.source_path.parent / f"{self.source_path.stem}_color.svg")
        target, _ = QFileDialog.getSaveFileName(
            self, "Export Color Vector SVG", default, "SVG (*.svg);;All Files (*.*)"
        )
        if target:
            try:
                saved = ColorVectorExporter.export_svg(self.result, Path(target))
                QMessageBox.information(
                    self, "Export Successful", f"Color Vector SVG saved:\n\n{saved.name}"
                )
            except Exception as exc:
                QMessageBox.critical(self, "Export Error", str(exc))

    def _on_bulk(self):
        if not self.queue_manager:
            return
        output_dir = QFileDialog.getExistingDirectory(
            self, "Select Folder for Batch Vector Output"
        )
        if not output_dir:
            return

        jobs: List[Tuple[Path, str]] = []
        for item in self.queue_manager.items:
            source = item.path
            if item.output_paths:
                for path in item.output_paths:
                    if path.exists():
                        source = path
                        break
            if source.exists():
                jobs.append((source, source.name))
        if not jobs:
            QMessageBox.information(self, "Batch Vector", "No valid images in the queue.")
            return

        worker = ColorBatchWorker(
            jobs=jobs,
            output_dir=Path(output_dir),
            max_colors=self.slider_colors.value(),
            turdsize=self.slider_speckle.value(),
            alphamax=self.slider_smooth.value() / 100.0,
            parent=self,
        )
        self._batch_worker = worker
        self.btn_bulk.setEnabled(False)
        worker.progress.connect(
            lambda current, total, label: self.lbl_bulk.setText(
                f"⏳ {current}/{total}: {label}"
            )
        )
        worker.finished.connect(self._on_batch_finished)
        worker.start()

    def _on_batch_finished(self, exported: int, failed: int):
        self.btn_bulk.setEnabled(True)
        self.lbl_bulk.setText(f"✅ Batch complete: {exported} exported, {failed} failed.")
        QMessageBox.information(
            self,
            "Batch Vector Complete",
            f"Exported {exported} image(s) to color EPS + SVG.\nFailed: {failed}",
        )

    def closeEvent(self, event):
        self._stop_worker()
        if self._batch_worker and self._batch_worker.isRunning():
            self._batch_worker.cancel()
            self._batch_worker.wait(5000)
        event.accept()

    def reject(self):
        self._stop_worker()
        if self._batch_worker and self._batch_worker.isRunning():
            self._batch_worker.cancel()
            self._batch_worker.wait(5000)
        super().reject()
