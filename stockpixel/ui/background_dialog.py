"""Offline Background Removal dialog with live preview and transparent PNG export."""

from pathlib import Path
from typing import List, Optional, Tuple
from PIL import Image
from PySide6.QtCore import QThread, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPixmap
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
from stockpixel.engine.background_remover import remove_background
from stockpixel.engine.image_utils import load_image
from stockpixel.utils.logger import logger


class BackgroundRemovalWorker(QThread):
    """Runs background segmentation off the GUI thread."""

    finished = Signal(object, int)  # RGBA Image, generation token
    error = Signal(str)

    def __init__(
        self,
        image: Image.Image,
        tolerance: int,
        feather: int,
        use_grabcut: bool,
        generation: int,
        parent=None,
    ):
        super().__init__(parent)
        self.image = image
        self.tolerance = tolerance
        self.feather = feather
        self.use_grabcut = use_grabcut
        self.generation = generation

    def run(self):
        if self.isInterruptionRequested():
            return
        try:
            result = remove_background(
                self.image,
                tolerance=self.tolerance,
                feather=self.feather,
                use_grabcut=self.use_grabcut,
            )
            if self.isInterruptionRequested():
                return
            self.finished.emit(result, self.generation)
        except Exception as exc:
            if not self.isInterruptionRequested():
                self.error.emit(str(exc))


class BackgroundBatchWorker(QThread):
    """Sequentially removes backgrounds from many queued images into PNG files."""

    progress = Signal(int, int, str)
    finished = Signal(int, int)  # exported, failed

    def __init__(
        self,
        jobs: List[Tuple[Path, str]],
        output_dir: Path,
        tolerance: int,
        feather: int,
        use_grabcut: bool,
        parent=None,
    ):
        super().__init__(parent)
        self.jobs = jobs
        self.output_dir = Path(output_dir)
        self.tolerance = tolerance
        self.feather = feather
        self.use_grabcut = use_grabcut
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
                    result = remove_background(
                        image,
                        tolerance=self.tolerance,
                        feather=self.feather,
                        use_grabcut=self.use_grabcut,
                    )
                    stem = Path(label).stem
                    result.save(self.output_dir / f"{stem}_nobg.png", format="PNG", optimize=True)
                    exported += 1
                    del image, result
                except Exception as exc:
                    failed += 1
                    logger.error(f"Background batch failed for {label}: {exc}")
        finally:
            self.finished.emit(exported, failed)


class BackgroundDialog(QDialog):
    """Interactive dialog for removing image backgrounds and exporting transparent PNG."""

    def __init__(self, item: ImageItem, queue_manager: Optional[QueueManager] = None, parent=None):
        super().__init__(parent)
        self.item = item
        self.queue_manager = queue_manager
        self.setWindowTitle(f"StockPixel AI - Background Removal: {item.filename}")
        self.resize(900, 680)
        self.setMinimumSize(760, 520)

        self.source_path = item.path
        if item.output_paths:
            for path in item.output_paths:
                if path.exists():
                    self.source_path = path
                    break

        self.loaded_image: Optional[Image.Image] = None
        self.result_image: Optional[Image.Image] = None
        self._preview_bytes: Optional[bytes] = None
        self._worker: Optional[BackgroundRemovalWorker] = None
        self._batch_worker: Optional[BackgroundBatchWorker] = None
        self._generation = 0
        self._pending = False

        self._load_source_image()
        self._init_ui()
        self._run_async()

    def _load_source_image(self):
        try:
            with Image.open(self.source_path) as img:
                self.loaded_image = img.copy()
        except Exception as exc:
            logger.error(f"Failed to load image for background removal: {exc}")

    def _init_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)

        title = QLabel(f"Remove Background: {self.source_path.name}", self)
        title.setStyleSheet("font-size: 15px; font-weight: 700;")
        root.addWidget(title)

        splitter = QWidget(self)
        columns = QHBoxLayout(splitter)
        columns.setContentsMargins(0, 0, 0, 0)
        columns.setSpacing(14)

        # Left: controls
        controls = QWidget(self)
        form = QVBoxLayout(controls)
        form.setContentsMargins(0, 0, 0, 0)
        form.setSpacing(12)

        tol_row = QHBoxLayout()
        self.lbl_tol = QLabel("32", self)
        self.lbl_tol.setStyleSheet("font-weight: 600; min-width: 30px;")
        self.slider_tol = QSlider(Qt.Horizontal, self)
        self.slider_tol.setRange(0, 100)
        self.slider_tol.setValue(32)
        self.slider_tol.valueChanged.connect(self._on_param_changed)
        tol_row.addWidget(QLabel("Color Tolerance:", self))
        tol_row.addWidget(self.slider_tol, stretch=1)
        tol_row.addWidget(self.lbl_tol)
        form.addLayout(tol_row)

        feat_row = QHBoxLayout()
        self.lbl_feather = QLabel("2 px", self)
        self.lbl_feather.setStyleSheet("font-weight: 600; min-width: 30px;")
        self.slider_feather = QSlider(Qt.Horizontal, self)
        self.slider_feather.setRange(0, 6)
        self.slider_feather.setValue(2)
        self.slider_feather.valueChanged.connect(self._on_param_changed)
        feat_row.addWidget(QLabel("Edge Feather:", self))
        feat_row.addWidget(self.slider_feather, stretch=1)
        feat_row.addWidget(self.lbl_feather)
        form.addLayout(feat_row)

        self.chk_grabcut = QCheckBox("Refine edges (GrabCut)", self)
        self.chk_grabcut.setChecked(True)
        self.chk_grabcut.setToolTip(
            "Uses OpenCV GrabCut to improve boundaries. Slower but cleaner on soft edges."
        )
        self.chk_grabcut.toggled.connect(self._run_async)
        form.addWidget(self.chk_grabcut)

        self.btn_reapply = QPushButton("🔄 Re-apply", self)
        self.btn_reapply.clicked.connect(self._run_async)
        form.addWidget(self.btn_reapply)

        self.lbl_status = QLabel("⏳ Removing background...", self)
        self.lbl_status.setObjectName("labelSecondary")
        self.lbl_status.setWordWrap(True)
        form.addWidget(self.lbl_status)

        notice = QLabel(
            "Best results: subject on a uniform white or solid-color background. "
            "Same-colored areas inside the subject are preserved. Works fully offline.",
            self,
        )
        notice.setObjectName("labelSecondary")
        notice.setWordWrap(True)
        notice.setStyleSheet(f"color: {COLOR_TEXT_SECONDARY}; font-size: 11px;")
        form.addWidget(notice)

        self.btn_export = QPushButton("💾 Export Transparent PNG...", self)
        self.btn_export.setObjectName("primaryButton")
        self.btn_export.setEnabled(False)
        self.btn_export.clicked.connect(self._on_export)
        form.addWidget(self.btn_export)

        self.btn_bulk = QPushButton("📦 Remove BG from All in Queue...", self)
        self.btn_bulk.setEnabled(bool(self.queue_manager and len(self.queue_manager) > 1))
        self.btn_bulk.setToolTip("Batch-export transparent PNGs for every queued image.")
        self.btn_bulk.clicked.connect(self._on_bulk)
        form.addWidget(self.btn_bulk)

        self.lbl_bulk = QLabel("", self)
        self.lbl_bulk.setObjectName("labelSecondary")
        self.lbl_bulk.setWordWrap(True)
        form.addWidget(self.lbl_bulk)

        form.addStretch()

        columns.addWidget(controls, stretch=1)

        # Right: preview
        preview_box = QWidget(self)
        preview_layout = QVBoxLayout(preview_box)
        preview_layout.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setAlignment(Qt.AlignCenter)
        scroll.setStyleSheet(f"border: 1px solid {COLOR_BORDER}; border-radius: 8px;")
        self.lbl_preview = QLabel(self)
        self.lbl_preview.setAlignment(Qt.AlignCenter)
        self.lbl_preview.setText("Preview will appear here.")
        scroll.setWidget(self.lbl_preview)
        preview_layout.addWidget(scroll)
        columns.addWidget(preview_box, stretch=2)

        root.addWidget(splitter, stretch=1)

        close_row = QHBoxLayout()
        close_row.addStretch()
        btn_close = QPushButton("Close", self)
        btn_close.clicked.connect(self.accept)
        close_row.addWidget(btn_close)
        root.addLayout(close_row)

    def _on_param_changed(self, _value: int = 0):
        if self.sender() is self.slider_tol:
            self.lbl_tol.setText(str(self.slider_tol.value()))
        elif self.sender() is self.slider_feather:
            self.lbl_feather.setText(f"{self.slider_feather.value()} px")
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
            self.lbl_status.setText("Cannot load source image.")
            return
        if self._worker and self._worker.isRunning():
            self._pending = True
            return

        self._generation += 1
        self.lbl_status.setText("⏳ Removing background... please wait.")
        self.btn_export.setEnabled(False)
        self.btn_reapply.setEnabled(False)

        worker = BackgroundRemovalWorker(
            image=self.loaded_image,
            tolerance=self.slider_tol.value(),
            feather=self.slider_feather.value(),
            use_grabcut=self.chk_grabcut.isChecked(),
            generation=self._generation,
            parent=self,
        )
        self._worker = worker
        worker.finished.connect(self._on_finished)
        worker.error.connect(self._on_error)
        worker.start()

    def _on_finished(self, result: Image.Image, generation: int):
        if generation != self._generation:
            return

        self.result_image = result
        self.btn_reapply.setEnabled(True)
        self.lbl_status.setText(
            f"✅ Background removed — RGBA {result.width} × {result.height} px"
        )

        try:
            preview = result.copy()
            preview.thumbnail((900, 900))
            self._preview_bytes = preview.tobytes()
            qimg = QImage(
                self._preview_bytes,
                preview.width,
                preview.height,
                preview.width * 4,
                QImage.Format_RGBA8888,
            )
            art = QPixmap.fromImage(qimg)
            canvas = QPixmap(preview.width, preview.height)
            painter = QPainter(canvas)
            tile = 16
            for y in range(0, preview.height, tile):
                for x in range(0, preview.width, tile):
                    color = (
                        QColor(255, 255, 255)
                        if ((x // tile) + (y // tile)) % 2 == 0
                        else QColor(203, 213, 225)
                    )
                    painter.fillRect(x, y, tile, tile, color)
            painter.drawPixmap(0, 0, art)
            painter.end()
            self.lbl_preview.setPixmap(
                canvas.scaled(720, 720, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            )
        except Exception as exc:
            logger.warning(f"Could not render background-removal preview: {exc}")

        self.btn_export.setEnabled(True)
        self._flush_pending()

    def _on_error(self, message: str):
        logger.error(f"Background removal failed: {message}")
        self.lbl_status.setText(
            f"<span style='color:{COLOR_ERROR};'>Error: {message}</span>"
        )
        self.btn_reapply.setEnabled(True)
        self.btn_export.setEnabled(False)
        self._flush_pending()

    def _flush_pending(self) -> None:
        if self._pending:
            self._pending = False
            self._run_async()

    def _on_export(self):
        if not self.result_image:
            return
        default = str(self.source_path.parent / f"{self.source_path.stem}_nobg.png")
        target, _ = QFileDialog.getSaveFileName(
            self,
            "Export Transparent PNG",
            default,
            "PNG Image (*.png);;All Files (*.*)",
        )
        if not target:
            return
        path = Path(target)
        if path.suffix.lower() != ".png":
            path = path.with_suffix(".png")
        try:
            self.result_image.save(path, format="PNG", optimize=True)
            QMessageBox.information(
                self, "Export Successful", f"Transparent PNG saved:\n\n{path.name}"
            )
        except Exception as exc:
            QMessageBox.critical(self, "Export Error", f"Failed to save PNG:\n{exc}")

    def _on_bulk(self):
        if not self.queue_manager:
            return
        output_dir = QFileDialog.getExistingDirectory(
            self, "Select Folder for Batch Background Removal"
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
            QMessageBox.information(self, "Batch Background", "No valid images in the queue.")
            return

        worker = BackgroundBatchWorker(
            jobs=jobs,
            output_dir=Path(output_dir),
            tolerance=self.slider_tol.value(),
            feather=self.slider_feather.value(),
            use_grabcut=self.chk_grabcut.isChecked(),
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
        self.lbl_bulk.setText(f"✅ Batch complete: {exported} PNGs saved, {failed} failed.")
        QMessageBox.information(
            self,
            "Batch Background Removal Complete",
            f"Exported {exported} transparent PNG(s).\nFailed: {failed}",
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
