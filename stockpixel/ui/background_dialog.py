"""Batch background removal window with image selection, modes, and progress."""

from pathlib import Path
from typing import List, Optional, Tuple

import gc
from PIL import Image
from PySide6.QtCore import QThread, Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSlider,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from stockpixel.config import (
    BACKGROUND_MODES,
    BG_MODE_PURE_WHITE,
    BG_MODE_SMART,
    COLOR_BORDER,
    COLOR_ERROR,
    COLOR_TEXT_SECONDARY,
    DEFAULT_BG_MODE,
    bg_output_dir,
)
from stockpixel.core.queue_manager import ImageItem, QueueManager
from stockpixel.engine.background_remover import remove_background
from stockpixel.engine.image_utils import load_image
from stockpixel.utils.logger import logger


class BackgroundBatchWorker(QThread):
    """Sequentially removes backgrounds from selected queued images into PNG files."""

    progress = Signal(int, int, str)
    finished = Signal(int, int)  # exported, failed

    def __init__(
        self,
        jobs: List[Tuple[Path, str]],
        tolerance: int,
        feather: int,
        use_grabcut: bool = False,
        mode: str = BG_MODE_SMART,
        parent=None,
    ):
        super().__init__(parent)
        self.jobs = jobs
        self.tolerance = tolerance
        self.feather = feather
        self.use_grabcut = use_grabcut
        self.mode = mode
        self._cancelled = False

    def cancel(self) -> None:
        """Requests cooperative cancellation after the current image completes."""
        self._cancelled = True

    def run(self):
        """Processes jobs one at a time, releasing image arrays after each file."""
        exported = 0
        failed = 0
        total = len(self.jobs)
        try:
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
                        mode=self.mode,
                    )
                    out_dir = bg_output_dir(path)
                    out_dir.mkdir(parents=True, exist_ok=True)
                    target = _unique_output_path(out_dir, Path(label).stem)
                    result.save(target, format="PNG", optimize=True)
                    exported += 1
                    del image, result
                    gc.collect()
                except Exception as exc:
                    failed += 1
                    logger.error(f"Background batch failed for {label}: {exc}")
                    gc.collect()
        finally:
            self.finished.emit(exported, failed)


def _unique_output_path(directory: Path, stem: str) -> Path:
    """Returns a non-overwriting ``*_nobg.png`` path in ``directory``."""
    candidate = directory / f"{stem}_nobg.png"
    suffix = 1
    while candidate.exists():
        candidate = directory / f"{stem}_nobg_{suffix}.png"
        suffix += 1
    return candidate


class BackgroundDialog(QDialog):
    """Window for selecting queued images and starting background removal in bulk."""

    COL_CHECK = 0
    COL_IMAGE = 1
    COL_SIZE = 2
    COL_FOLDER = 3

    def __init__(
        self,
        item: Optional[ImageItem] = None,
        queue_manager: Optional[QueueManager] = None,
        parent=None,
    ):
        super().__init__(parent)
        self.item = item
        self.queue_manager = queue_manager
        self._items = queue_manager.items if queue_manager is not None else (
            [item] if item is not None else []
        )

        self.setWindowTitle("StockPixel AI - Batch Background Removal")
        self.resize(900, 680)
        self.setMinimumSize(780, 540)

        # Kept as aliases for older callers/tests that inspected the preview dialog.
        self._worker = None
        self.loaded_image: Optional[Image.Image] = None
        self.result_image: Optional[Image.Image] = None
        self._batch_worker: Optional[BackgroundBatchWorker] = None

        self._init_ui()
        self._populate_queue()

    def _init_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)

        title = QLabel("Remove Backgrounds from Queued Images", self)
        title.setStyleSheet("font-size: 15px; font-weight: 700;")
        root.addWidget(title)

        intro = QLabel(
            "All queued images are selected by default. Uncheck any image you want "
            "to skip, choose a mode, then start the batch.",
            self,
        )
        intro.setObjectName("labelSecondary")
        intro.setWordWrap(True)
        root.addWidget(intro)

        settings = QWidget(self)
        settings_row = QHBoxLayout(settings)
        settings_row.setContentsMargins(0, 0, 0, 0)
        settings_row.setSpacing(12)

        mode_box = QHBoxLayout()
        mode_box.addWidget(QLabel("Mode:", self))
        self.combo_mode = QComboBox(self)
        for value, label in BACKGROUND_MODES:
            self.combo_mode.addItem(label, value)
        default_index = self.combo_mode.findData(DEFAULT_BG_MODE)
        self.combo_mode.setCurrentIndex(max(0, default_index))
        self.combo_mode.currentIndexChanged.connect(self._on_mode_changed)
        mode_box.addWidget(self.combo_mode, stretch=1)
        settings_row.addLayout(mode_box, stretch=2)

        tol_box = QHBoxLayout()
        self.lbl_tol_title = QLabel("Color Tolerance:", self)
        self.lbl_tol = QLabel("32", self)
        self.lbl_tol.setStyleSheet("font-weight: 600; min-width: 30px;")
        self.slider_tol = QSlider(Qt.Horizontal, self)
        self.slider_tol.setRange(0, 100)
        self.slider_tol.setValue(32)
        self.slider_tol.valueChanged.connect(self._on_param_changed)
        tol_box.addWidget(self.lbl_tol_title)
        tol_box.addWidget(self.slider_tol, stretch=1)
        tol_box.addWidget(self.lbl_tol)
        settings_row.addLayout(tol_box, stretch=2)

        feather_box = QHBoxLayout()
        feather_box.addWidget(QLabel("Edge Feather:", self))
        self.lbl_feather = QLabel("2 px", self)
        self.lbl_feather.setStyleSheet("font-weight: 600; min-width: 34px;")
        self.slider_feather = QSlider(Qt.Horizontal, self)
        self.slider_feather.setRange(0, 6)
        self.slider_feather.setValue(2)
        self.slider_feather.valueChanged.connect(self._on_param_changed)
        feather_box.addWidget(self.slider_feather, stretch=1)
        feather_box.addWidget(self.lbl_feather)
        settings_row.addLayout(feather_box, stretch=1)

        root.addWidget(settings)

        self.table = QTableWidget(0, 4, self)
        self.table.setHorizontalHeaderLabels(["✓", "Image", "Dimensions", "Source folder"])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.horizontalHeader().setSectionResizeMode(self.COL_CHECK, QHeaderView.Fixed)
        self.table.setColumnWidth(self.COL_CHECK, 44)
        self.table.horizontalHeader().setSectionResizeMode(self.COL_IMAGE, QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(
            self.COL_SIZE, QHeaderView.ResizeToContents
        )
        self.table.horizontalHeader().setSectionResizeMode(
            self.COL_FOLDER, QHeaderView.ResizeToContents
        )
        self.table.itemChanged.connect(self._on_selection_changed)
        root.addWidget(self.table, stretch=1)

        selection_row = QHBoxLayout()
        self.btn_select_all = QPushButton("Select All", self)
        self.btn_select_all.clicked.connect(self._select_all)
        selection_row.addWidget(self.btn_select_all)

        self.btn_clear_selection = QPushButton("Clear Selection", self)
        self.btn_clear_selection.clicked.connect(self._clear_selection)
        selection_row.addWidget(self.btn_clear_selection)

        self.lbl_selected = QLabel("0 selected", self)
        self.lbl_selected.setObjectName("labelSecondary")
        selection_row.addWidget(self.lbl_selected)
        selection_row.addStretch()
        root.addLayout(selection_row)

        notice = QLabel(
            "Transparent PNGs are saved automatically beside the source folder in "
            "BG-Removed. Existing files are never overwritten. Fully offline / CPU only.",
            self,
        )
        notice.setObjectName("labelSecondary")
        notice.setWordWrap(True)
        notice.setStyleSheet(f"color: {COLOR_TEXT_SECONDARY}; font-size: 11px;")
        root.addWidget(notice)

        self.lbl_status = QLabel("Ready.", self)
        self.lbl_status.setObjectName("labelSecondary")
        self.lbl_status.setWordWrap(True)
        # Compatibility alias for callers that read the old bulk status label.
        self.lbl_bulk = self.lbl_status
        root.addWidget(self.lbl_status)

        self.progress_bar = QProgressBar(self)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        root.addWidget(self.progress_bar)

        action_row = QHBoxLayout()
        action_row.addStretch()

        self.btn_cancel = QPushButton("Cancel", self)
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self._on_cancel)
        action_row.addWidget(self.btn_cancel)

        self.btn_close = QPushButton("Close", self)
        self.btn_close.clicked.connect(self.reject)
        action_row.addWidget(self.btn_close)

        self.btn_start = QPushButton("▶ Start Background Removal", self)
        self.btn_start.setObjectName("primaryButton")
        self.btn_start.clicked.connect(self._on_start)
        action_row.addWidget(self.btn_start)

        # Compatibility alias: older tests/callers looked for `btn_bulk`.
        self.btn_bulk = self.btn_start
        root.addLayout(action_row)

    def _populate_queue(self) -> None:
        """Loads all queued items into a checkable table, all checked by default."""
        self.table.blockSignals(True)
        self.table.setRowCount(len(self._items))
        for row, source_item in enumerate(self._items):
            check_item = QTableWidgetItem()
            check_item.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled)
            check_item.setCheckState(Qt.Checked)
            self.table.setItem(row, self.COL_CHECK, check_item)

            name_item = QTableWidgetItem(source_item.filename)
            name_item.setToolTip(str(source_item.path))
            self.table.setItem(row, self.COL_IMAGE, name_item)

            size_item = QTableWidgetItem(source_item.dimensions_str)
            size_item.setTextAlignment(Qt.AlignCenter)
            self.table.setItem(row, self.COL_SIZE, size_item)

            folder_item = QTableWidgetItem(str(source_item.path.parent))
            folder_item.setToolTip(str(source_item.path.parent))
            self.table.setItem(row, self.COL_FOLDER, folder_item)

            if self.item is not None and source_item.path == self.item.path:
                self.table.selectRow(row)

        self.table.blockSignals(False)
        self._update_selection_label()

    def _on_mode_changed(self, _index: int = 0) -> None:
        is_pure_white = self.combo_mode.currentData() == BG_MODE_PURE_WHITE
        self.lbl_tol_title.setText("White Tolerance:" if is_pure_white else "Color Tolerance:")

    def _on_param_changed(self, _value: int = 0):
        if self.sender() is self.slider_tol:
            self.lbl_tol.setText(str(self.slider_tol.value()))
        elif self.sender() is self.slider_feather:
            self.lbl_feather.setText(f"{self.slider_feather.value()} px")

    def _on_selection_changed(self, _item: QTableWidgetItem) -> None:
        self._update_selection_label()
        if not self._is_running():
            self.btn_start.setEnabled(self._selected_count() > 0)

    def _update_selection_label(self) -> None:
        count = self._selected_count()
        self.lbl_selected.setText(
            f"{count} of {self.table.rowCount()} selected"
        )

    def _selected_count(self) -> int:
        count = 0
        for row in range(self.table.rowCount()):
            check_item = self.table.item(row, self.COL_CHECK)
            if check_item is not None and check_item.checkState() == Qt.Checked:
                count += 1
        return count

    def _select_all(self) -> None:
        for row in range(self.table.rowCount()):
            check_item = self.table.item(row, self.COL_CHECK)
            if check_item is not None:
                check_item.setCheckState(Qt.Checked)

    def _clear_selection(self) -> None:
        for row in range(self.table.rowCount()):
            check_item = self.table.item(row, self.COL_CHECK)
            if check_item is not None:
                check_item.setCheckState(Qt.Unchecked)

    def _is_running(self) -> bool:
        return bool(self._batch_worker and self._batch_worker.isRunning())

    def _set_running(self, running: bool) -> None:
        self.btn_start.setEnabled(not running and self._selected_count() > 0)
        self.btn_cancel.setEnabled(running)
        self.btn_close.setEnabled(not running)
        self.btn_select_all.setEnabled(not running)
        self.btn_clear_selection.setEnabled(not running)
        self.combo_mode.setEnabled(not running)
        self.slider_tol.setEnabled(not running)
        self.slider_feather.setEnabled(not running)
        self.table.setEnabled(not running)

    def _source_for_item(self, item: ImageItem) -> Path:
        """Prefers an existing processed output, otherwise uses the source file."""
        source = item.path
        if item.output_paths:
            for path in item.output_paths:
                if path.exists():
                    source = path
                    break
        return source

    def _selected_jobs(self) -> List[Tuple[Path, str]]:
        jobs: List[Tuple[Path, str]] = []
        for row in range(self.table.rowCount()):
            check_item = self.table.item(row, self.COL_CHECK)
            if check_item is None or check_item.checkState() != Qt.Checked:
                continue
            if row >= len(self._items):
                continue
            source = self._source_for_item(self._items[row])
            if source.exists():
                jobs.append((source, source.name))
        return jobs

    def _on_start(self):
        if self._is_running():
            return
        jobs = self._selected_jobs()
        if not jobs:
            QMessageBox.information(
                self, "Batch Background", "No valid images are selected."
            )
            return

        self._set_running(True)
        self.progress_bar.setRange(0, len(jobs))
        self.progress_bar.setValue(0)
        self.lbl_status.setText(f"⏳ Starting {len(jobs)} image(s)...")

        worker = BackgroundBatchWorker(
            jobs=jobs,
            tolerance=self.slider_tol.value(),
            feather=self.slider_feather.value(),
            use_grabcut=False,
            mode=self.combo_mode.currentData(),
            parent=self,
        )
        self._batch_worker = worker
        worker.progress.connect(self._on_progress)
        worker.finished.connect(self._on_batch_finished)
        worker.start()

    # Compatibility alias for older callers/tests.
    def _on_bulk(self):
        self._on_start()

    def _on_progress(self, current: int, total: int, label: str) -> None:
        self.progress_bar.setRange(0, total)
        self.progress_bar.setValue(current)
        self.lbl_status.setText(f"⏳ {current}/{total}: {label}")
        for row in range(self.table.rowCount()):
            if row < len(self._items) and self._items[row].filename == label:
                self.table.selectRow(row)
                break

    def _on_batch_finished(self, exported: int, failed: int):
        self.progress_bar.setValue(self.progress_bar.maximum())
        status = f"✅ Complete: {exported} PNG(s) saved in BG-Removed, {failed} failed."
        self.lbl_status.setText(status)
        self._set_running(False)
        QMessageBox.information(
            self,
            "Batch Background Removal Complete",
            f"Exported {exported} transparent PNG(s).\nFailed: {failed}",
        )

    def _on_cancel(self):
        if self._batch_worker and self._batch_worker.isRunning():
            self._batch_worker.cancel()
            self.lbl_status.setText("⏸ Stopping after the current image...")
            self.btn_cancel.setEnabled(False)

    def _stop_worker(self, timeout_ms: int = 30000) -> bool:
        """Cancels and waits for the batch worker; True when fully stopped."""
        worker = self._batch_worker
        if worker and worker.isRunning():
            worker.cancel()
            return worker.wait(timeout_ms)
        return True

    def closeEvent(self, event):
        if self._stop_worker():
            event.accept()
        else:
            event.ignore()

    def reject(self):
        if self._stop_worker():
            super().reject()
