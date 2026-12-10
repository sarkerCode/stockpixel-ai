"""Main application window for StockPixel AI."""

import time
from pathlib import Path
from typing import List, Optional
from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QFileDialog,
    QHeaderView,
    QMainWindow,
    QMessageBox,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from stockpixel.config import APP_NAME
from stockpixel.core.batch_processor import BatchConfig
from stockpixel.core.preflight import evaluate_preflight
from stockpixel.core.queue_manager import ImageItem, ItemStatus, QueueManager
from stockpixel.core.worker import BatchWorker
from stockpixel.ui.components.action_bar import ActionBarWidget
from stockpixel.ui.components.header import HeaderWidget
from stockpixel.ui.components.progress_section import ProgressSectionWidget
from stockpixel.ui.components.queue_table import QueueTableWidget
from stockpixel.ui.components.settings_panel import SettingsPanel, default_qsettings
from stockpixel.ui.background_dialog import BackgroundDialog
from stockpixel.ui.preview_dialog import PreviewDialog
from stockpixel.utils.logger import logger


class MainWindow(QMainWindow):
    """Primary application desktop window hosting all UI components."""

    def __init__(self):
        super().__init__()
        self.setWindowTitle(APP_NAME)
        self.resize(960, 680)
        self.setMinimumSize(800, 550)

        self.queue_manager = QueueManager()
        self.worker: Optional[BatchWorker] = None
        self._batch_total_weight = 0.0
        self._batch_completed_weight = 0.0
        self._batch_start_time = 0.0
        self._last_tile_stage = ""

        self._init_ui()
        self._connect_signals()
        self._update_ui_state()
        try:
            _geo = default_qsettings().value("geometry")
            if _geo:
                self.restoreGeometry(_geo)
        except Exception:
            pass

        logger.info("MainWindow initialized and signals connected.")

    def _init_ui(self):
        central_widget = QWidget(self)
        self.setCentralWidget(central_widget)

        root_layout = QVBoxLayout(central_widget)
        root_layout.setContentsMargins(18, 16, 18, 16)
        root_layout.setSpacing(14)

        # 1. Header Section
        self.header = HeaderWidget(self)
        root_layout.addWidget(self.header)

        # 2. Settings Panel
        self.settings_panel = SettingsPanel(self)
        root_layout.addWidget(self.settings_panel)

        # 3. Action Buttons Bar
        self.action_bar = ActionBarWidget(self)
        root_layout.addWidget(self.action_bar)

        # 4. Image Queue Table
        self.queue_table = QueueTableWidget(self)
        root_layout.addWidget(self.queue_table, stretch=1)

        # 5. Progress Section
        self.progress_section = ProgressSectionWidget(self)
        root_layout.addWidget(self.progress_section)

    def _connect_signals(self):
        """Connects UI actions to QueueManager and processing triggers."""
        # Action Bar signals
        self.action_bar.add_images_clicked.connect(self._on_add_images)
        self.action_bar.add_folder_clicked.connect(self._on_add_folder)
        self.action_bar.remove_selected_clicked.connect(self._on_remove_selected)
        self.action_bar.clear_queue_clicked.connect(self._on_clear_queue)
        self.action_bar.preview_clicked.connect(self._on_preview_clicked)
        self.action_bar.remove_bg_clicked.connect(self._on_remove_bg_clicked)
        self.action_bar.start_clicked.connect(self._on_start_upscaling)
        self.action_bar.stop_clicked.connect(self._on_stop_upscaling)
        self.action_bar.retry_failed_clicked.connect(self._on_retry_failed)

        # Queue Table Signals
        self.queue_table.files_dropped.connect(self._on_files_dropped)
        self.queue_table.preview_requested.connect(self._on_preview_row)
        self.queue_table.remove_bg_requested.connect(self._on_remove_bg_row)
        self.queue_table.open_folder_requested.connect(self._on_open_folder_row)
        self.queue_table.itemSelectionChanged.connect(self._on_table_selection_changed)

        self._init_shortcuts()

    def _init_shortcuts(self) -> None:
        """Registers keyboard shortcuts for the most common bulk actions."""
        QShortcut(QKeySequence("Ctrl+O"), self, activated=self._on_add_images)
        QShortcut(QKeySequence("Ctrl+Shift+O"), self, activated=self._on_add_folder)
        QShortcut(QKeySequence("Delete"), self, activated=self._on_remove_selected)
        QShortcut(QKeySequence("Ctrl+Return"), self, activated=self._on_start_upscaling)

    def _on_add_images(self):
        """Handles file dialog selection for individual images."""
        file_filter = "Supported Images (*.jpg *.jpeg *.png *.webp);;All Files (*.*)"
        file_names, _ = QFileDialog.getOpenFileNames(
            self, "Select Images to Upscale", "", file_filter
        )
        if file_names:
            paths = [Path(f) for f in file_names]
            self._process_added_paths(paths)

    def _on_add_folder(self):
        """Handles directory selection to add an entire folder."""
        folder = QFileDialog.getExistingDirectory(self, "Select Folder Containing Images")
        if folder:
            dir_path = Path(folder)
            self.settings_panel.set_source_folder(dir_path)
            added, failed = self.queue_manager.add_directory(dir_path)
            self._handle_add_result(added, failed)

    def _on_files_dropped(self, paths: List[Path]):
        """Handles drag-and-drop file paths on the queue table."""
        self._process_added_paths(paths)

    def _process_added_paths(self, paths: List[Path]):
        """Expands directories or adds direct files to the queue."""
        if paths:
            first_p = paths[0]
            source_folder = first_p if first_p.is_dir() else first_p.parent
            self.settings_panel.set_source_folder(source_folder)

        all_file_paths: List[Path] = []
        for p in paths:
            if p.is_dir():
                for sub in p.glob("*"):
                    if sub.is_file():
                        all_file_paths.append(sub)
            else:
                all_file_paths.append(p)

        added, failed = self.queue_manager.add_files(all_file_paths)
        self._handle_add_result(added, failed)

    def _handle_add_result(self, added: List[ImageItem], failed: list):
        """Refreshes the table and reports skipped/failed files."""
        if added:
            self._refresh_queue_table()
            if self.queue_table.rowCount() > 0:
                self.queue_table.selectRow(0)

        if failed and not added:
            # If all failed or duplicates, notify user cleanly
            reasons = set(reason for _, reason in failed)
            QMessageBox.information(
                self,
                "Queue Notice",
                f"No new images were added.\nReason: {', '.join(reasons)}",
            )

    def _on_remove_selected(self):
        """Removes highlighted rows in the queue table."""
        selected_rows = [index.row() for index in self.queue_table.selectionModel().selectedRows()]
        if not selected_rows:
            return

        self.queue_manager.remove_indices(selected_rows)
        self._refresh_queue_table()

    def _on_clear_queue(self):
        """Clears all images from the queue."""
        if len(self.queue_manager) == 0:
            return

        self.queue_manager.clear()
        self._refresh_queue_table()
        self.progress_section.reset()

    def _refresh_queue_table(self):
        """Synchronizes the QTableWidget with items in QueueManager."""
        self.queue_table.setRowCount(0)
        items = self.queue_manager.items
        self.queue_table.setRowCount(len(items))

        for row, item in enumerate(items):
            # Filename
            file_item = QTableWidgetItem(item.filename)
            file_item.setToolTip(str(item.path))
            self.queue_table.setItem(row, QueueTableWidget.COL_FILENAME, file_item)

            # Dimensions
            dim_item = QTableWidgetItem(item.dimensions_str)
            dim_item.setTextAlignment(Qt.AlignCenter)
            self.queue_table.setItem(row, QueueTableWidget.COL_DIMENSIONS, dim_item)

            # File Size
            size_item = QTableWidgetItem(item.file_size_str)
            size_item.setTextAlignment(Qt.AlignCenter)
            self.queue_table.setItem(row, QueueTableWidget.COL_FILESIZE, size_item)

            # Status
            status_item = QTableWidgetItem(item.status)
            status_item.setTextAlignment(Qt.AlignCenter)
            self.queue_table.setItem(row, QueueTableWidget.COL_STATUS, status_item)
            self.queue_table.update_row_status(row, item.status, item.error_message)

        self._update_ui_state()

    def _update_ui_state(self):
        """Updates start button availability and status text."""
        total_items = len(self.queue_manager)
        has_items = total_items > 0

        self.action_bar.btn_start.setEnabled(has_items)
        self.action_bar.btn_clear.setEnabled(has_items)
        self.action_bar.btn_remove.setEnabled(has_items)
        self.action_bar.btn_preview.setEnabled(has_items)
        self.action_bar.btn_remove_bg.setEnabled(has_items)
        self.action_bar.btn_retry_failed.setEnabled(has_items)

        if has_items:
            self.progress_section.update_status(f"{total_items} image(s) ready in queue.")
        else:
            self.progress_section.update_status("Queue is empty. Add or drag and drop images to begin.")

    def _on_table_selection_changed(self):
        """Updates preview and vectorize button states based on current row selection."""
        has_items = len(self.queue_manager) > 0
        self.action_bar.set_selection_actions_enabled(has_items)

    def _on_preview_clicked(self):
        """Opens PreviewDialog for the currently selected row (or first row)."""
        selected_rows = [i.row() for i in self.queue_table.selectionModel().selectedRows()]
        if not selected_rows and len(self.queue_manager) > 0:
            selected_rows = [0]
            self.queue_table.selectRow(0)
        if selected_rows:
            self._on_preview_row(selected_rows[0])

    def _on_preview_row(self, row: int):
        """Opens visual comparison and microstock quality report dialog for the given row."""
        if 0 <= row < len(self.queue_manager):
            item = self.queue_manager.items[row]
            dialog = PreviewDialog(item, self)
            dialog.exec()

    def _on_remove_bg_clicked(self):
        """Opens the batch background removal window for the whole queue."""
        if len(self.queue_manager) == 0:
            return
        selected_rows = [i.row() for i in self.queue_table.selectionModel().selectedRows()]
        row = selected_rows[0] if selected_rows else 0
        self._on_remove_bg_row(row)

    def _on_remove_bg_row(self, row: int):
        """Opens the batch window with every queued image selected by default."""
        if len(self.queue_manager) == 0:
            return
        if not 0 <= row < len(self.queue_manager):
            row = 0
        item = self.queue_manager.items[row]
        dialog = BackgroundDialog(item, self.queue_manager, self)
        dialog.exec()

    def _on_open_folder_row(self, row: int):
        """Opens Windows Explorer at the folder containing the output or source image."""
        if 0 <= row < len(self.queue_manager):
            item = self.queue_manager.items[row]
            target_path = item.preferred_output_path or item.path
            if target_path.exists():
                QDesktopServices.openUrl(QUrl.fromLocalFile(str(target_path.parent)))

    def _on_retry_failed(self):
        """Resets only failed/cancelled items and starts them again."""
        failed = [
            item
            for item in self.queue_manager.items
            if item.status in (ItemStatus.FAILED, ItemStatus.CANCELLED)
        ]
        if not failed:
            QMessageBox.information(
                self, "Retry Failed", "No failed or cancelled items to retry."
            )
            return
        for item in failed:
            item.status = ItemStatus.PENDING
            item.error_message = ""
            item.output_paths = []
            item.output_warnings = []
        self._refresh_queue_table()
        self._on_start_upscaling()

    def _on_start_upscaling(self):
        """Initiates background batch upscaling on pending queue items."""
        pending_items = self.queue_manager.get_pending_items()
        if not pending_items:
            if len(self.queue_manager) == 0:
                return

            # If all items are completed or failed, offer to re-process
            reply = QMessageBox.question(
                self,
                "Re-process Images?",
                "All images in the queue have already been processed.\n"
                "Would you like to reset their status and re-process them?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.Yes,
            )
            if reply == QMessageBox.Yes:
                for item in self.queue_manager.items:
                    item.status = ItemStatus.PENDING
                    item.error_message = ""
                    item.output_paths = []
                self._refresh_queue_table()
                pending_items = self.queue_manager.get_pending_items()
            else:
                return

        settings = self.settings_panel.get_settings()
        out_dir = Path(settings["output_dir"])
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
        except Exception as e:
            QMessageBox.critical(
                self,
                "Invalid Output Folder",
                f"Could not create or access destination folder:\n{out_dir}\n\nError: {e}",
            )
            return

        # Pre-flight: one combined dialog for stock presets; manual mode
        # only gets a non-modal size note (fast vectorize workflow unchanged).
        allow_below_min_mp = False
        manual_large_note = False
        if settings.get("preset"):
            eligible, issues = evaluate_preflight(
                pending_items, settings["scale"], settings["format"]
            )
            hard = [i for i in issues if i.kind == "hard"]
            warnings = [i for i in issues if i.kind == "warning"]
            infos = [i for i in issues if i.kind == "info"]

            if issues:
                sections = []
                if hard:
                    body = "\n".join(f"- {i.item.filename}: {i.reason}" for i in hard)
                    sections.append(f"Will be skipped:\n{body}")
                if infos:
                    body = "\n".join(f"- {i.item.filename}: {i.reason}" for i in infos)
                    sections.append(f"Output size adjusted:\n{body}")
                if warnings:
                    body = "\n".join(f"- {i.item.filename}: {i.reason}" for i in warnings)
                    sections.append(f"Below minimum resolution:\n{body}")
                text = "\n\n".join(sections)
                if warnings:
                    box = QMessageBox(self)
                    box.setIcon(QMessageBox.Question)
                    box.setWindowTitle("Pre-flight Check")
                    box.setText(text + "\n\nProcess below-minimum images anyway?")
                    btn_yes = box.addButton("Include and Start", QMessageBox.YesRole)
                    btn_no = box.addButton("Start without them", QMessageBox.NoRole)
                    btn_cancel = box.addButton("Cancel", QMessageBox.RejectRole)
                    box.exec()
                    clicked = box.clickedButton()
                    if clicked is btn_cancel:
                        return
                    allow_below_min_mp = clicked is btn_yes
                elif hard:
                    QMessageBox.warning(self, "Pre-flight Check", text)
                else:
                    QMessageBox.information(self, "Pre-flight Check", text)

            excluded = hard + ([] if allow_below_min_mp else warnings)
            if excluded:
                for issue in excluded:
                    issue.item.status = ItemStatus.FAILED
                    issue.item.error_message = issue.reason
                self._refresh_queue_table()

            eligible, _ = evaluate_preflight(
                pending_items,
                settings["scale"],
                settings["format"],
                allow_below_min_mp=allow_below_min_mp,
            )
            if not eligible:
                QMessageBox.information(
                    self, "No Eligible Images", "No images remain to process."
                )
                return
            pending_items = eligible
        else:
            _scale = int(settings.get("scale") or 2)
            manual_large_note = any(
                item.width * _scale * item.height * _scale > 70_000_000
                for _, item in pending_items
            )

        self._batch_total_weight = float(
            sum(item.width * item.height for _, item in pending_items)
        )
        self._batch_completed_weight = 0.0
        self._batch_start_time = time.time()
        self._last_tile_stage = ""

        self.action_bar.set_processing_state(True)
        self.settings_panel.set_enabled(False)
        self.progress_section.set_progress(0)
        self.progress_section.update_counts(0, 0, len(pending_items))
        preset = settings.get("preset")
        if preset:
            preset_label = (
                "JPG_Adobe" if "JPG" in str(preset).upper() else "PNG_Adobe"
            )
            self.progress_section.update_status(f"Starting {preset_label} batch...")
        elif manual_large_note:
            self.progress_section.update_status(
                "Starting AI upscaling... (manual mode: output exceeds 70 MP stock ceiling)"
            )
        else:
            self.progress_section.update_status("Starting AI upscaling...")

        self.worker = BatchWorker(
            items=pending_items,
            scale_factor=settings["scale"],
            output_format=settings["format"],
            output_dir=out_dir,
            save_in_source_folder=settings.get("save_in_source_folder", True),
            mode=settings.get("mode", "Line Art"),
            model_name=settings.get("model_name"),
            clean_background=settings.get("clean_background", True),
            pass_models=settings.get("pass_models"),
            allow_below_min_mp=allow_below_min_mp,
            parent=self,
        )

        self.worker.item_started.connect(self._on_item_started)
        self.worker.tile_progress.connect(self._on_tile_progress)
        self.worker.item_completed.connect(self._on_item_completed)
        self.worker.item_fraction.connect(self._on_item_fraction)
        self.worker.item_failed.connect(self._on_item_failed)
        self.worker.batch_progress.connect(self._on_batch_progress)
        self.worker.cancelled.connect(self._on_batch_cancelled)
        self.worker.batch_finished.connect(self._on_batch_finished)

        self.worker.start()

    def _on_stop_upscaling(self):
        """Requests cooperative cancellation of active worker thread."""
        if self.worker and self.worker.isRunning():
            self.action_bar.btn_stop.setEnabled(False)
            self.progress_section.update_status("Cancelling batch... waiting for active tile.")
            self.worker.cancel()

    def _on_item_started(self, row_idx: int, filename: str):
        self.queue_table.update_row_status(row_idx, "Processing...")
        self.progress_section.update_status("Processing...", filename)

    def _on_tile_progress(self, curr: int, total: int, stage_msg: str):
        self._last_tile_stage = stage_msg
        self.progress_section.update_status(stage_msg)

    def _on_item_fraction(self, row_idx: int, fraction: float):
        """Tile-weighted overall progress bar + ETA."""
        if self._batch_total_weight <= 0:
            return
        current_weight = 0.0
        if 0 <= row_idx < len(self.queue_manager):
            item = self.queue_manager.items[row_idx]
            current_weight = float(item.width * item.height)
        overall = (
            self._batch_completed_weight + fraction * current_weight
        ) / self._batch_total_weight
        overall = max(0.0, min(1.0, overall))
        self.progress_section.set_progress(int(overall * 100))
        if overall > 0.01 and self._batch_start_time:
            elapsed = time.time() - self._batch_start_time
            eta = elapsed * (1.0 - overall) / overall
            stage = self._last_tile_stage or "Processing..."
            self.progress_section.update_status(
                f"{stage} - {int(overall * 100)}% - ETA {int(eta // 60)}:{int(eta % 60):02d}"
            )

    def _on_item_completed(self, row_idx: int, output_paths: list):
        warning = ""
        if 0 <= row_idx < len(self.queue_manager):
            item = self.queue_manager.items[row_idx]
            warning = "\n".join(getattr(item, "output_warnings", []) or [])
            self._batch_completed_weight += float(item.width * item.height)
        self.queue_table.update_row_status(row_idx, "Completed", warning=warning)

    def _on_item_failed(self, row_idx: int, error_msg: str):
        if 0 <= row_idx < len(self.queue_manager):
            item = self.queue_manager.items[row_idx]
            self._batch_completed_weight += float(item.width * item.height)
        self.queue_table.update_row_status(row_idx, "Failed", error_msg)

    def _on_batch_progress(self, processed: int, total: int, completed: int, failed: int):
        if self._batch_total_weight <= 0:
            percent = int((processed / total) * 100) if total > 0 else 0
            self.progress_section.set_progress(percent)
        self.progress_section.update_counts(completed, failed, total)

    def _on_batch_cancelled(self):
        self.progress_section.update_status("Batch processing cancelled by user.")

    def _on_batch_finished(self, total: int, completed: int, failed: int):
        self._batch_total_weight = 0.0
        self._batch_completed_weight = 0.0
        self._batch_start_time = 0.0
        self.action_bar.set_processing_state(False)
        self.settings_panel.set_enabled(True)
        self._update_ui_state()

        if self.worker and self.worker.is_cancelled():
            self.progress_section.update_status(
                f"Batch cancelled. Completed: {completed}, Failed: {failed}."
            )
        else:
            self.progress_section.update_status(
                f"Finished! {completed} of {total} image(s) upscaled successfully."
            )

    def closeEvent(self, event):
        """Ensures background thread is safely stopped before window destruction."""
        try:
            _qs = default_qsettings()
            _qs.setValue("geometry", self.saveGeometry())
            _qs.sync()
        except Exception:
            pass
        if hasattr(self, "worker") and self.worker and self.worker.isRunning():
            reply = QMessageBox.question(
                self,
                "Batch In Progress",
                "An upscaling batch is currently running. Do you want to cancel and exit?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if reply == QMessageBox.Yes:
                self.worker.cancel()
                if self.worker.wait(30000):
                    event.accept()
                else:
                    event.ignore()
            else:
                event.ignore()
        else:
            event.accept()
