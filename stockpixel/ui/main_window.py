"""Main application window for StockPixel AI."""

from pathlib import Path
from typing import List, Optional
from PySide6.QtCore import Qt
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
from stockpixel.core.queue_manager import ImageItem, QueueManager
from stockpixel.ui.components.action_bar import ActionBarWidget
from stockpixel.ui.components.header import HeaderWidget
from stockpixel.ui.components.progress_section import ProgressSectionWidget
from stockpixel.ui.components.queue_table import QueueTableWidget
from stockpixel.ui.components.settings_panel import SettingsPanel
from stockpixel.utils.logger import logger


class MainWindow(QMainWindow):
    """Primary application desktop window hosting all UI components."""

    def __init__(self):
        super().__init__()
        self.setWindowTitle(APP_NAME)
        self.resize(960, 680)
        self.setMinimumSize(800, 550)

        self.queue_manager = QueueManager()

        self._init_ui()
        self._connect_signals()
        self._update_ui_state()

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

        # Drag and Drop on Queue Table
        self.queue_table.files_dropped.connect(self._on_files_dropped)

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
            added, failed = self.queue_manager.add_directory(dir_path)
            self._handle_add_result(added, failed)

    def _on_files_dropped(self, paths: List[Path]):
        """Handles drag-and-drop file paths on the queue table."""
        self._process_added_paths(paths)

    def _process_added_paths(self, paths: List[Path]):
        """Expands directories or adds direct files to the queue."""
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

        if has_items:
            self.progress_section.update_status(f"{total_items} image(s) ready in queue.")
        else:
            self.progress_section.update_status("Queue is empty. Add or drag and drop images to begin.")
