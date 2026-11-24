"""Image queue table displaying files, original dimensions, sizes, and processing status."""

from pathlib import Path
from typing import List
from PySide6.QtCore import QPoint, Qt, Signal
from PySide6.QtGui import QAction, QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHeaderView,
    QLabel,
    QMenu,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from stockpixel.config import COLOR_ERROR, COLOR_PRIMARY, COLOR_SUCCESS, COLOR_TEXT_SECONDARY
from stockpixel.ui.styles import CONTEXT_MENU_STYLESHEET


class QueueTableWidget(QTableWidget):
    """Table widget presenting the image queue with drag-and-drop support."""

    # Signal emitted when files are dropped onto the widget
    files_dropped = Signal(list)
    preview_requested = Signal(int)
    vectorize_requested = Signal(int)
    color_vectorize_requested = Signal(int)
    remove_bg_requested = Signal(int)
    open_folder_requested = Signal(int)

    COL_FILENAME = 0
    COL_DIMENSIONS = 1
    COL_FILESIZE = 2
    COL_STATUS = 3

    def __init__(self, parent=None):
        super().__init__(parent)
        self._init_ui()

    def _init_ui(self):
        self.setColumnCount(4)
        self.setHorizontalHeaderLabels(["File Name", "Dimensions", "Size", "Status"])

        # Table configuration
        self.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.verticalHeader().setVisible(False)
        self.setShowGrid(False)
        self.setAlternatingRowColors(True)

        # Header sizing
        header = self.horizontalHeader()
        header.setSectionResizeMode(self.COL_FILENAME, QHeaderView.Stretch)
        header.setSectionResizeMode(self.COL_DIMENSIONS, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(self.COL_FILESIZE, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(self.COL_STATUS, QHeaderView.ResizeToContents)

        # Enable Drag & Drop
        self.setAcceptDrops(True)

        # Context Menu & Double Click
        self.setContextMenuPolicy(Qt.CustomContextMenu)
        self.customContextMenuRequested.connect(self._show_context_menu)
        self.cellDoubleClicked.connect(lambda row, col: self.preview_requested.emit(row))

    def _show_context_menu(self, pos: QPoint):
        """Displays contextual actions for the clicked row."""
        item = self.itemAt(pos)
        if not item:
            return

        row = item.row()
        menu = QMenu(self)
        menu.setStyleSheet(CONTEXT_MENU_STYLESHEET)

        act_preview = menu.addAction("👁️ Preview & Microstock Quality Check")
        act_preview.triggered.connect(lambda: self.preview_requested.emit(row))

        act_vectorize = menu.addAction("📐 Convert to True Vector EPS...")
        act_vectorize.triggered.connect(lambda: self.vectorize_requested.emit(row))

        act_color_vector = menu.addAction("🎨 Convert to Color Vector EPS...")
        act_color_vector.triggered.connect(lambda: self.color_vectorize_requested.emit(row))

        act_remove_bg = menu.addAction("🪄 Remove Background (PNG)")
        act_remove_bg.triggered.connect(lambda: self.remove_bg_requested.emit(row))

        act_folder = menu.addAction("📁 Open Output Folder")
        act_folder.triggered.connect(lambda: self.open_folder_requested.emit(row))

        menu.exec(self.viewport().mapToGlobal(pos))

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragMoveEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event):
        urls = event.mimeData().urls()
        file_paths = []
        for url in urls:
            path = Path(url.toLocalFile())
            file_paths.append(path)

        if file_paths:
            self.files_dropped.emit(file_paths)
            event.acceptProposedAction()

    def update_row_status(self, row: int, status: str, error_message: str = ""):
        """Updates the status text and color for a specific row."""
        if row < 0 or row >= self.rowCount():
            return

        status_item = self.item(row, self.COL_STATUS)
        if not status_item:
            status_item = QTableWidgetItem()
            self.setItem(row, self.COL_STATUS, status_item)

        status_item.setText(status)

        if status.lower() == "completed":
            status_item.setForeground(QColor(COLOR_SUCCESS))
        elif status.lower() == "processing...":
            status_item.setForeground(QColor(COLOR_PRIMARY))
        elif status.lower() == "failed":
            status_item.setForeground(QColor(COLOR_ERROR))
            if error_message:
                status_item.setToolTip(error_message)
        else:
            status_item.setForeground(QColor(COLOR_TEXT_SECONDARY))
