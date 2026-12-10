"""Action buttons bar for queue manipulation and process lifecycle control."""

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QHBoxLayout, QPushButton, QVBoxLayout, QWidget


class ActionBarWidget(QWidget):
    """Bar housing primary and secondary actions for managing queue and upscaling."""

    # Action Signals
    add_images_clicked = Signal()
    add_folder_clicked = Signal()
    remove_selected_clicked = Signal()
    clear_queue_clicked = Signal()
    preview_clicked = Signal()
    remove_bg_clicked = Signal()
    start_clicked = Signal()
    stop_clicked = Signal()
    retry_failed_clicked = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("actionBar")
        self._init_ui()

    def _init_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 4, 0, 4)
        root.setSpacing(8)

        # Row 1: queue management (left) + lifecycle actions (right)
        queue_row = QHBoxLayout()
        queue_row.setSpacing(8)

        self.btn_add_files = QPushButton("➕ Add Images", self)
        self.btn_add_files.clicked.connect(self.add_images_clicked.emit)
        queue_row.addWidget(self.btn_add_files)

        self.btn_add_folder = QPushButton("📁 Add Folder", self)
        self.btn_add_folder.clicked.connect(self.add_folder_clicked.emit)
        queue_row.addWidget(self.btn_add_folder)

        self.btn_clear = QPushButton("Clear Queue", self)
        self.btn_clear.clicked.connect(self.clear_queue_clicked.emit)
        queue_row.addWidget(self.btn_clear)

        queue_row.addStretch()

        self.btn_stop = QPushButton("⏹ Stop", self)
        self.btn_stop.setObjectName("dangerButton")
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self.stop_clicked.emit)
        queue_row.addWidget(self.btn_stop)

        self.btn_start = QPushButton("🚀 Start Upscaling", self)
        self.btn_start.setObjectName("primaryButton")
        self.btn_start.setEnabled(False)
        self.btn_start.clicked.connect(self.start_clicked.emit)
        queue_row.addWidget(self.btn_start)

        # Row 2: image tools
        tools_row = QHBoxLayout()
        tools_row.setSpacing(8)

        self.btn_remove = QPushButton("🗑️ Remove", self)
        self.btn_remove.setToolTip("Remove selected images from the queue.")
        self.btn_remove.clicked.connect(self.remove_selected_clicked.emit)
        tools_row.addWidget(self.btn_remove)

        self.btn_preview = QPushButton("👁️ Preview", self)
        self.btn_preview.setEnabled(False)
        self.btn_preview.setToolTip(
            "Open Before / After comparison & Microstock Quality report for selected image."
        )
        self.btn_preview.clicked.connect(self.preview_clicked.emit)
        tools_row.addWidget(self.btn_preview)

        self.btn_remove_bg = QPushButton("🪄 Remove BG", self)
        self.btn_remove_bg.setEnabled(False)
        self.btn_remove_bg.setToolTip(
            "Open the batch window for all queued images and export transparent PNGs."
        )
        self.btn_remove_bg.clicked.connect(self.remove_bg_clicked.emit)
        tools_row.addWidget(self.btn_remove_bg)

        self.btn_retry_failed = QPushButton("Retry Failed", self)
        self.btn_retry_failed.setToolTip("Re-run only failed or cancelled queue items.")
        self.btn_retry_failed.clicked.connect(self.retry_failed_clicked.emit)
        tools_row.addWidget(self.btn_retry_failed)

        tools_row.addStretch()

        root.addLayout(queue_row)
        root.addLayout(tools_row)

    def set_processing_state(self, is_processing: bool):
        """Toggles button availability based on active processing state."""
        self.btn_add_files.setEnabled(not is_processing)
        self.btn_add_folder.setEnabled(not is_processing)
        self.btn_remove.setEnabled(not is_processing)
        self.btn_clear.setEnabled(not is_processing)
        self.btn_preview.setEnabled(not is_processing)
        self.btn_remove_bg.setEnabled(not is_processing)
        self.btn_retry_failed.setEnabled(not is_processing)
        self.btn_start.setEnabled(not is_processing)
        self.btn_stop.setEnabled(is_processing)

    def set_selection_actions_enabled(self, enabled: bool):
        """Controls whether selection-dependent buttons (Preview, Vectorize) are interactive."""
        self.btn_preview.setEnabled(enabled)
        self.btn_remove_bg.setEnabled(enabled)
