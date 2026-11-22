"""Progress section displaying overall progress bar, batch counters, and live status."""

from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QVBoxLayout,
)

from stockpixel.config import COLOR_ERROR, COLOR_SUCCESS, COLOR_TEXT_SECONDARY


class ProgressSectionWidget(QFrame):
    """Component presenting overall progress, batch counters, and status updates."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("cardFrame")
        self._init_ui()

    def _init_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 12, 16, 12)
        layout.setSpacing(8)

        # Progress bar
        self.progress_bar = QProgressBar(self)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(False)
        layout.addWidget(self.progress_bar)

        # Bottom info row: [Status message / current file] <stretch> [Counters: Completed / Failed]
        info_row = QHBoxLayout()
        info_row.setSpacing(16)

        self.lbl_status = QLabel("Ready to upscale images.", self)
        self.lbl_status.setObjectName("labelSecondary")
        info_row.addWidget(self.lbl_status, stretch=1)

        # Counters layout
        counters_layout = QHBoxLayout()
        counters_layout.setSpacing(12)

        self.lbl_completed = QLabel("Completed: 0", self)
        self.lbl_completed.setStyleSheet(f"font-weight: 600; color: {COLOR_SUCCESS};")
        counters_layout.addWidget(self.lbl_completed)

        self.lbl_failed = QLabel("Failed: 0", self)
        self.lbl_failed.setStyleSheet(f"font-weight: 600; color: {COLOR_ERROR};")
        counters_layout.addWidget(self.lbl_failed)

        info_row.addLayout(counters_layout)
        layout.addLayout(info_row)

    def set_progress(self, percent: int):
        """Sets the progress bar percentage (0-100)."""
        self.progress_bar.setValue(max(0, min(100, percent)))

    def update_status(self, message: str, current_file: str = ""):
        """Updates the status text message."""
        if current_file:
            self.lbl_status.setText(f"Processing: {current_file} ({message})")
        else:
            self.lbl_status.setText(message)

    def update_counts(self, completed: int, failed: int, total: int):
        """Updates the completion and failure statistics."""
        self.lbl_completed.setText(f"Completed: {completed}/{total}")
        self.lbl_failed.setText(f"Failed: {failed}")

    def reset(self):
        """Resets the progress bar and counters to initial ready state."""
        self.progress_bar.setValue(0)
        self.lbl_status.setText("Ready to upscale images.")
        self.lbl_completed.setText("Completed: 0")
        self.lbl_failed.setText("Failed: 0")
