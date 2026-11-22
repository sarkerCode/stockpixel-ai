"""Settings panel component for upscale factor, output format, and target folder."""

from pathlib import Path
from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from stockpixel.config import (
    DEFAULT_OUTPUT_DIR,
    DEFAULT_OUTPUT_FORMAT,
    DEFAULT_UPSCALE_FACTOR,
    OUTPUT_FORMATS,
    UPSCALE_FACTORS,
)


class SettingsPanel(QFrame):
    """Panel containing essential settings for upscaling and output destination."""

    # Signal emitted when output directory changes
    output_dir_changed = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("cardFrame")
        self._init_ui()

    def _init_ui(self):
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(16, 14, 16, 14)
        main_layout.setSpacing(10)

        # Section Title
        title = QLabel("Processing Settings", self)
        title.setObjectName("sectionTitle")
        main_layout.addWidget(title)

        grid = QGridLayout()
        grid.setHorizontalSpacing(16)
        grid.setVerticalSpacing(8)

        # 1. AI Model (Fixed to high-quality Waifu2x Line Art)
        lbl_model = QLabel("AI Model:", self)
        lbl_model.setObjectName("labelSecondary")
        self.combo_model = QComboBox(self)
        self.combo_model.addItems(["Waifu2x Line Art (Optimized for Drawing & Trace)"])
        self.combo_model.setEnabled(False)  # Kept locked to the best line art model
        grid.addWidget(lbl_model, 0, 0)
        grid.addWidget(self.combo_model, 1, 0)

        # 2. Upscale Factor (2x, 4x)
        lbl_factor = QLabel("Upscale Factor:", self)
        lbl_factor.setObjectName("labelSecondary")
        self.combo_factor = QComboBox(self)
        for factor in UPSCALE_FACTORS:
            self.combo_factor.addItem(f"{factor}x", factor)
        default_factor_idx = UPSCALE_FACTORS.index(DEFAULT_UPSCALE_FACTOR)
        self.combo_factor.setCurrentIndex(default_factor_idx)
        grid.addWidget(lbl_factor, 0, 1)
        grid.addWidget(self.combo_factor, 1, 1)

        # 3. Output Format (JPG, PNG, JPG + PNG)
        lbl_format = QLabel("Output Format:", self)
        lbl_format.setObjectName("labelSecondary")
        self.combo_format = QComboBox(self)
        self.combo_format.addItems(OUTPUT_FORMATS)
        self.combo_format.setCurrentText(DEFAULT_OUTPUT_FORMAT)
        grid.addWidget(lbl_format, 0, 2)
        grid.addWidget(self.combo_format, 1, 2)

        main_layout.addLayout(grid)

        # 4. Output Folder Selector
        folder_layout = QVBoxLayout()
        folder_layout.setSpacing(4)

        lbl_folder = QLabel("Output Destination:", self)
        lbl_folder.setObjectName("labelSecondary")
        folder_layout.addWidget(lbl_folder)

        folder_input_layout = QHBoxLayout()
        folder_input_layout.setSpacing(8)

        self.edit_output_dir = QLineEdit(self)
        self.edit_output_dir.setText(str(DEFAULT_OUTPUT_DIR))
        self.edit_output_dir.setPlaceholderText("Select destination directory...")
        folder_input_layout.addWidget(self.edit_output_dir, stretch=1)

        self.btn_browse = QPushButton("Browse...", self)
        self.btn_browse.clicked.connect(self._browse_directory)
        folder_input_layout.addWidget(self.btn_browse)

        folder_layout.addLayout(folder_input_layout)
        main_layout.addLayout(folder_layout)

    def _browse_directory(self):
        current_dir = self.edit_output_dir.text().strip()
        if not current_dir or not Path(current_dir).exists():
            current_dir = str(Path.home())

        selected_dir = QFileDialog.getExistingDirectory(
            self, "Select Output Folder", current_dir
        )
        if selected_dir:
            self.edit_output_dir.setText(selected_dir)
            self.output_dir_changed.emit(selected_dir)

    def get_settings(self) -> dict:
        """Returns the currently selected configuration settings."""
        return {
            "model": "waifu2x_lineart",
            "scale": self.combo_factor.currentData(),
            "format": self.combo_format.currentText(),
            "output_dir": Path(self.edit_output_dir.text().strip() or DEFAULT_OUTPUT_DIR),
        }

    def set_enabled(self, enabled: bool):
        """Enable or disable controls during processing."""
        self.combo_factor.setEnabled(enabled)
        self.combo_format.setEnabled(enabled)
        self.edit_output_dir.setEnabled(enabled)
        self.btn_browse.setEnabled(enabled)
