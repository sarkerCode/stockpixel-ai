"""Settings panel component for upscale factor, output format, and target folder."""

from pathlib import Path
from typing import Optional
from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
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
    DEFAULT_BG_CLEANUP_THRESHOLD,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_OUTPUT_FORMAT,
    DEFAULT_PROCESSING_MODE,
    DEFAULT_UPSCALE_FACTOR,
    MODE_COLOR_VECTOR,
    MODE_ILLUSTRATION,
    MODE_LINE_ART,
    MODE_ONE_LINE,
    MODE_SILHOUETTE,
    OUTPUT_FORMATS,
    PROCESSING_MODES,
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

        # 1. Processing Mode (Line Art, Silhouette, Illustration)
        lbl_mode = QLabel("Processing Mode:", self)
        lbl_mode.setObjectName("labelSecondary")
        self.combo_mode = QComboBox(self)
        self.combo_mode.addItems(PROCESSING_MODES)
        self.combo_mode.setCurrentText(DEFAULT_PROCESSING_MODE)
        self.combo_mode.currentTextChanged.connect(self._on_mode_changed)
        grid.addWidget(lbl_mode, 0, 0)
        grid.addWidget(self.combo_mode, 1, 0)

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

        # Enhancement Options Row
        options_layout = QHBoxLayout()
        options_layout.setSpacing(20)

        self.chk_clean_bg = QCheckBox("Clean Background Haze (Pure White)", self)
        self.chk_clean_bg.setChecked(True)
        self.chk_clean_bg.setToolTip("Clamps near-white scanner and compression haze to pure #FFFFFF.")
        options_layout.addWidget(self.chk_clean_bg)

        self.chk_denoise = QCheckBox("Clean Compression Artifacts (Denoise)", self)
        self.chk_denoise.setChecked(True)
        self.chk_denoise.setToolTip(
            "Uses the denoising AI model for scanned / compressed sources. "
            "Turn OFF for clean AI-generated art to keep thin strokes crisp."
        )
        options_layout.addWidget(self.chk_denoise)

        options_layout.addStretch()
        main_layout.addLayout(options_layout)

        # 4. Output Folder Selector
        folder_layout = QVBoxLayout()
        folder_layout.setSpacing(6)

        self.chk_same_folder = QCheckBox(
            "Save in same folder as source image (Original Folder)", self
        )
        self.chk_same_folder.setChecked(True)
        self.chk_same_folder.setToolTip(
            "Automatically saves upscaled images into the same folder as each source image."
        )
        self.chk_same_folder.toggled.connect(self._on_same_folder_toggled)
        folder_layout.addWidget(self.chk_same_folder)

        lbl_folder = QLabel("Custom Output Destination:", self)
        lbl_folder.setObjectName("labelSecondary")
        folder_layout.addWidget(lbl_folder)

        folder_input_layout = QHBoxLayout()
        folder_input_layout.setSpacing(8)

        self.edit_output_dir = QLineEdit(self)
        self.edit_output_dir.setText(str(DEFAULT_OUTPUT_DIR))
        self.edit_output_dir.setPlaceholderText("Select destination directory...")
        self.edit_output_dir.setEnabled(False)
        folder_input_layout.addWidget(self.edit_output_dir, stretch=1)

        self.btn_browse = QPushButton("Browse...", self)
        self.btn_browse.setEnabled(False)
        self.btn_browse.clicked.connect(self._browse_directory)
        folder_input_layout.addWidget(self.btn_browse)

        folder_layout.addLayout(folder_input_layout)
        main_layout.addLayout(folder_layout)

        self._last_source_folder: Optional[Path] = None
        self._custom_output_dir: Path = DEFAULT_OUTPUT_DIR

        # Sync the enhancement flags with the initial mode (the signal is
        # connected after setCurrentText, so it does not fire during setup).
        self._on_mode_changed(self.combo_mode.currentText())

    def _on_same_folder_toggled(self, checked: bool):
        """Toggles between saving in source image directory vs custom folder."""
        self.edit_output_dir.setEnabled(not checked)
        self.btn_browse.setEnabled(not checked)
        if checked:
            if self._last_source_folder:
                self.edit_output_dir.setText(str(self._last_source_folder))
            else:
                self.edit_output_dir.setText("(Same as source image folder)")
        else:
            self.edit_output_dir.setText(str(self._custom_output_dir))

    def set_source_folder(self, folder: Path):
        """Automatically updates the recorded source folder from imported files/folder."""
        self._last_source_folder = Path(folder)
        if self.chk_same_folder.isChecked():
            self.edit_output_dir.setText(str(folder))
            self.output_dir_changed.emit(str(folder))

    def _browse_directory(self):
        current_dir = self.edit_output_dir.text().strip()
        if not current_dir or not Path(current_dir).exists() or current_dir.startswith("("):
            current_dir = str(self._custom_output_dir or Path.home())

        selected_dir = QFileDialog.getExistingDirectory(
            self, "Select Output Folder", current_dir
        )
        if selected_dir:
            self._custom_output_dir = Path(selected_dir)
            self.edit_output_dir.setText(selected_dir)
            self.output_dir_changed.emit(selected_dir)

    def _on_mode_changed(self, mode: str):
        """Automatically updates default processing flags based on active category."""
        if mode in (MODE_ILLUSTRATION, MODE_ONE_LINE, MODE_COLOR_VECTOR):
            # Clean AI-generated / flat-color sources: denoising would soften
            # thin strokes and blur crisp vector color boundaries.
            self.chk_denoise.setChecked(False)
            self.chk_clean_bg.setChecked(True)
        elif mode == MODE_SILHOUETTE:
            # Solid shapes benefit from strong artifact suppression & pure background
            self.chk_denoise.setChecked(True)
            self.chk_clean_bg.setChecked(True)
        else:
            # Line Art
            self.chk_denoise.setChecked(True)
            self.chk_clean_bg.setChecked(True)

    def get_settings(self) -> dict:
        """Returns the currently selected configuration settings."""
        mode = self.combo_mode.currentText()
        denoise = self.chk_denoise.isChecked()

        # Select ONNX model based on denoise selection
        model_name = "noise1_scale2x" if denoise else "scale2x"

        save_in_source = self.chk_same_folder.isChecked()
        out_text = self.edit_output_dir.text().strip()

        if save_in_source and self._last_source_folder:
            out_dir = self._last_source_folder
        elif out_text and not out_text.startswith("("):
            out_dir = Path(out_text)
        elif self._custom_output_dir:
            out_dir = self._custom_output_dir
        else:
            out_dir = DEFAULT_OUTPUT_DIR

        return {
            "mode": mode,
            "model_name": model_name,
            "scale": self.combo_factor.currentData(),
            "format": self.combo_format.currentText(),
            "clean_background": self.chk_clean_bg.isChecked(),
            "denoise": denoise,
            "save_in_source_folder": save_in_source,
            "output_dir": out_dir,
        }

    def set_enabled(self, enabled: bool):
        """Enable or disable controls during processing."""
        self.combo_mode.setEnabled(enabled)
        self.combo_factor.setEnabled(enabled)
        self.combo_format.setEnabled(enabled)
        self.chk_clean_bg.setEnabled(enabled)
        self.chk_denoise.setEnabled(enabled)
        self.chk_same_folder.setEnabled(enabled)
        is_custom = enabled and not self.chk_same_folder.isChecked()
        self.edit_output_dir.setEnabled(is_custom)
        self.btn_browse.setEnabled(is_custom)
