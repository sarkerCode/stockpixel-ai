"""Settings panel component for upscale factor, output format, and target folder."""

import os
from pathlib import Path
from typing import Optional
from PySide6.QtCore import QSettings, Signal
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
    MODE_PRESETS,
    MODE_SILHOUETTE,
    OUTPUT_FORMATS,
    OUTPUT_PRESET_JPG_TO_JPG_5X,
    OUTPUT_PRESET_PNG_TO_PNG_5X,
    PRESET_JPG_PASS_MODELS,
    PRESET_PNG_PASS_MODELS,
    PROCESSING_MODES,
    UPSCALE_FACTORS,
)


def default_qsettings() -> QSettings:
    """Shared QSettings handle (org overridable for test isolation)."""
    org = os.environ.get("STOCKPIXEL_SETTINGS_ORG", "sarkerCode")
    return QSettings(org, "StockPixelAI")


class SettingsPanel(QFrame):
    """Panel containing essential settings for upscaling and output destination."""

    # Signal emitted when output directory changes
    output_dir_changed = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("cardFrame")
        self._preset = None
        self._init_ui()

    def _init_ui(self):
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(16, 14, 16, 14)
        main_layout.setSpacing(10)

        # Section Title
        title = QLabel("Processing Settings", self)
        title.setObjectName("sectionTitle")
        main_layout.addWidget(title)

        # Stock Export preset (separate dropdown, top decision):
        # Manual = fast custom upscale for vectorizing;
        # JPG_Adobe / PNG_Adobe = locked same-format 5x for stock upload.
        preset_layout = QHBoxLayout()
        preset_layout.setSpacing(12)
        lbl_preset = QLabel("Stock Export:", self)
        lbl_preset.setObjectName("labelSecondary")
        self.combo_preset = QComboBox(self)
        self.combo_preset.addItem("Manual (Fast Upscale)", None)
        self.combo_preset.addItem("JPG_Adobe", OUTPUT_PRESET_JPG_TO_JPG_5X)
        self.combo_preset.addItem("PNG_Adobe", OUTPUT_PRESET_PNG_TO_PNG_5X)
        self.combo_preset.setToolTip(
            "JPG_Adobe: locked 5x JPG to JPG, hybrid denoise, q95 sRGB — "
            "for Adobe Stock + Dreamstime. "
            "PNG_Adobe: locked 5x PNG to PNG, lossless alpha preserved — "
            "for Adobe Stock + Dreamstime. "
            "Manual: fast custom upscale, best before vector tracing."
        )
        self.combo_preset.currentIndexChanged.connect(self._on_preset_changed)
        preset_layout.addWidget(lbl_preset)
        preset_layout.addWidget(self.combo_preset, stretch=1)
        main_layout.addLayout(preset_layout)

        self.lbl_preset_info = QLabel("", self)
        self.lbl_preset_info.setObjectName("labelSecondary")
        self.lbl_preset_info.setWordWrap(True)
        main_layout.addWidget(self.lbl_preset_info)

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
            "Save in source folder's 'upscaled' subfolder", self
        )
        self.chk_same_folder.setChecked(True)
        self.chk_same_folder.setToolTip(
            "Creates an 'upscaled' folder beside each source image and saves there."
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
        self._update_preset_info()
        self._restore_settings()
        self._connect_persistence()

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

    def _save_settings(self):
        try:
            qs = default_qsettings()
            qs.setValue("mode", self.combo_mode.currentText())
            qs.setValue("factor", self.combo_factor.currentData())
            qs.setValue("format", self.combo_format.currentText())
            qs.setValue("preset", self._preset or "")
            qs.setValue("denoise", self.chk_denoise.isChecked())
            qs.setValue("clean_bg", self.chk_clean_bg.isChecked())
            qs.setValue("same_folder", self.chk_same_folder.isChecked())
            qs.setValue("custom_dir", str(self._custom_output_dir))
            qs.sync()
        except Exception:
            pass

    def _connect_persistence(self):
        save = lambda *_: self._save_settings()
        self.combo_mode.currentTextChanged.connect(save)
        self.combo_preset.currentIndexChanged.connect(save)
        self.combo_factor.currentIndexChanged.connect(save)
        self.combo_format.currentTextChanged.connect(save)
        self.chk_denoise.toggled.connect(save)
        self.chk_clean_bg.toggled.connect(save)
        self.chk_same_folder.toggled.connect(save)
        self.edit_output_dir.editingFinished.connect(save)

    def _restore_settings(self):
        try:
            qs = default_qsettings()
        except Exception:
            return
        if not qs.contains("mode"):
            return

        def _as_bool(value, default=False):
            if isinstance(value, bool):
                return value
            if value is None:
                return default
            return str(value).lower() in ("true", "1", "yes")

        widgets = [
            self.combo_mode, self.combo_factor, self.combo_format,
            self.combo_preset, self.chk_denoise, self.chk_clean_bg,
            self.chk_same_folder,
        ]
        for w in widgets:
            w.blockSignals(True)
        try:
            mode_idx = self.combo_mode.findText(str(qs.value("mode", "") or ""))
            if mode_idx >= 0:
                self.combo_mode.setCurrentIndex(mode_idx)
            try:
                factor_idx = self.combo_factor.findData(int(qs.value("factor")))
            except Exception:
                factor_idx = -1
            if factor_idx >= 0:
                self.combo_factor.setCurrentIndex(factor_idx)
            fmt_idx = self.combo_format.findText(str(qs.value("format", "") or ""))
            if fmt_idx >= 0:
                self.combo_format.setCurrentIndex(fmt_idx)
            preset_val = str(qs.value("preset", "") or "")
            preset_idx = self.combo_preset.findData(preset_val if preset_val else None)
            if preset_idx >= 0:
                self.combo_preset.setCurrentIndex(preset_idx)
            self._preset = self.combo_preset.currentData()
            if self._preset is None:
                self.chk_denoise.setChecked(
                    _as_bool(qs.value("denoise"), self.chk_denoise.isChecked())
                )
            self.chk_clean_bg.setChecked(
                _as_bool(qs.value("clean_bg"), self.chk_clean_bg.isChecked())
            )
            same_folder = _as_bool(qs.value("same_folder"), True)
            self.chk_same_folder.setChecked(same_folder)
            custom_dir = str(qs.value("custom_dir", "") or "")
            if custom_dir:
                self._custom_output_dir = Path(custom_dir)
        finally:
            for w in widgets:
                w.blockSignals(False)
        self._on_same_folder_toggled(self.chk_same_folder.isChecked())
        if self._preset is not None:
            self._on_preset_changed(self.combo_preset.currentIndex())
        else:
            self._update_preset_info()

    def _update_preset_info(self):
        """Updates the helper line under the Stock Export dropdown."""
        if self._preset == OUTPUT_PRESET_JPG_TO_JPG_5X:
            self.lbl_preset_info.setText(
                "JPG_Adobe locked: up to 5x · JPG · max 70 MP · q95 sRGB · "
                "hybrid denoise · Adobe Stock + Dreamstime-ready"
            )
            self.lbl_preset_info.setStyleSheet("color: #0284C7;")
        elif self._preset == OUTPUT_PRESET_PNG_TO_PNG_5X:
            self.lbl_preset_info.setText(
                "PNG_Adobe locked: up to 5x · PNG lossless · alpha preserved · "
                "max 70 MP · Adobe Stock + Dreamstime-ready"
            )
            self.lbl_preset_info.setStyleSheet("color: #0284C7;")
        else:
            self.lbl_preset_info.setText(
                "Manual settings — fast custom upscale, best before vector tracing."
            )
            self.lbl_preset_info.setStyleSheet("")

    def _on_preset_changed(self, _index: int):
        """Locks factor/format/denoise when a same-format 5x preset is active."""
        self._preset = self.combo_preset.currentData()
        locked = self._preset is not None
        if locked:
            self.combo_factor.setCurrentIndex(UPSCALE_FACTORS.index(5))
            self.combo_format.setCurrentText(
                "JPG" if self._preset == OUTPUT_PRESET_JPG_TO_JPG_5X else "PNG"
            )
            # Informational only: the preset pass-model policy drives inference.
            self.chk_denoise.setChecked(self._preset == OUTPUT_PRESET_JPG_TO_JPG_5X)
        self.combo_factor.setEnabled(not locked)
        self.combo_format.setEnabled(not locked)
        self.chk_denoise.setEnabled(not locked)
        self._update_preset_info()

    def _on_mode_changed(self, mode: str):
        """Automatically updates default processing flags based on active category."""
        if getattr(self, "_preset", None) is not None:
            return  # preset model policy is locked; do not flip denoise
        preset = MODE_PRESETS.get(mode)
        if preset is not None:
            # Mode seeds the toggle; the user can still flip it afterwards
            # (clean AI-generated sources keep thin strokes sans denoise).
            self.chk_denoise.setChecked(preset.denoise_default)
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

        if self._preset == OUTPUT_PRESET_JPG_TO_JPG_5X:
            pass_models = PRESET_JPG_PASS_MODELS
            effective_format = OUTPUT_PRESET_JPG_TO_JPG_5X
        elif self._preset == OUTPUT_PRESET_PNG_TO_PNG_5X:
            pass_models = PRESET_PNG_PASS_MODELS
            effective_format = OUTPUT_PRESET_PNG_TO_PNG_5X
        else:
            pass_models = None
            effective_format = self.combo_format.currentText()

        return {
            "mode": mode,
            "model_name": model_name,
            "scale": self.combo_factor.currentData(),
            "format": effective_format,
            "preset": self._preset,
            "pass_models": pass_models,
            "clean_background": self.chk_clean_bg.isChecked(),
            "denoise": denoise,
            "save_in_source_folder": save_in_source,
            "output_dir": out_dir,
        }

    def set_enabled(self, enabled: bool):
        """Enable or disable controls during processing."""
        locked = getattr(self, "_preset", None) is not None
        self.combo_mode.setEnabled(enabled)
        self.combo_preset.setEnabled(enabled)
        self.combo_factor.setEnabled(enabled and not locked)
        self.combo_format.setEnabled(enabled and not locked)
        self.chk_clean_bg.setEnabled(enabled)
        self.chk_denoise.setEnabled(enabled and not locked)
        self.chk_same_folder.setEnabled(enabled)
        is_custom = enabled and not self.chk_same_folder.isChecked()
        self.edit_output_dir.setEnabled(is_custom)
        self.btn_browse.setEnabled(is_custom)
