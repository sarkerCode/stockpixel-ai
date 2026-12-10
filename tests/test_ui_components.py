"""Unit tests for UI components and MainWindow layout."""

import pytest
from pathlib import Path
from PIL import Image
from PySide6.QtGui import QShortcut
from PySide6.QtWidgets import QLabel

from stockpixel.config import (
    APP_NAME,
    DEFAULT_OUTPUT_FORMAT,
    DEFAULT_UPSCALE_FACTOR,
)
from stockpixel.ui.components.action_bar import ActionBarWidget
from stockpixel.ui.components.header import HeaderWidget
from stockpixel.ui.components.progress_section import ProgressSectionWidget
from stockpixel.ui.components.queue_table import QueueTableWidget
from stockpixel.ui.components.settings_panel import SettingsPanel
from stockpixel.ui.main_window import MainWindow


@pytest.fixture
def temp_image_files(tmp_path: Path):
    """Creates temporary images for testing MainWindow table integration."""
    img1 = tmp_path / "art1.png"
    Image.new("RGB", (100, 100), color="white").save(img1)

    img2 = tmp_path / "art2.jpg"
    Image.new("RGB", (200, 300), color="black").save(img2)

    return [img1, img2]


def test_main_window_structure(qapp):
    """Verifies MainWindow initializes with all required subcomponents."""
    window = MainWindow()
    assert window.windowTitle() == APP_NAME
    assert isinstance(window.header, HeaderWidget)
    assert isinstance(window.settings_panel, SettingsPanel)
    assert isinstance(window.action_bar, ActionBarWidget)
    assert isinstance(window.queue_table, QueueTableWidget)
    assert isinstance(window.progress_section, ProgressSectionWidget)


def test_main_window_queue_integration(qapp, temp_image_files):
    """Verifies MainWindow correctly updates table when images are added and cleared."""
    window = MainWindow()
    assert window.queue_table.rowCount() == 0
    assert not window.action_bar.btn_start.isEnabled()

    # Add images via drop/process method
    window._process_added_paths(temp_image_files)
    assert window.queue_table.rowCount() == 2
    assert window.action_bar.btn_start.isEnabled()

    # Check cell values
    assert window.queue_table.item(0, QueueTableWidget.COL_FILENAME).text() == "art1.png"
    assert window.queue_table.item(0, QueueTableWidget.COL_DIMENSIONS).text() == "100 × 100"

    assert window.queue_table.item(1, QueueTableWidget.COL_FILENAME).text() == "art2.jpg"
    assert window.queue_table.item(1, QueueTableWidget.COL_DIMENSIONS).text() == "200 × 300"

    # Clear queue
    window._on_clear_queue()
    assert window.queue_table.rowCount() == 0
    assert not window.action_bar.btn_start.isEnabled()


def test_settings_panel_defaults(qapp):
    """Verifies SettingsPanel contains expected default settings."""
    panel = SettingsPanel()
    settings = panel.get_settings()

    assert settings["mode"] == "Color Vector"
    assert settings["scale"] == DEFAULT_UPSCALE_FACTOR
    assert settings["format"] == DEFAULT_OUTPUT_FORMAT
    assert settings["clean_background"] is True
    assert settings["denoise"] is False
    assert settings["output_dir"] is not None
    assert settings["preset"] is None
    assert settings["pass_models"] is None
    # Separate Stock Export dropdown with the Adobe preset names.
    assert [panel.combo_preset.itemText(i) for i in range(panel.combo_preset.count())] == [
        "Manual (Fast Upscale)",
        "JPG_Adobe",
        "PNG_Adobe",
    ]
    assert "Manual settings" in panel.lbl_preset_info.text()


def test_settings_panel_5x_preset_locks(qapp):
    """Selecting a 5x preset locks factor/format/denoise and sets pass models."""
    from stockpixel.config import (
        OUTPUT_PRESET_JPG_TO_JPG_5X,
        OUTPUT_PRESET_PNG_TO_PNG_5X,
        PRESET_JPG_PASS_MODELS,
        PRESET_PNG_PASS_MODELS,
    )

    panel = SettingsPanel()
    presets = panel.combo_preset
    jpg_idx = presets.findData(OUTPUT_PRESET_JPG_TO_JPG_5X)
    png_idx = presets.findData(OUTPUT_PRESET_PNG_TO_PNG_5X)
    assert jpg_idx >= 0 and png_idx >= 0

    presets.setCurrentIndex(jpg_idx)
    settings = panel.get_settings()
    assert settings["preset"] == OUTPUT_PRESET_JPG_TO_JPG_5X
    assert settings["format"] == OUTPUT_PRESET_JPG_TO_JPG_5X
    assert settings["scale"] == 5
    assert settings["pass_models"] == PRESET_JPG_PASS_MODELS
    assert not panel.combo_factor.isEnabled()
    assert not panel.combo_format.isEnabled()
    assert not panel.chk_denoise.isEnabled()
    assert "JPG_Adobe locked" in panel.lbl_preset_info.text()
    assert "Adobe Stock + Dreamstime-ready" in panel.lbl_preset_info.text()

    # Mode change must not unlock the preset denoise policy.
    panel.combo_mode.setCurrentText("Silhouette")
    assert panel.chk_denoise.isChecked() is True

    presets.setCurrentIndex(png_idx)
    settings = panel.get_settings()
    assert settings["format"] == OUTPUT_PRESET_PNG_TO_PNG_5X
    assert settings["pass_models"] == PRESET_PNG_PASS_MODELS
    assert panel.chk_denoise.isChecked() is False
    assert "PNG_Adobe locked" in panel.lbl_preset_info.text()

    # Back to custom restores manual control.
    presets.setCurrentIndex(0)
    assert panel.combo_factor.isEnabled()
    assert panel.get_settings()["preset"] is None


def test_header_credit_and_shortcuts(qapp):
    """Subtle attribution is shown and bulk shortcuts are registered."""
    window = MainWindow()
    credits = [label.text() for label in window.header.findChildren(QLabel)]
    assert any("sarkerCode" in text for text in credits)

    shortcuts = {s.key().toString() for s in window.findChildren(QShortcut)}
    assert {"Ctrl+O", "Ctrl+Shift+O", "Del", "Ctrl+Return"} <= shortcuts


def test_queue_table_columns_and_status(qapp):
    """Verifies QueueTableWidget columns configuration and status formatting."""
    table = QueueTableWidget()
    assert table.columnCount() == 4
    assert table.horizontalHeaderItem(0).text() == "File Name"
    assert table.horizontalHeaderItem(1).text() == "Dimensions"
    assert table.horizontalHeaderItem(2).text() == "Size"
    assert table.horizontalHeaderItem(3).text() == "Status"

    table.setRowCount(1)
    table.update_row_status(0, "Completed")
    assert table.item(0, QueueTableWidget.COL_STATUS).text() == "Completed"

    table.update_row_status(0, "Failed", error_message="Corrupted JPEG header")
    assert table.item(0, QueueTableWidget.COL_STATUS).text() == "Failed"
    assert table.item(0, QueueTableWidget.COL_STATUS).toolTip() == "Corrupted JPEG header"


def test_action_bar_state(qapp):
    """Verifies button enabled/disabled states toggle cleanly during processing."""
    bar = ActionBarWidget()
    assert not bar.btn_stop.isEnabled()

    bar.set_processing_state(is_processing=True)
    assert not bar.btn_add_files.isEnabled()
    assert not bar.btn_start.isEnabled()
    assert bar.btn_stop.isEnabled()

    bar.set_processing_state(is_processing=False)
    assert bar.btn_add_files.isEnabled()
    assert not bar.btn_stop.isEnabled()


def test_progress_section_updates(qapp):
    """Verifies ProgressSectionWidget counters and progress bar values."""
    progress = ProgressSectionWidget()
    progress.set_progress(50)
    assert progress.progress_bar.value() == 50

    progress.update_counts(completed=3, failed=1, total=4)
    assert "3/4" in progress.lbl_completed.text()
    assert "1" in progress.lbl_failed.text()

    progress.reset()
    assert progress.progress_bar.value() == 0
    assert "0" in progress.lbl_completed.text()


def test_main_window_start_and_stop_batch(qapp, temp_image_files, tmp_path: Path):
    """Verifies MainWindow initiates worker and responds to stop request."""
    window = MainWindow()
    out_dir = tmp_path / "win_out"
    window.settings_panel.edit_output_dir.setText(str(out_dir))

    window._process_added_paths(temp_image_files)
    assert len(window.queue_manager.get_pending_items()) == 2

    # Start upscaling
    window._on_start_upscaling()
    assert window.worker is not None
    assert window.action_bar.btn_stop.isEnabled()
    assert not window.action_bar.btn_start.isEnabled()

    # Cancel immediately
    window._on_stop_upscaling()
    assert window.worker.is_cancelled()
    window.worker.wait(10000)
    assert not window.worker.isRunning()


def test_settings_panel_source_folder_sync(qapp, tmp_path: Path):
    """Verifies that SettingsPanel automatically defaults to source folder."""
    panel = SettingsPanel()
    assert panel.chk_same_folder.isChecked()
    assert not panel.edit_output_dir.isEnabled()

    src_dir = tmp_path / "MyDrawings"
    src_dir.mkdir()
    panel.set_source_folder(src_dir)

    settings = panel.get_settings()
    assert settings["save_in_source_folder"] is True
    assert settings["output_dir"] == src_dir
    assert panel.edit_output_dir.text() == str(src_dir)

    # When unchecked, allows custom folder
    panel.chk_same_folder.setChecked(False)
    assert panel.edit_output_dir.isEnabled()
    assert panel.btn_browse.isEnabled()


def test_main_window_auto_select_row_and_actions(qapp, temp_image_files):
    """Verifies row 0 is auto-selected on import and actions are enabled."""
    window = MainWindow()
    assert not window.action_bar.btn_preview.isEnabled()
    assert not window.action_bar.btn_remove_bg.isEnabled()

    # Import files
    window._process_added_paths(temp_image_files)

    # Actions are now enabled and row 0 is selected
    assert window.action_bar.btn_preview.isEnabled()
    assert window.action_bar.btn_remove_bg.isEnabled()
    assert window.queue_table.currentRow() == 0
    assert window.settings_panel._last_source_folder == temp_image_files[0].parent

def test_settings_persistence_roundtrip(qapp):
    """Manual toggle after mode change survives a new panel (QSettings)."""
    panel = SettingsPanel()
    panel.combo_mode.setCurrentText("Silhouette")
    panel.combo_factor.setCurrentIndex(panel.combo_factor.findData(4))
    panel.chk_denoise.setChecked(False)
    panel.chk_clean_bg.setChecked(False)

    restored = SettingsPanel()
    assert restored.combo_mode.currentText() == "Silhouette"
    assert restored.combo_factor.currentData() == 4
    assert restored.chk_denoise.isChecked() is False
    assert restored.chk_clean_bg.isChecked() is False


def test_retry_failed_button_and_weighted_progress(qapp, tmp_path):
    """Retry button exists; tile-weighted progress drives the bar."""
    import time as _time

    window = MainWindow()
    assert hasattr(window.action_bar, "btn_retry_failed")

    img_path = tmp_path / "w.png"
    Image.new("RGB", (100, 100), (255, 255, 255)).save(img_path)
    assert window.queue_manager.add_file(img_path)[0]

    window._batch_total_weight = 20000.0
    window._batch_completed_weight = 0.0
    window._batch_start_time = _time.time()
    window._on_item_fraction(0, 0.5)
    assert window.progress_section.progress_bar.value() == 25
