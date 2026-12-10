"""Unit tests for PreviewDialog visual comparison and quality report presentation."""

from pathlib import Path
import pytest
from PIL import Image, ImageDraw

from stockpixel.core.queue_manager import ImageItem
from stockpixel.ui.preview_dialog import PreviewDialog


@pytest.fixture
def test_image_item_with_output(tmp_path: Path) -> ImageItem:
    """Creates a sample ImageItem with an original image and an upscaled output file."""
    orig_path = tmp_path / "original_flower.png"
    img_orig = Image.new("RGB", (200, 200), (255, 255, 255))
    draw_orig = ImageDraw.Draw(img_orig)
    draw_orig.ellipse([40, 40, 160, 160], fill=(0, 0, 0))
    img_orig.save(orig_path)

    up_path = tmp_path / "original_flower_upscaled.png"
    img_up = Image.new("RGB", (400, 400), (255, 255, 255))
    draw_up = ImageDraw.Draw(img_up)
    draw_up.ellipse([80, 80, 320, 320], fill=(0, 0, 0))
    img_up.save(up_path)

    item = ImageItem(
        path=orig_path,
        filename=orig_path.name,
        width=200,
        height=200,
        file_size_bytes=orig_path.stat().st_size,
        image_format="PNG",
        status="Completed",
        output_paths=[up_path],
    )
    return item


def test_preview_dialog_initialization(qtbot, test_image_item_with_output: ImageItem):
    """Verifies PreviewDialog loads original and upscaled images and initializes tabs."""
    dialog = PreviewDialog(test_image_item_with_output)
    qtbot.waitUntil(lambda: dialog.table_checks.rowCount() > 0, timeout=10000)
    assert dialog._load_worker.wait(5000)


    assert dialog.tabs.count() == 2
    assert "Comparison" in dialog.tabs.tabText(0)
    assert "Quality Report" in dialog.tabs.tabText(1)

    # Check that labels contain dimension info
    assert "200 × 200" in dialog.lbl_title_orig.text()
    assert "400 × 400" in dialog.lbl_title_upscaled.text()

    # Check that quality table has rows
    assert dialog.table_checks.rowCount() > 0


def test_preview_dialog_zoom_controls(qtbot, test_image_item_with_output: ImageItem):
    """Verifies zoom in, zoom out, actual size, and fit to window operations."""
    dialog = PreviewDialog(test_image_item_with_output)
    qtbot.waitUntil(lambda: dialog.table_checks.rowCount() > 0, timeout=10000)
    assert dialog._load_worker.wait(5000)

    initial_zoom = dialog.zoom_factor

    # Zoom in
    dialog._zoom_in()
    assert dialog.zoom_factor > initial_zoom

    # Zoom out
    dialog._zoom_out()
    assert dialog.zoom_factor <= initial_zoom + 0.1

    # Actual 100%
    dialog._zoom_actual()
    assert dialog.zoom_factor == 1.0

    # Fit to window
    dialog._zoom_fit()
    assert dialog.zoom_factor > 0.0
