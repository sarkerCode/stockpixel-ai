"""Tests for offline background removal engine and dialog."""

import numpy as np
from pathlib import Path
from PIL import Image, ImageDraw

from stockpixel.core.queue_manager import ImageItem, QueueManager
from stockpixel.engine.background_remover import detect_background_color, remove_background
from stockpixel.ui.background_dialog import BackgroundDialog


def test_detect_background_color():
    """A uniform white image is detected as a white background."""
    img = Image.new("RGB", (100, 100), "white")
    assert detect_background_color(img) == (255, 255, 255)


def test_remove_background_uniform_white():
    """A subject on white becomes opaque RGBA while the background goes transparent."""
    img = Image.new("RGB", (200, 200), "white")
    ImageDraw.Draw(img).ellipse([50, 50, 150, 150], fill=(220, 30, 40))

    out = remove_background(img, tolerance=32, feather=2, use_grabcut=True)
    arr = np.asarray(out)

    assert out.mode == "RGBA"
    assert arr[0, 0, 3] == 0
    assert arr[100, 100, 3] > 240
    assert abs(int(arr[100, 100, 0]) - 220) <= 5


def test_interior_background_color_is_preserved():
    """White regions fully enclosed by the subject must not be erased."""
    img = Image.new("RGB", (200, 200), "white")
    draw = ImageDraw.Draw(img)
    draw.rectangle([30, 30, 170, 170], fill=(220, 30, 40))
    draw.rectangle([80, 80, 120, 120], fill=(255, 255, 255))

    for use_grabcut in (False, True):
        out = remove_background(img, tolerance=32, feather=1, use_grabcut=use_grabcut)
        arr = np.asarray(out)

        assert arr[0, 0, 3] == 0, f"corner with grabcut={use_grabcut}"
        assert arr[100, 100, 3] > 240, f"enclosed white with grabcut={use_grabcut}"


def test_background_dialog_initialization(qapp, tmp_path: Path):
    """The dialog traces in the background and enables PNG export when done."""
    img_path = tmp_path / "shape.png"
    Image.new("RGB", (100, 100), "white").save(img_path)

    item = ImageItem(
        path=img_path,
        filename=img_path.name,
        width=100,
        height=100,
        file_size_bytes=img_path.stat().st_size,
        image_format="PNG",
    )
    dialog = BackgroundDialog(item)

    for _ in range(4):
        worker = dialog._worker
        if worker and worker.isRunning():
            worker.wait(15000)
        qapp.processEvents()
        if dialog.result_image is not None:
            break

    assert dialog.result_image is not None
    assert dialog.result_image.mode == "RGBA"
    assert dialog.btn_export.isEnabled()
    dialog._stop_worker()


def test_background_batch_button_enabled_for_queue(qapp, tmp_path: Path):
    """Bulk removal is offered when more than one image is queued."""
    manager = QueueManager()
    for name in ("a.png", "b.png"):
        path = tmp_path / name
        Image.new("RGB", (60, 60), "white").save(path)
        manager.add_file(path)

    dialog = BackgroundDialog(manager.items[0], manager)
    for _ in range(4):
        worker = dialog._worker
        if worker and worker.isRunning():
            worker.wait(15000)
        qapp.processEvents()
        if dialog.result_image is not None:
            break

    assert dialog.btn_bulk.isEnabled()
    dialog._stop_worker()
