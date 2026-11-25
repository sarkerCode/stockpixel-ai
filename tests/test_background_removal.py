"""Tests for offline background removal engine and dialog."""

import numpy as np
from pathlib import Path
from PIL import Image, ImageDraw

from stockpixel.config import bg_output_dir
from stockpixel.core.queue_manager import ImageItem, QueueManager
from stockpixel.engine.background_remover import detect_background_color, remove_background
from stockpixel.ui.background_dialog import BackgroundBatchWorker, BackgroundDialog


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


def test_enclosed_background_color_is_removed():
    """Pixelcut-style removal also clears background-colored gaps inside patterns."""
    img = Image.new("RGB", (200, 200), "white")
    draw = ImageDraw.Draw(img)
    draw.rectangle([30, 30, 170, 170], fill=(220, 30, 40))
    draw.rectangle([80, 80, 120, 120], fill=(255, 255, 255))

    for use_grabcut in (False, True):
        out = remove_background(img, tolerance=32, feather=1, use_grabcut=use_grabcut)
        arr = np.asarray(out)

        assert arr[0, 0, 3] == 0, f"corner with grabcut={use_grabcut}"
        assert arr[100, 100, 3] == 0, f"enclosed white with grabcut={use_grabcut}"


def test_flat_color_pattern_is_not_destroyed():
    """Flat-color artwork on cream must keep every leaf; only cream gaps go clear."""
    img = Image.new("RGB", (400, 300), (245, 240, 225))
    draw = ImageDraw.Draw(img)
    colors = [(20, 60, 50), (200, 90, 60), (160, 205, 190)]
    for i in range(24):
        x, y = (i % 6) * 65, (i // 6) * 75
        draw.ellipse([x, y, x + 70, y + 70], fill=colors[i % 3])

    out = remove_background(img, tolerance=32, feather=1)
    arr = np.asarray(out)

    assert arr[0, 0, 3] == 0  # cream background removed

    for position, expected in (((35, 35), colors[0]), ((165, 35), colors[2])):
        x, y = position
        assert arr[y, x, 3] > 200  # subject pixel survived
        assert tuple(arr[y, x, :3]) == expected

    assert (arr[:, :, 3] == 255).mean() > 0.3  # large artwork area preserved


def test_large_flat_art_has_no_global_alpha_haze():
    """Large JPEG-like artwork must stay crisp, not become mostly semi-transparent."""
    rng = np.random.default_rng(7)
    base = np.array([247, 243, 237], dtype=np.int16)
    arr = base + rng.integers(-3, 4, size=(1200, 3400, 3), dtype=np.int16)
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(img)
    colors = [(188, 156, 68), (76, 84, 52), (108, 124, 76)]
    for i in range(60):
        x, y = (i % 12) * 270, (i // 12) * 220
        draw.ellipse([x, y, x + 190, y + 150], fill=colors[i % 3])

    out = remove_background(img, tolerance=32, feather=2)
    alpha = np.asarray(out)[:, :, 3]

    assert (alpha == 0).mean() > 0.3  # cream removed
    assert (alpha == 255).mean() > 0.15  # solid artwork preserved
    # The old global feather left >40% of pixels partially transparent.
    assert ((alpha > 0) & (alpha < 255)).mean() < 0.03
    assert (alpha == 254).mean() < 0.005


def test_bg_output_dir_is_sibling_of_upscaled(tmp_path: Path):
    """BG-Removed always sits beside the upscaled folder in the source folder."""
    upscaled = tmp_path / "upscaled"
    upscaled.mkdir()
    assert bg_output_dir(upscaled / "art_upscaled.png") == tmp_path / "BG-Removed"
    assert bg_output_dir(tmp_path / "art.png") == tmp_path / "BG-Removed"


def test_background_batch_writes_to_bg_removed(qtbot, tmp_path: Path):
    """Batch background removal saves into the auto-created BG-Removed folder."""
    source = tmp_path / "art.png"
    Image.new("RGB", (80, 80), "white").save(source)

    worker = BackgroundBatchWorker(
        jobs=[(source, source.name)], tolerance=32, feather=1, use_grabcut=False
    )
    with qtbot.waitSignal(worker.finished, timeout=15000):
        worker.start()

    assert (tmp_path / "BG-Removed" / "art_nobg.png").exists()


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
