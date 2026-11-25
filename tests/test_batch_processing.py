"""Automated tests for ImageExporter, BatchWorker, and BatchProcessor."""

from pathlib import Path
from typing import Tuple
import numpy as np
import pytest
from PIL import Image, ImageDraw

from stockpixel.core.batch_processor import BatchConfig, BatchProcessor
from stockpixel.core.exporter import ImageExporter
from stockpixel.core.queue_manager import ImageItem, QueueManager
from stockpixel.core.worker import BatchWorker


@pytest.fixture
def temp_output_dir(tmp_path: Path) -> Path:
    """Provides a temporary output directory."""
    out_dir = tmp_path / "output"
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


@pytest.fixture
def sample_test_images(tmp_path: Path) -> Tuple[Path, Path]:
    """Creates two simple line art test images."""
    img1_path = tmp_path / "line_sample_1.png"
    img2_path = tmp_path / "line_sample_2.png"

    # 1. 100x100 RGB image with black line on white background
    img1 = Image.new("RGB", (100, 100), (255, 255, 255))
    draw1 = ImageDraw.Draw(img1)
    draw1.line([(10, 10), (90, 90)], fill=(0, 0, 0), width=3)
    img1.save(img1_path)

    # 2. 120x120 RGBA image with alpha transparency
    img2 = Image.new("RGBA", (120, 120), (255, 255, 255, 0))
    draw2 = ImageDraw.Draw(img2)
    draw2.rectangle([20, 20, 100, 100], fill=(0, 0, 0, 255))
    img2.save(img2_path)

    return img1_path, img2_path


def test_exporter_safe_output_path(temp_output_dir: Path):
    """Tests non-conflicting output filename generation."""
    # First export
    path1 = ImageExporter.get_safe_output_path(temp_output_dir, "test_art", ".png")
    assert path1.name == "test_art_upscaled.png"
    path1.touch()

    # Second export with existing file
    path2 = ImageExporter.get_safe_output_path(temp_output_dir, "test_art", ".png")
    assert path2.name == "test_art_upscaled_1.png"
    path2.touch()

    # Third export
    path3 = ImageExporter.get_safe_output_path(temp_output_dir, "test_art", ".png")
    assert path3.name == "test_art_upscaled_2.png"


def test_exporter_export_image_jpg_and_png(temp_output_dir: Path):
    """Tests exporting PIL image to JPG and PNG with alpha handling."""
    # RGBA image
    rgba_img = Image.new("RGBA", (80, 80), (255, 255, 255, 0))
    draw = ImageDraw.Draw(rgba_img)
    draw.ellipse([10, 10, 70, 70], fill=(0, 0, 0, 255))

    dummy_source = Path("drawings/sketch.png")

    # Export as JPG (RGBA must be safely composited onto white background)
    jpg_paths = ImageExporter.export_image(
        image=rgba_img,
        original_path=dummy_source,
        output_dir=temp_output_dir,
        output_format="JPG",
    )
    assert len(jpg_paths) == 1
    assert jpg_paths[0].suffix.lower() == ".jpg"
    assert jpg_paths[0].exists()
    with Image.open(jpg_paths[0]) as saved_jpg:
        assert saved_jpg.mode == "RGB"
        assert saved_jpg.size == (80, 80)

    # Export as PNG (preserves RGBA)
    png_paths = ImageExporter.export_image(
        image=rgba_img,
        original_path=dummy_source,
        output_dir=temp_output_dir,
        output_format="PNG",
    )
    assert len(png_paths) == 1
    assert png_paths[0].suffix.lower() == ".png"
    assert png_paths[0].exists()
    with Image.open(png_paths[0]) as saved_png:
        assert saved_png.mode == "RGBA"

    # Export as JPG + PNG (both created)
    both_paths = ImageExporter.export_image(
        image=rgba_img,
        original_path=dummy_source,
        output_dir=temp_output_dir,
        output_format="JPG + PNG",
    )
    assert len(both_paths) == 2
    extensions = {p.suffix.lower() for p in both_paths}
    assert extensions == {".jpg", ".png"}


def test_batch_processor_config():
    """Tests BatchProcessor configuration defaults and worker creation."""
    cfg = BatchConfig(scale_factor=4, output_format="JPG")
    processor = BatchProcessor(config=cfg)

    dummy_item = ImageItem(
        path=Path("dummy.png"),
        filename="dummy.png",
        width=100,
        height=100,
        file_size_bytes=1000,
        image_format="PNG",
    )
    worker = processor.create_worker([(0, dummy_item)])
    assert worker.scale_factor == 4
    assert worker.output_format == "JPG"
    assert processor.active_worker is worker


def test_batch_worker_sequential_execution(
    qtbot, sample_test_images: Tuple[Path, Path], temp_output_dir: Path
):
    """Tests BatchWorker running sequentially on valid test images."""
    img1_path, img2_path = sample_test_images

    qm = QueueManager()
    qm.add_file(img1_path)
    qm.add_file(img2_path)

    pending_items = qm.get_pending_items()
    assert len(pending_items) == 2

    worker = BatchWorker(
        items=pending_items,
        scale_factor=2,
        output_format="PNG",
        output_dir=temp_output_dir,
        tile_size=64,
        tile_overlap=8,
    )

    started_items = []
    completed_items = []
    progress_updates = []
    batch_finished_results = []

    worker.item_started.connect(lambda idx, name: started_items.append((idx, name)))
    worker.item_completed.connect(lambda idx, paths: completed_items.append((idx, paths)))
    worker.batch_progress.connect(
        lambda proc, tot, comp, fail: progress_updates.append((proc, tot, comp, fail))
    )
    worker.batch_finished.connect(
        lambda tot, comp, fail: batch_finished_results.append((tot, comp, fail))
    )

    with qtbot.waitSignal(worker.batch_finished, timeout=30000):
        worker.start()

    # Assertions
    assert len(started_items) == 2
    assert len(completed_items) == 2
    assert len(batch_finished_results) == 1

    total, completed, failed = batch_finished_results[0]
    assert total == 2
    assert completed == 2
    assert failed == 0

    # Verify queue items updated
    for _, item in pending_items:
        assert item.status == "Completed"
        assert len(item.output_paths) == 1
        assert item.output_paths[0].exists()
        assert item.output_paths[0].parent.name == "upscaled"
        assert item.output_paths[0].parent.parent == item.path.parent


def test_batch_worker_error_recovery(qtbot, tmp_path: Path, temp_output_dir: Path):
    """Tests that a corrupted/invalid image fails gracefully without crashing the batch."""
    # 1. Valid image
    valid_path = tmp_path / "valid.png"
    img = Image.new("RGB", (64, 64), (255, 255, 255))
    img.save(valid_path)

    # 2. Corrupted file (valid name but corrupted data)
    corrupted_path = tmp_path / "corrupt.png"
    corrupted_path.write_bytes(b"NOT_A_VALID_IMAGE_DATA")

    # Manually create ImageItem for corrupted file to test worker robustness
    valid_item = ImageItem(
        path=valid_path,
        filename=valid_path.name,
        width=64,
        height=64,
        file_size_bytes=valid_path.stat().st_size,
        image_format="PNG",
    )
    corrupted_item = ImageItem(
        path=corrupted_path,
        filename=corrupted_path.name,
        width=64,
        height=64,
        file_size_bytes=corrupted_path.stat().st_size,
        image_format="PNG",
    )

    items = [(0, corrupted_item), (1, valid_item)]

    worker = BatchWorker(
        items=items,
        scale_factor=2,
        output_format="PNG",
        output_dir=temp_output_dir,
        tile_size=64,
    )

    failed_signals = []
    completed_signals = []
    finished_signals = []

    worker.item_failed.connect(lambda idx, err: failed_signals.append((idx, err)))
    worker.item_completed.connect(lambda idx, paths: completed_signals.append((idx, paths)))
    worker.batch_finished.connect(
        lambda tot, comp, fail: finished_signals.append((tot, comp, fail))
    )

    with qtbot.waitSignal(worker.batch_finished, timeout=30000):
        worker.start()

    # The corrupted item failed
    assert len(failed_signals) == 1
    assert failed_signals[0][0] == 0
    assert corrupted_item.status == "Failed"

    # But the valid item completed!
    assert len(completed_signals) == 1
    assert completed_signals[0][0] == 1
    assert valid_item.status == "Completed"

    assert finished_signals[0] == (2, 1, 1)


def test_batch_worker_cancellation(
    qtbot, sample_test_images: Tuple[Path, Path], temp_output_dir: Path
):
    """Tests that user cancellation cleanly stops the worker."""
    img1_path, img2_path = sample_test_images

    qm = QueueManager()
    qm.add_file(img1_path)
    qm.add_file(img2_path)
    items = qm.get_pending_items()

    worker = BatchWorker(
        items=items,
        scale_factor=2,
        output_format="PNG",
        output_dir=temp_output_dir,
        tile_size=64,
    )

    cancelled_called = []
    worker.cancelled.connect(lambda: cancelled_called.append(True))

    # Cancel immediately before or right as it starts
    worker.cancel()

    with qtbot.waitSignal(worker.batch_finished, timeout=10000):
        worker.start()

    assert len(cancelled_called) == 1
    assert worker.is_cancelled()
