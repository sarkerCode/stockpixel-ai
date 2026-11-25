"""Tests for QueueManager, image validation, and deduplication."""

import pytest
from pathlib import Path
from PIL import Image

from stockpixel.core.queue_manager import QueueManager, ImageItem


@pytest.fixture
def sample_images(tmp_path: Path):
    """Generates small temporary test images in various formats."""
    # 1. Valid JPG line art
    jpg_path = tmp_path / "test_lineart.jpg"
    img_jpg = Image.new("RGB", (200, 150), color="white")
    img_jpg.save(jpg_path, format="JPEG")

    # 2. Valid PNG line art
    png_path = tmp_path / "test_drawing.png"
    img_png = Image.new("RGBA", (300, 250), color=(255, 255, 255, 255))
    img_png.save(png_path, format="PNG")

    # 3. Invalid non-image text file
    txt_path = tmp_path / "not_an_image.txt"
    txt_path.write_text("Hello World")

    # 4. Zero-byte empty file
    empty_jpg = tmp_path / "corrupted.jpg"
    empty_jpg.touch()

    return {
        "jpg": jpg_path,
        "png": png_path,
        "txt": txt_path,
        "empty": empty_jpg,
        "dir": tmp_path,
    }


def test_add_valid_images(sample_images):
    """Verifies valid JPG and PNG files are added with accurate metadata."""
    qm = QueueManager()

    success, item, reason = qm.add_file(sample_images["jpg"])
    assert success is True
    assert item is not None
    assert item.filename == "test_lineart.jpg"
    assert item.width == 200
    assert item.height == 150
    assert item.image_format == "JPEG"
    assert item.dimensions_str == "200 × 150"
    assert len(qm) == 1

    success_png, item_png, _ = qm.add_file(sample_images["png"])
    assert success_png is True
    assert item_png.width == 300
    assert len(qm) == 2


def test_deduplication(sample_images):
    """Verifies that duplicate file additions are rejected."""
    qm = QueueManager()

    success1, _, _ = qm.add_file(sample_images["jpg"])
    assert success1 is True

    # Try adding the exact same file again
    success2, item2, reason2 = qm.add_file(sample_images["jpg"])
    assert success2 is False
    assert item2 is None
    assert "already in the queue" in reason2
    assert len(qm) == 1


def test_reject_unsupported_extension(sample_images):
    """Verifies unsupported extensions (.txt) are rejected."""
    qm = QueueManager()
    success, item, reason = qm.add_file(sample_images["txt"])
    assert success is False
    assert item is None
    assert "Unsupported format" in reason
    assert len(qm) == 0


def test_reject_corrupt_or_empty_image(sample_images):
    """Verifies zero-byte or corrupt files are rejected gracefully."""
    qm = QueueManager()
    success, item, reason = qm.add_file(sample_images["empty"])
    assert success is False
    assert item is None
    assert "empty" in reason.lower() or "unreadable" in reason.lower()
    assert len(qm) == 0


def test_upscaled_output_can_be_requeued(tmp_path: Path):
    """Upscaled images must be addable to the queue (e.g. for background removal)."""
    qm = QueueManager()
    out = tmp_path / "flower_upscaled.png"
    Image.new("RGB", (20, 20), "white").save(out)

    success, item, reason = qm.add_file(out)
    assert success is True
    assert item is not None
    assert item.filename == "flower_upscaled.png"
    assert len(qm) == 1


def test_add_directory(sample_images):
    """Verifies directory scanning adds supported files and ignores unsupported ones."""
    qm = QueueManager()
    added, failed = qm.add_directory(sample_images["dir"])

    assert len(added) == 2  # jpg and png
    filenames = [item.filename for item in added]
    assert "test_lineart.jpg" in filenames
    assert "test_drawing.png" in filenames


def test_remove_items(sample_images):
    """Verifies item removal and index management."""
    qm = QueueManager()
    qm.add_file(sample_images["jpg"])
    qm.add_file(sample_images["png"])
    assert len(qm) == 2

    removed = qm.remove_indices([0])
    assert len(removed) == 1
    assert removed[0].filename == "test_lineart.jpg"
    assert len(qm) == 1
    assert qm.items[0].filename == "test_drawing.png"

    # Verify that the removed file can now be re-added without duplicate error
    success, _, _ = qm.add_file(sample_images["jpg"])
    assert success is True
    assert len(qm) == 2


def test_clear_queue(sample_images):
    """Verifies queue clearing resets list and deduplication lookup."""
    qm = QueueManager()
    qm.add_file(sample_images["jpg"])
    qm.add_file(sample_images["png"])
    assert len(qm) == 2

    qm.clear()
    assert len(qm) == 0
    assert len(qm.items) == 0
