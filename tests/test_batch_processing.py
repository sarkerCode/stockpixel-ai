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
    assert worker.wait(5000)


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
    assert worker.wait(5000)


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
    assert worker.wait(5000)


def _make_item(tmp_path: Path, name: str, size, image_format: str) -> ImageItem:
    return ImageItem(
        path=tmp_path / name,
        filename=name,
        width=size[0],
        height=size[1],
        file_size_bytes=1000,
        image_format=image_format,
    )


def test_resolve_same_format_and_5x_naming(temp_output_dir: Path):
    """Same-format presets resolve by actual format and use _upscaled_5x."""
    from stockpixel.config import (
        MICROSTOCK_MAX_PNG_MB,
        OUTPUT_PRESET_JPG_TO_JPG_5X,
        OUTPUT_PRESET_PNG_TO_PNG_5X,
    )
    from stockpixel.core.exporter import resolve_same_format

    assert MICROSTOCK_MAX_PNG_MB == 45.0
    assert resolve_same_format(Path("a.jpg"), OUTPUT_PRESET_JPG_TO_JPG_5X) == "JPG"
    assert resolve_same_format(Path("a.jpeg"), OUTPUT_PRESET_JPG_TO_JPG_5X, "JPEG") == "JPG"
    assert resolve_same_format(Path("a.png"), OUTPUT_PRESET_PNG_TO_PNG_5X) == "PNG"

    # Actual decoded format wins over a misleading extension.
    assert resolve_same_format(Path("a.jpg"), OUTPUT_PRESET_PNG_TO_PNG_5X, "PNG") == "PNG"

    with pytest.raises(ValueError):
        resolve_same_format(Path("a.png"), OUTPUT_PRESET_JPG_TO_JPG_5X)
    with pytest.raises(ValueError):
        resolve_same_format(Path("a.jpg"), OUTPUT_PRESET_PNG_TO_PNG_5X)

    img = Image.new("RGB", (40, 40), (255, 255, 255))
    jpg_paths = ImageExporter.export_image(
        image=img,
        original_path=Path("art.jpg"),
        output_dir=temp_output_dir,
        output_format=OUTPUT_PRESET_JPG_TO_JPG_5X,
        metadata={"format": "JPEG"},
    )
    assert jpg_paths[0].name == "art_upscaled_5x.jpg"

    png_paths = ImageExporter.export_image(
        image=img,
        original_path=Path("art.png"),
        output_dir=temp_output_dir,
        output_format=OUTPUT_PRESET_PNG_TO_PNG_5X,
        metadata={"format": "PNG"},
    )
    assert png_paths[0].name == "art_upscaled_5x.png"

    with pytest.raises(ValueError):
        ImageExporter.export_image(
            image=img,
            original_path=Path("art.png"),
            output_dir=temp_output_dir,
            output_format=OUTPUT_PRESET_JPG_TO_JPG_5X,
            metadata={"format": "PNG"},
        )


def test_preflight_gate(tmp_path: Path):
    """evaluate_preflight hard-rejects oversize/mismatch, flags below-minimum."""
    from stockpixel.config import OUTPUT_PRESET_PNG_TO_PNG_5X
    from stockpixel.core.preflight import evaluate_preflight

    ok = _make_item(tmp_path, "ok.png", (1000, 1000), "PNG")  # 5x -> 25 MP
    small = _make_item(tmp_path, "small.png", (300, 300), "PNG")  # 5x -> 2.25 MP
    huge = _make_item(tmp_path, "huge.png", (3000, 3000), "PNG")  # 2x -> 36 MP (capped)
    wrong_kind = _make_item(tmp_path, "photo.jpg", (1000, 1000), "JPEG")

    items = [(0, ok), (1, small), (2, huge), (3, wrong_kind)]

    eligible, issues = evaluate_preflight(items, 5, OUTPUT_PRESET_PNG_TO_PNG_5X)
    assert [i.filename for _, i in eligible] == ["ok.png", "huge.png"]
    kinds = {issue.item.filename: issue.kind for issue in issues}
    assert kinds == {
        "small.png": "warning",
        "huge.png": "info",
        "photo.jpg": "hard",
    }
    huge_issue = next(i for i in issues if i.item.filename == "huge.png")
    assert huge_issue.neural_factor == 2
    # Desired scale min(5, sqrt(70/9), 10000/3000) = 2.79 -> target ~8366px.
    assert 8000 < huge_issue.output_width <= 8400
    assert huge_issue.megapixels <= 70.0

    eligible2, _ = evaluate_preflight(
        items, 5, OUTPUT_PRESET_PNG_TO_PNG_5X, allow_below_min_mp=True
    )
    assert [i.filename for _, i in eligible2] == ["ok.png", "small.png", "huge.png"]


def test_plan_stock_output_factor_choice():
    """plan_stock_output picks 5/4/2 within 70 MP and 10000px edge."""
    from stockpixel.core.preflight import plan_stock_output

    p = plan_stock_output(1376, 768)  # Flow 16:9 image
    assert (p.neural_factor, p.target_width, p.target_height) == (5, 6880, 3840)
    assert not p.needs_resize

    p = plan_stock_output(2752, 1536)  # desired 3.63 (edge cap) -> 4x neural + resize
    assert p.neural_factor == 4
    assert p.needs_resize and not p.preshrink_input
    assert 9900 <= p.target_width <= 10000
    assert p.megapixels <= 70.0

    p = plan_stock_output(2200, 1238)  # desired 4.55 -> 5x neural + resize to edge
    assert p.neural_factor == 5
    assert p.needs_resize
    assert p.target_width <= 10000 and p.megapixels <= 70.0

    p = plan_stock_output(6000, 4000)  # desired 1.67 < 2 -> preshrink + 2x neural
    assert p.neural_factor == 2
    assert p.needs_resize and p.preshrink_input
    assert p.target_width <= 10000 and p.megapixels <= 70.0


def test_exporter_adobe_standard_metadata(temp_output_dir: Path):
    """Preset exports embed sRGB + 300 DPI and strip EXIF (JPG)."""
    from stockpixel.config import OUTPUT_PRESET_JPG_TO_JPG_5X, OUTPUT_PRESET_PNG_TO_PNG_5X
    from stockpixel.engine.image_utils import srgb_profile_bytes

    srgb = srgb_profile_bytes()
    img = Image.new("RGB", (48, 48), (200, 100, 50))

    jpg_path = ImageExporter.export_image(
        image=img,
        original_path=Path("art.jpg"),
        output_dir=temp_output_dir,
        output_format=OUTPUT_PRESET_JPG_TO_JPG_5X,
        metadata={"format": "JPEG", "icc_profile": srgb, "exif": b"Exif\x00\x00fake"},
    )[0]
    with Image.open(jpg_path) as saved:
        assert saved.format == "JPEG"
        assert saved.size == (48, 48)
        assert saved.info.get("dpi") == (300, 300)
        assert saved.info.get("icc_profile")
        assert not dict(saved.getexif())

    rgba = Image.new("RGBA", (48, 48), (10, 20, 30, 128))
    png_path = ImageExporter.export_image(
        image=rgba,
        original_path=Path("art.png"),
        output_dir=temp_output_dir,
        output_format=OUTPUT_PRESET_PNG_TO_PNG_5X,
        metadata={"format": "PNG", "icc_profile": srgb},
    )[0]
    with Image.open(png_path) as saved:
        assert saved.format == "PNG"
        assert saved.mode == "RGBA"
        # PNG stores DPI as pixels-per-metre, so it round-trips as ~300.
        assert tuple(round(v) for v in saved.info.get("dpi")) == (300, 300)
        assert saved.info.get("icc_profile")


def test_exporter_jpg_quality_ladder_fits_limit(temp_output_dir: Path, monkeypatch):
    """Oversized preset JPG is re-encoded down the quality ladder to fit."""
    import io as _io

    import stockpixel.core.exporter as exporter_mod
    from stockpixel.config import OUTPUT_PRESET_JPG_TO_JPG_5X

    rng = np.random.default_rng(5)
    noise = Image.fromarray(
        rng.integers(0, 256, size=(600, 600, 3), dtype=np.uint8), mode="RGB"
    )
    buf = _io.BytesIO()
    noise.save(buf, format="JPEG", quality=95, subsampling=0, optimize=False)
    q95_mb = len(buf.getvalue()) / (1024 * 1024)

    monkeypatch.setattr(exporter_mod, "STOCK_MAX_MB", q95_mb * 0.85)
    paths = ImageExporter.export_image(
        image=noise,
        original_path=Path("noise.jpg"),
        output_dir=temp_output_dir,
        output_format=OUTPUT_PRESET_JPG_TO_JPG_5X,
        metadata={"format": "JPEG"},
    )
    assert paths[0].exists()
    assert paths[0].stat().st_size <= q95_mb * 0.85 * 1024 * 1024


def test_exporter_jpg_over_limit_at_floor_fails(temp_output_dir: Path, monkeypatch):
    """JPG still > limit at q85 -> ValueError and no file left behind."""
    import stockpixel.core.exporter as exporter_mod
    from stockpixel.config import OUTPUT_PRESET_JPG_TO_JPG_5X

    monkeypatch.setattr(exporter_mod, "STOCK_MAX_MB", 0.001)  # ~1 KB, impossible
    with pytest.raises(ValueError, match="exceeds"):
        ImageExporter.export_image(
            image=Image.new("RGB", (200, 200), (120, 80, 200)),
            original_path=Path("art.jpg"),
            output_dir=temp_output_dir,
            output_format=OUTPUT_PRESET_JPG_TO_JPG_5X,
            metadata={"format": "JPEG"},
        )
    assert not list(temp_output_dir.glob("*.jpg"))


def test_exporter_png_over_limit_kept_with_warning(temp_output_dir: Path, monkeypatch):
    """Oversized preset PNG is kept (Dreamstime-valid) instead of failing."""
    import stockpixel.core.exporter as exporter_mod
    from stockpixel.config import OUTPUT_PRESET_PNG_TO_PNG_5X

    monkeypatch.setattr(exporter_mod, "STOCK_MAX_MB", 0.0001)  # impossibly small
    paths = ImageExporter.export_image(
        image=Image.new("RGBA", (64, 64), (10, 20, 30, 128)),
        original_path=Path("art.png"),
        output_dir=temp_output_dir,
        output_format=OUTPUT_PRESET_PNG_TO_PNG_5X,
        metadata={"format": "PNG"},
    )
    assert paths[0].exists()
    assert paths[0].suffix == ".png"


def test_batch_worker_png_adobe_preset(qtbot, tmp_path: Path, temp_output_dir: Path):
    """Worker runs the PNG_Adobe preset end-to-end with _upscaled_5x naming."""
    from stockpixel.config import OUTPUT_PRESET_PNG_TO_PNG_5X, PRESET_PNG_PASS_MODELS

    src = tmp_path / "tiny.png"
    Image.new("RGBA", (64, 64), (255, 255, 255, 255)).save(src)

    qm = QueueManager()
    assert qm.add_file(src)[0]
    pending = qm.get_pending_items()

    worker = BatchWorker(
        items=pending,
        scale_factor=5,
        output_format=OUTPUT_PRESET_PNG_TO_PNG_5X,
        output_dir=temp_output_dir,
        pass_models=PRESET_PNG_PASS_MODELS,
        allow_below_min_mp=True,  # 64px at 5x is below 4 MP; user-confirmed path
        tile_size=64,
        tile_overlap=8,
    )
    finished = []
    worker.batch_finished.connect(lambda t, c, f: finished.append((t, c, f)))

    with qtbot.waitSignal(worker.batch_finished, timeout=60000):
        worker.start()
    assert worker.wait(5000)

    assert finished == [(1, 1, 0)]
    item = pending[0][1]
    assert item.status == "Completed"
    assert item.output_paths[0].name == "tiny_upscaled_5x.png"
    with Image.open(item.output_paths[0]) as saved:
        assert saved.size == (320, 320)
        assert saved.format == "PNG"

def test_batch_worker_model_load_failure_emits_finished_once(qtbot, tmp_path, monkeypatch):
    """Model-load failure emits batch_finished exactly once (finally block)."""
    import stockpixel.core.worker as worker_mod

    def _boom(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(worker_mod, "Waifu2xUpscaler", _boom)
    src = tmp_path / "x.png"
    Image.new("RGB", (16, 16), (255, 255, 255)).save(src)
    item = ImageItem(
        path=src, filename="x.png", width=16, height=16,
        file_size_bytes=100, image_format="PNG",
    )
    worker = BatchWorker(items=[(0, item)], model_name="scale2x")
    finished = []
    worker.batch_finished.connect(lambda t, c, f: finished.append((t, c, f)))
    with qtbot.waitSignal(worker.batch_finished, timeout=10000):
        worker.start()
    worker.wait(5000)
    assert finished == [(1, 0, 1)]


def test_logger_has_file_handler():
    """Packaged (windowed) app must persist logs to a rotating file."""
    import logging
    import logging.handlers

    from stockpixel.utils.logger import logger

    assert any(
        isinstance(h, logging.handlers.RotatingFileHandler) for h in logger.handlers
    )

def test_batch_worker_oversize_png_warning(qtbot, tmp_path, temp_output_dir, monkeypatch):
    """Oversized preset PNG completes with a warning, file kept."""
    import stockpixel.core.worker as worker_mod
    from stockpixel.config import OUTPUT_PRESET_PNG_TO_PNG_5X, PRESET_PNG_PASS_MODELS

    monkeypatch.setattr(worker_mod, "STOCK_MAX_MB", 0.0001)
    src = tmp_path / "tiny.png"
    Image.new("RGBA", (64, 64), (255, 255, 255, 255)).save(src)
    qm = QueueManager()
    assert qm.add_file(src)[0]
    pending = qm.get_pending_items()
    worker = BatchWorker(
        items=pending,
        scale_factor=5,
        output_format=OUTPUT_PRESET_PNG_TO_PNG_5X,
        output_dir=temp_output_dir,
        pass_models=PRESET_PNG_PASS_MODELS,
        allow_below_min_mp=True,
        tile_size=64,
        tile_overlap=8,
    )
    with qtbot.waitSignal(worker.batch_finished, timeout=60000):
        worker.start()
    assert worker.wait(5000)
    item = pending[0][1]
    assert item.status == "Completed"
    assert item.output_paths[0].exists()
    assert len(item.output_warnings) == 1
    assert "exceeds" in item.output_warnings[0] and "MB" in item.output_warnings[0]

def test_mode_preset_precedence():
    """Worker model resolution: explicit > mode default (denoise map)."""
    from stockpixel.core.worker import BatchWorker as _BW

    w_clean = _BW(items=[], mode="Illustration")
    assert w_clean.model_name == "scale2x"
    w_sil = _BW(items=[], mode="Silhouette")
    assert w_sil.model_name == "noise1_scale2x"
    w_explicit = _BW(items=[], mode="Silhouette", model_name="scale2x")
    assert w_explicit.model_name == "scale2x"
