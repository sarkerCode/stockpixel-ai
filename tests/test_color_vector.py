"""Tests for full-color vector tracing, export, dialog, and batch workflow."""

from pathlib import Path
import pytest
from PIL import Image, ImageDraw

from stockpixel.core.queue_manager import ImageItem
from stockpixel.ui.color_vector_dialog import ColorVectorDialog
from stockpixel.vector.color_vectorizer import ColorVectorExporter, trace_color


@pytest.fixture
def color_image() -> Image.Image:
    """A flat-color illustration with a white background."""
    img = Image.new("RGB", (120, 120), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.ellipse([10, 10, 60, 60], fill=(220, 30, 40))
    draw.rectangle([70, 70, 110, 110], fill=(40, 80, 200))
    return img


def test_trace_color_layers(color_image: Image.Image):
    """Each flat color becomes its own vector layer with genuine Beziers."""
    result = trace_color(color_image, max_colors=4)
    assert result.color_count >= 3
    assert result.width == 120 and result.height == 120
    assert any(layer.color == (220, 30, 40) for layer in result.layers)
    assert any(layer.color == (40, 80, 200) for layer in result.layers)
    assert all(layer.path_d for layer in result.layers)
    assert 'fill="#DC1E28"' in result.svg_data


def test_color_eps_is_true_vector(color_image: Image.Image, tmp_path: Path):
    """Color EPS contains PostScript fills and no embedded raster data."""
    result = trace_color(color_image, max_colors=4)
    target = ColorVectorExporter.export_eps(result, tmp_path / "art.eps")
    content = target.read_text(encoding="ascii")

    assert "%!PS-Adobe-3.0 EPSF-3.0" in content
    assert "%%BoundingBox: 0 0 120 120" in content
    assert "setrgbcolor" in content
    assert "eofill" in content
    assert "colorimage" not in content
    assert "DCTDecode" not in content
    assert "base64" not in content


def test_color_svg_export(color_image: Image.Image, tmp_path: Path):
    result = trace_color(color_image, max_colors=4)
    target = ColorVectorExporter.export_svg(result, tmp_path / "art.svg")
    text = target.read_text(encoding="utf-8")
    assert "<svg" in text and "</svg>" in text
    assert text.count("<path") == result.color_count


def test_color_vector_dialog(qapp, color_image: Image.Image, tmp_path: Path):
    """Dialog traces asynchronously and enables color EPS/SVG export."""
    image_path = tmp_path / "color.png"
    color_image.save(image_path)
    item = ImageItem(
        path=image_path,
        filename=image_path.name,
        width=120,
        height=120,
        file_size_bytes=image_path.stat().st_size,
        image_format="PNG",
    )
    dialog = ColorVectorDialog(item)

    for _ in range(4):
        worker = dialog._worker
        if worker and worker.isRunning():
            worker.wait(15000)
        qapp.processEvents()
        if dialog.result is not None:
            break

    assert dialog.result is not None
    assert dialog.btn_eps.isEnabled()
    assert dialog.btn_svg.isEnabled()
    dialog._stop_worker()
