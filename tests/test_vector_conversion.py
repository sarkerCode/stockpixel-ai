"""Automated unit and integration tests for True Vector EPS Converter (Phase 06)."""

from pathlib import Path
import numpy as np
import pytest
from PIL import Image, ImageDraw

from stockpixel.core.queue_manager import ImageItem
from stockpixel.ui.vector_dialog import VectorDialog
from stockpixel.vector.binarizer import prepare_binary_bitmap
from stockpixel.vector.eps_exporter import EpsExporter
from stockpixel.vector.potrace_wrapper import PotraceTracer, VectorTraceResult


@pytest.fixture
def circle_image(tmp_path: Path) -> Image.Image:
    """Creates a 100x100 white image with a solid black circle in the center."""
    img = Image.new("RGB", (100, 100), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.ellipse([20, 20, 80, 80], fill=(0, 0, 0))
    return img


@pytest.fixture
def donut_image(tmp_path: Path) -> Image.Image:
    """Creates a 100x100 black donut shape with an enclosed white hole."""
    img = Image.new("RGB", (100, 100), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.ellipse([20, 20, 80, 80], fill=(0, 0, 0))
    draw.ellipse([40, 40, 60, 60], fill=(255, 255, 255))
    return img


@pytest.fixture
def transparent_shape_image(tmp_path: Path) -> Image.Image:
    """Creates an RGBA image with transparent background and black square."""
    img = Image.new("RGBA", (100, 100), (255, 255, 255, 0))
    draw = ImageDraw.Draw(img)
    draw.rectangle([25, 25, 75, 75], fill=(0, 0, 0, 255))
    return img


def test_binarizer_thresholding(circle_image: Image.Image):
    """Verifies grayscale binarization and threshold calculation."""
    mask, preview, thresh = prepare_binary_bitmap(circle_image, threshold=128)
    assert mask.shape == (100, 100)
    assert thresh == 128
    assert preview.mode == "1"

    # Center is foreground (True)
    assert mask[50, 50] is np.True_ or mask[50, 50] == True
    # Corner is background (False)
    assert mask[0, 0] is np.False_ or mask[0, 0] == False


def test_binarizer_otsu_auto_threshold(circle_image: Image.Image):
    """Verifies Otsu's method calculates an automatic binarization cutoff."""
    mask, preview, otsu_thresh = prepare_binary_bitmap(circle_image, use_otsu=True)
    assert 50 < otsu_thresh < 200
    assert mask[50, 50] == True
    assert mask[0, 0] == False


def test_binarizer_rgba_transparency(transparent_shape_image: Image.Image):
    """Verifies transparent areas (alpha=0) are treated as background."""
    mask, preview, thresh = prepare_binary_bitmap(transparent_shape_image, threshold=128)
    # Transparent corner is background
    assert mask[5, 5] == False
    # Center square is foreground
    assert mask[50, 50] == True


def test_potrace_tracer_circle(circle_image: Image.Image):
    """Verifies PotraceTracer generates valid Bezier curves and SVG data for a circle."""
    result = PotraceTracer.trace(circle_image, threshold=128)
    assert isinstance(result, VectorTraceResult)
    assert result.width == 100
    assert result.height == 100
    assert result.curve_count >= 1
    assert result.segment_count > 0

    # Verify SVG structure
    assert result.svg_data.startswith("<?xml")
    assert 'viewBox="0 0 100 100"' in result.svg_data
    assert 'fill-rule="evenodd"' in result.svg_data
    assert "M " in result.path_d
    assert "C " in result.path_d


def test_potrace_tracer_donut_holes(donut_image: Image.Image):
    """Verifies Potrace traces both the outer boundary and inner enclosed hole."""
    result = PotraceTracer.trace(donut_image, threshold=128)
    # A donut has at least 2 distinct curves (outer contour + inner hole)
    assert result.curve_count >= 2
    assert "M " in result.path_d


def test_eps_exporter_true_vector(circle_image: Image.Image, tmp_path: Path):
    """Verifies exported EPS contains genuine PostScript vector operators and NO raster."""
    result = PotraceTracer.trace(circle_image, threshold=128)
    out_eps = tmp_path / "test_artwork.eps"

    saved_path = EpsExporter.export_eps(result, out_eps, title="Test Circle")
    assert saved_path.exists()

    content = saved_path.read_text(encoding="ascii")

    # 1. Standard PostScript / EPS Header
    assert "%!PS-Adobe-3.0 EPSF-3.0" in content
    assert "%%BoundingBox: 0 0 100 100" in content
    assert "%%LanguageLevel: 2" in content

    # 2. Mathematical Vector Operators
    assert "moveto" in content or " /m " in content
    assert "curveto" in content or " /c " in content
    assert "closepath" in content or " /h " in content
    assert "eofill" in content

    # 3. CRITICAL CHECK: Must NOT contain embedded raster image data
    assert "colorimage" not in content
    assert "DCTDecode" not in content
    assert "base64" not in content
    assert "image\n" not in content


def test_svg_exporter(circle_image: Image.Image, tmp_path: Path):
    """Verifies SVG export creates a valid standalone file on disk."""
    result = PotraceTracer.trace(circle_image, threshold=128)
    out_svg = tmp_path / "test_artwork.svg"

    saved_path = EpsExporter.export_svg(result, out_svg)
    assert saved_path.exists()
    svg_text = saved_path.read_text(encoding="utf-8")
    assert "<svg" in svg_text
    assert "</svg>" in svg_text


def test_vector_dialog_initialization(qapp, circle_image: Image.Image, tmp_path: Path):
    """Verifies VectorDialog initializes with controls, statistics, and live preview."""
    img_path = tmp_path / "test_vector.png"
    circle_image.save(img_path)

    item = ImageItem(
        path=img_path,
        filename=img_path.name,
        width=100,
        height=100,
        file_size_bytes=img_path.stat().st_size,
        image_format="PNG",
    )

    dialog = VectorDialog(item)
    assert dialog.slider_thresh.value() == 128
    assert dialog.btn_export_eps.isEnabled()
    assert dialog.btn_export_svg.isEnabled()
    assert dialog.trace_result is not None
    assert dialog.trace_result.curve_count >= 1
    assert "Paths (Contours):" in dialog.lbl_stats.text()


def test_vector_dialog_slider_updates(qapp, circle_image: Image.Image, tmp_path: Path):
    """Verifies slider adjustments trigger debounced async trace worker cleanly."""
    img_path = tmp_path / "test_vector2.png"
    circle_image.save(img_path)

    item = ImageItem(
        path=img_path,
        filename=img_path.name,
        width=100,
        height=100,
        file_size_bytes=img_path.stat().st_size,
        image_format="PNG",
    )

    dialog = VectorDialog(item)
    dialog.slider_thresh.setValue(140)
    assert dialog.lbl_thresh_val.text() == "140"
    assert dialog._debounce_timer.isActive()

    # Trigger debounce timer and wait for worker
    dialog._debounce_timer.timeout.emit()
    if dialog._trace_worker and dialog._trace_worker.isRunning():
        dialog._trace_worker.wait(3000)
    qapp.processEvents()

    assert dialog.trace_result is not None
    assert dialog.btn_export_eps.isEnabled()

