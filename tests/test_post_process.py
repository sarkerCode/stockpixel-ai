"""Unit tests for line art, silhouette, and illustration post-processing algorithms."""

import numpy as np
import pytest
from PIL import Image, ImageDraw

from stockpixel.engine.post_process import (
    apply_mode_post_processing,
    detect_background_polarity,
    optimize_illustration,
    optimize_line_art,
    optimize_silhouette,
)


@pytest.fixture
def sample_silhouette_black_on_white() -> Image.Image:
    """Creates a black silhouette circle on an off-white hazy background."""
    img = Image.new("RGB", (100, 100), (248, 248, 248))  # Off-white haze
    draw = ImageDraw.Draw(img)
    # Circle with interior value ~20 (near black)
    draw.ellipse([25, 25, 75, 75], fill=(20, 20, 20))
    return img


@pytest.fixture
def sample_silhouette_white_on_black() -> Image.Image:
    """Creates a white silhouette circle on a near-black background."""
    img = Image.new("RGB", (100, 100), (8, 8, 8))
    draw = ImageDraw.Draw(img)
    draw.ellipse([25, 25, 75, 75], fill=(235, 235, 235))
    return img


def test_detect_background_polarity(
    sample_silhouette_black_on_white: Image.Image,
    sample_silhouette_white_on_black: Image.Image,
):
    """Tests correct detection of light vs dark background polarity."""
    arr_light = np.array(sample_silhouette_black_on_white)
    assert detect_background_polarity(arr_light) is True

    arr_dark = np.array(sample_silhouette_white_on_black)
    assert detect_background_polarity(arr_dark) is False


def test_optimize_silhouette_black_on_white(sample_silhouette_black_on_white: Image.Image):
    """Tests silhouette optimization: background clamped to 255, interior deepened to 0."""
    result = optimize_silhouette(sample_silhouette_black_on_white, clean_background=True)
    res_arr = np.array(result)

    # 1. Background (corner) must be pure white 255
    assert (res_arr[0, 0] == [255, 255, 255]).all()
    assert (res_arr[99, 99] == [255, 255, 255]).all()

    # 2. Interior of the circle (center 50, 50) must be pure solid black 0
    assert (res_arr[50, 50] == [0, 0, 0]).all()


def test_optimize_silhouette_white_on_black(sample_silhouette_white_on_black: Image.Image):
    """Tests white silhouette on dark background: background clamped to 0, interior to 255."""
    result = optimize_silhouette(sample_silhouette_white_on_black, clean_background=True)
    res_arr = np.array(result)

    # 1. Background (corner) must be pure black 0
    assert (res_arr[0, 0] == [0, 0, 0]).all()

    # 2. Interior of circle (center 50, 50) must be pure white 255
    assert (res_arr[50, 50] == [255, 255, 255]).all()


def test_optimize_silhouette_rgba():
    """Tests that silhouette optimization preserves RGBA transparency channel."""
    rgba = Image.new("RGBA", (80, 80), (250, 250, 250, 255))
    draw = ImageDraw.Draw(rgba)
    draw.rectangle([20, 20, 60, 60], fill=(15, 15, 15, 255))
    # Outer transparent band
    draw.rectangle([0, 0, 10, 10], fill=(0, 0, 0, 0))

    result = optimize_silhouette(rgba, clean_background=True)
    assert result.mode == "RGBA"

    arr = np.array(result)
    # Check transparent pixel preserved alpha
    assert arr[5, 5, 3] == 0

    # Check solid silhouette interior is pure black
    assert (arr[40, 40, :3] == [0, 0, 0]).all()
    assert arr[40, 40, 3] == 255


def test_optimize_line_art():
    """Tests line art stroke deepening and background cleaning."""
    img = Image.new("RGB", (60, 60), (247, 247, 247))
    draw = ImageDraw.Draw(img)
    # Dark gray line
    draw.line([(10, 10), (50, 50)], fill=(35, 35, 35), width=2)

    result = optimize_line_art(img, clean_background=True)
    arr = np.array(result)

    # Background is pure 255
    assert (arr[0, 0] == [255, 255, 255]).all()

    # Line stroke is pure 0
    assert (arr[30, 30] == [0, 0, 0]).all()


def test_optimize_illustration_conservative():
    """Tests that illustration mode protects delicate midtones and hatched lines."""
    img = Image.new("RGB", (60, 60), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    # Midtone hatching stroke (value 70)
    draw.line([(10, 10), (50, 50)], fill=(70, 70, 70), width=1)

    result = optimize_illustration(img)
    arr = np.array(result)

    # Value 70 should NOT be crushed to 0 in illustration mode (dark_threshold is 25)
    assert arr[30, 30, 0] == 70


def test_color_vector_preserves_flat_colors():
    """Color Vector mode cleans the background without touching saturated fills."""
    img = Image.new("RGB", (60, 60), (250, 250, 250))
    ImageDraw.Draw(img).rectangle([10, 10, 50, 50], fill=(220, 30, 40))

    result = apply_mode_post_processing(img, mode="Color Vector")
    arr = np.array(result)

    assert (arr[0, 0] == [255, 255, 255]).all()
    assert (arr[30, 30] == [220, 30, 40]).all()


def test_one_line_art_preserves_fine_strokes():
    """One Line Art mode must not crush thin anti-aliased AI-generated strokes."""
    img = Image.new("RGB", (60, 60), (248, 248, 248))
    ImageDraw.Draw(img).line([(10, 10), (50, 50)], fill=(70, 70, 70), width=1)

    result = apply_mode_post_processing(img, mode="One Line Art")
    arr = np.array(result)

    assert (arr[0, 0] == [255, 255, 255]).all()
    assert arr[30, 30, 0] == 70  # stroke kept, unlike Line Art mode which deepens it


def test_apply_mode_post_processing_dispatcher():
    """Tests dispatcher applies the correct profile for all 3 categories."""
    img = Image.new("RGB", (40, 40), (248, 248, 248))
    draw = ImageDraw.Draw(img)
    draw.rectangle([10, 10, 30, 30], fill=(20, 20, 20))

    res_sil = apply_mode_post_processing(img, mode="Silhouette")
    assert (np.array(res_sil)[0, 0] == [255, 255, 255]).all()

    res_line = apply_mode_post_processing(img, mode="Line Art")
    assert (np.array(res_line)[0, 0] == [255, 255, 255]).all()

    res_illus = apply_mode_post_processing(img, mode="Illustration")
    assert res_illus.size == (40, 40)


def test_post_process_chunking_is_identical(monkeypatch):
    """Row-banded processing must produce output identical to whole-image."""
    import stockpixel.engine.post_process as pp

    rng = np.random.default_rng(7)
    arr = rng.integers(0, 256, size=(200, 150, 3), dtype=np.uint8)
    img = Image.fromarray(arr, mode="RGB")

    for mode in ("Silhouette", "Line Art", "Color Vector", "Illustration"):
        monkeypatch.setattr(pp, "_CHUNK_PIXEL_THRESHOLD", 10**18)
        whole = np.asarray(pp.apply_mode_post_processing(img, mode=mode))

        monkeypatch.setattr(pp, "_CHUNK_PIXEL_THRESHOLD", 100)
        monkeypatch.setattr(pp, "_ROW_CHUNK", 64)
        banded = np.asarray(pp.apply_mode_post_processing(img, mode=mode))

        np.testing.assert_array_equal(banded, whole)
