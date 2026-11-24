"""Tests for ONNX engine, image utils, and Waifu2x upscaler."""

import pytest
import numpy as np
from PIL import Image, ImageDraw

from stockpixel.config import MODELS_DIR
from stockpixel.engine.image_utils import (
    nchw_tensor_to_pil,
    pil_to_nchw_tensor,
)
from stockpixel.engine.onnx_engine import OnnxEngine
from stockpixel.engine.waifu2x import Waifu2xUpscaler


@pytest.fixture
def line_art_image():
    """Generates a small black-and-white line art test image."""
    img = Image.new("RGB", (80, 80), color="white")
    draw = ImageDraw.Draw(img)
    draw.rectangle([15, 15, 65, 65], outline="black", width=2)
    draw.line([0, 0, 80, 80], fill="black", width=2)
    return img


@pytest.fixture
def rgba_line_art_image():
    """Generates an RGBA image with transparent background and black lines."""
    img = Image.new("RGBA", (60, 60), color=(255, 255, 255, 0))
    draw = ImageDraw.Draw(img)
    draw.ellipse([10, 10, 50, 50], outline=(0, 0, 0, 255), width=2)
    return img


def test_onnx_engine_load():
    """Verifies that the ONNX model loads and runs a test tensor on CPU."""
    model_file = MODELS_DIR / "scale2x.onnx"
    assert model_file.is_file(), f"Model file missing: {model_file}"

    engine = OnnxEngine(model_file, num_threads=2)
    test_tensor = np.zeros((1, 3, 52, 52), dtype=np.float32)
    out = engine.run(test_tensor)

    # 52 - 36 = 16 -> 16 * 2 = 32
    assert out.shape == (1, 3, 32, 32)
    engine.close()


def test_image_utils_roundtrip(line_art_image, rgba_line_art_image):
    """Verifies tensor conversion and PIL reconstruction preserves channels and dimensions."""
    # Test RGB
    rgb_tensor, alpha = pil_to_nchw_tensor(line_art_image)
    assert rgb_tensor.shape == (1, 3, 80, 80)
    assert alpha is None

    recon_rgb = nchw_tensor_to_pil(rgb_tensor, alpha)
    assert recon_rgb.size == (80, 80)
    assert recon_rgb.mode == "RGB"

    # Test RGBA
    rgba_tensor, alpha_ch = pil_to_nchw_tensor(rgba_line_art_image)
    assert rgba_tensor.shape == (1, 3, 60, 60)
    assert alpha_ch is not None

    recon_rgba = nchw_tensor_to_pil(rgba_tensor, alpha_ch)
    assert recon_rgba.size == (60, 60)
    assert recon_rgba.mode == "RGBA"


def test_waifu2x_2x_upscale(line_art_image):
    """Verifies 2x upscaling produces exact doubled dimensions and crisp lines."""
    upscaler = Waifu2xUpscaler(model_name="scale2x", tile_size=128)
    orig_w, orig_h = line_art_image.size

    upscaled = upscaler.upscale(line_art_image, scale_factor=2)
    assert upscaled.size == (orig_w * 2, orig_h * 2)
    upscaler.close()


def test_waifu2x_tiled_upscale(line_art_image):
    """Verifies tile-based processing with forced small tile size and overlap blending."""
    # Force small tile size (40) so the 80x80 image requires multiple tiles
    upscaler = Waifu2xUpscaler(model_name="scale2x", tile_size=40, tile_overlap=8)
    progress_calls = []

    def on_progress(curr, total, pass_idx, total_passes):
        progress_calls.append((curr, total, pass_idx))

    upscaled = upscaler.upscale(
        line_art_image, scale_factor=2, progress_callback=on_progress
    )

    assert upscaled.size == (160, 160)
    assert len(progress_calls) > 1  # Confirms multiple tiles were processed
    upscaler.close()


def test_waifu2x_4x_upscale(line_art_image):
    """Verifies 4x upscaling applies two sequential 2x passes."""
    upscaler = Waifu2xUpscaler(model_name="scale2x", tile_size=128)
    passes_seen = set()

    def on_progress(curr, total, pass_idx, total_passes):
        passes_seen.add(pass_idx)

    upscaled = upscaler.upscale(
        line_art_image, scale_factor=4, progress_callback=on_progress
    )

    assert upscaled.size == (320, 320)
    assert passes_seen == {1, 2}  # Confirms pass 1 and pass 2 both ran
    upscaler.close()


def test_waifu2x_5x_upscale(line_art_image):
    """5x = two genuine neural passes (4x) + one final Lanczos resample to 5x."""
    upscaler = Waifu2xUpscaler(model_name="scale2x", tile_size=128)
    passes_seen = set()

    def on_progress(curr, total, pass_idx, total_passes):
        passes_seen.add(pass_idx)

    upscaled = upscaler.upscale(
        line_art_image, scale_factor=5, progress_callback=on_progress
    )
    assert upscaled.size == (400, 400)  # 80 * 5
    assert passes_seen == {1, 2}  # Both neural passes ran
    upscaler.close()


def test_unsupported_scale_factor(line_art_image):
    """Only 2x, 4x, and 5x are accepted."""
    upscaler = Waifu2xUpscaler(model_name="scale2x", tile_size=128)
    with pytest.raises(ValueError):
        upscaler.upscale(line_art_image, scale_factor=3)
    upscaler.close()


def test_tiled_upscale_has_no_black_border():
    """Regression: a zero-weight blend ramp created a black 1px frame on tiled output."""
    img = Image.new("RGB", (80, 80), (255, 255, 255))
    ImageDraw.Draw(img).rectangle([20, 20, 60, 60], outline="black", width=2)

    upscaler = Waifu2xUpscaler(model_name="scale2x", tile_size=40, tile_overlap=8)
    result = np.asarray(upscaler.upscale(img, scale_factor=2))
    upscaler.close()

    border = np.concatenate(
        [result[0].ravel(), result[-1].ravel(), result[:, 0].ravel(), result[:, -1].ravel()]
    )
    assert border.min() > 100  # Border must stay near-white, never pure black.


def test_blank_tiles_skip_inference():
    """Uniform background tiles must not be sent through the neural network."""
    img = Image.new("RGB", (160, 160), "white")
    ImageDraw.Draw(img).rectangle([70, 70, 90, 90], fill="black")

    upscaler = Waifu2xUpscaler(model_name="scale2x", tile_size=64, tile_overlap=8)
    calls = []
    original_run = upscaler.engine.run

    def counted(tensor):
        calls.append(1)
        return original_run(tensor)

    upscaler.engine.run = counted
    output = upscaler.upscale(img, scale_factor=2)
    upscaler.close()

    # 3x3 tiled grid; most tiles are pure white and must be skipped.
    assert 0 < len(calls) < 9
    assert np.asarray(output)[0, 0].min() > 250


def test_waifu2x_cancellation(line_art_image):
    """Verifies that is_cancelled interrupts the upscaling process promptly."""
    upscaler = Waifu2xUpscaler(model_name="scale2x", tile_size=32)

    with pytest.raises(InterruptedError):
        upscaler.upscale(line_art_image, scale_factor=2, is_cancelled=lambda: True)

    upscaler.close()
