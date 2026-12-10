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


def test_load_image_normalization(tmp_path):
    """EXIF orientation, CMYK, palette transparency, grayscale, corrupt ICC."""
    from stockpixel.engine.image_utils import load_image, srgb_profile_bytes

    # EXIF orientation 6 (rotate 90 CW): 40x20 pixels become 20x40.
    exif = Image.Exif()
    exif[274] = 6
    p_rot = tmp_path / "rotated.jpg"
    Image.new("RGB", (40, 20), (200, 30, 30)).save(p_rot, exif=exif.tobytes())
    rotated, meta_rot = load_image(p_rot)
    assert rotated.size == (20, 40)
    assert meta_rot["exif"] is None  # orientation already applied to pixels

    # CMYK JPEG loads back as RGB with approximately the original color.
    p_cmyk = tmp_path / "cmyk.jpg"
    Image.new("RGB", (24, 24), (30, 120, 200)).convert("CMYK").save(p_cmyk)
    cmyk_img, _ = load_image(p_cmyk)
    assert cmyk_img.mode == "RGB"
    px = cmyk_img.getpixel((0, 0))
    assert all(abs(a - b) < 25 for a, b in zip(px, (30, 120, 200)))

    # Palette PNG with transparency becomes RGBA.
    p_pal = tmp_path / "pal.png"
    pal = Image.new("P", (16, 16), 0)
    pal.putpalette([255, 0, 0] + [0, 0, 0] * 255)
    pal.save(p_pal, transparency=0)
    pal_img, _ = load_image(p_pal)
    assert pal_img.mode == "RGBA"
    assert pal_img.getextrema()[3] == (0, 0)

    # Grayscale PNG becomes RGB.
    p_gray = tmp_path / "gray.png"
    Image.new("L", (16, 16), 128).save(p_gray)
    gray_img, _ = load_image(p_gray)
    assert gray_img.mode == "RGB"

    # Corrupt ICC profile falls back gracefully (pixels kept, profile dropped).
    p_bad = tmp_path / "bad_icc.png"
    Image.new("RGB", (16, 16), (10, 20, 30)).save(p_bad, icc_profile=b"not-a-profile")
    bad_img, bad_meta = load_image(p_bad)
    assert bad_img.mode == "RGB"
    assert bad_meta["icc_profile"] is None

    # A genuine sRGB profile is preserved as-is.
    srgb_bytes = srgb_profile_bytes()
    assert srgb_bytes
    p_srgb = tmp_path / "srgb.png"
    Image.new("RGB", (16, 16), (10, 20, 30)).save(p_srgb, icc_profile=srgb_bytes)
    _, srgb_meta = load_image(p_srgb)
    assert srgb_meta["icc_profile"] == srgb_bytes


def test_nchw_chunked_conversion_matches_whole_image_formula():
    """Row-chunked uint8 conversion equals the reference whole-image formula."""
    from stockpixel.engine.image_utils import nchw_tensor_to_pil

    rng = np.random.default_rng(42)
    tensor = rng.random((1, 3, 37, 53), dtype=np.float32) * 1.2 - 0.1  # incl. out-of-range

    result = np.asarray(nchw_tensor_to_pil(tensor))

    chw = np.clip(tensor[0], 0.0, 1.0)
    expected = (np.transpose(chw, (1, 2, 0)) * 255.0 + 0.5).astype(np.uint8)
    np.testing.assert_array_equal(result, expected)


def test_transparent_rgb_extension():
    """Fully transparent pixels inherit the nearest opaque color (no black bleed)."""
    from stockpixel.engine.image_utils import _extend_transparent_rgb

    img = Image.new("RGBA", (40, 10), (0, 0, 0, 0))  # hidden black RGB
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, 9, 9], fill=(255, 0, 0, 255))  # red left block
    draw.rectangle([30, 0, 39, 9], fill=(0, 0, 255, 255))  # blue right block

    extended = np.asarray(_extend_transparent_rgb(img))

    # Middle transparent pixels take the nearer block's color.
    assert tuple(extended[5, 15]) == (255, 0, 0)
    assert tuple(extended[5, 25]) == (0, 0, 255)
    # Opaque pixels are untouched.
    assert tuple(extended[5, 5]) == (255, 0, 0)


def test_waifu2x_5x_alpha_and_no_dark_halo():
    """5x RGBA: alpha preserved, corners stay transparent, edges are not darkened."""
    img = Image.new("RGBA", (80, 80), (0, 0, 0, 0))  # transparent black background
    draw = ImageDraw.Draw(img)
    draw.rectangle([25, 25, 55, 55], fill=(255, 255, 255, 255))  # opaque white square

    upscaler = Waifu2xUpscaler(model_name="scale2x", tile_size=128)
    result = upscaler.upscale(img, scale_factor=5)
    upscaler.close()

    assert result.size == (400, 400)
    assert result.mode == "RGBA"
    arr = np.asarray(result)
    assert arr[0, 0, 3] == 0  # corner stays fully transparent
    assert arr[200, 200, 3] == 255  # square interior stays opaque

    semi = (arr[:, :, 3] > 10) & (arr[:, :, 3] < 245)
    assert semi.any()
    # Edge pixels must stay near-white (extended color), not bleed toward black.
    assert float(arr[:, :, :3][semi].mean()) > 180.0


def test_waifu2x_dual_pass_models(line_art_image):
    """Pass 1 and pass 2 can use different ONNX models (hybrid 5x policy)."""
    upscaler = Waifu2xUpscaler(
        model_name="noise1_scale2x", pass_model_name="scale2x", tile_size=128
    )
    assert upscaler.engine is not upscaler.engine_pass2

    out4 = upscaler.upscale(line_art_image, scale_factor=4)
    assert out4.size == (320, 320)
    out5 = upscaler.upscale(line_art_image, scale_factor=5)
    assert out5.size == (400, 400)
    upscaler.close()

    # Same model for both passes shares one session.
    single = Waifu2xUpscaler(model_name="scale2x", tile_size=128)
    assert single.engine is single.engine_pass2
    single.close()


def test_waifu2x_banded_pass_matches_full_pass(line_art_image):
    """Banded pass-2 output must closely match the full-image pass (no seams)."""
    full = Waifu2xUpscaler(model_name="scale2x", tile_size=64)
    expected = full.upscale(line_art_image, scale_factor=5)
    full.close()

    banded_upscaler = Waifu2xUpscaler(
        model_name="scale2x", tile_size=64, band_rows=32, band_halo=16,
        band_threshold_pixels=0,
    )
    banded = banded_upscaler.upscale(line_art_image, scale_factor=5)
    banded_upscaler.close()

    assert banded.size == expected.size == (400, 400)
    diff = np.abs(
        np.asarray(banded, dtype=np.int16) - np.asarray(expected, dtype=np.int16)
    )
    # Different tile partitioning may shift blend weights slightly, but there
    # must be no visible seam/halo: mean and worst-row errors stay tiny.
    assert float(diff.mean()) < 3.0
    row_mean = diff.mean(axis=(1, 2))
    assert float(row_mean.max()) < 15.0

def test_tile_starts_redistributed():
    """Tile starts are redistributed so no sliver tiles remain."""
    upscaler = Waifu2xUpscaler(model_name="scale2x", tile_size=256, tile_overlap=8)
    assert upscaler._tile_starts(500, 256, 248) == [0, 244]
    assert upscaler._tile_starts(1000, 256, 248) == [0, 248, 496, 744]
    assert upscaler._tile_starts(757, 256, 248) == [0, 167, 334, 501]
    assert upscaler._tile_starts(200, 256, 248) == [0]
    upscaler.close()


def test_exact_uniform_tile_identity_fill():
    """Exact-uniform input stays within 1 LSB without model inference."""
    img = Image.new("RGB", (40, 40), (200, 100, 50))
    upscaler = Waifu2xUpscaler(model_name="scale2x", tile_size=128)
    out = np.asarray(upscaler.upscale(img, scale_factor=2)).astype(int)
    upscaler.close()
    assert np.max(np.abs(out - np.array([200, 100, 50]))) <= 1


def test_redistributed_tiling_matches_single_tile():
    """Redistributed tiling closely matches single-inference output."""
    img = Image.new("RGB", (150, 110), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    for i in range(6):
        draw.ellipse([10 + i * 22, 15 + i * 12, 30 + i * 22, 40 + i * 12], outline=(0, 0, 0), width=2)
        draw.line([(0, i * 18), (150, i * 18 + 40)], fill=(180, 30, 30), width=2)
    single = Waifu2xUpscaler(model_name="scale2x", tile_size=512)
    expected = single.upscale(img, scale_factor=2)
    single.close()
    tiled = Waifu2xUpscaler(model_name="scale2x", tile_size=64, tile_overlap=8)
    result = tiled.upscale(img, scale_factor=2)
    tiled.close()
    assert result.size == expected.size
    diff = np.abs(np.asarray(result, dtype=np.int16) - np.asarray(expected, dtype=np.int16))
    assert float(diff.mean()) < 5.0
