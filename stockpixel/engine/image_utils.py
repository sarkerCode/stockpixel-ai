"""Image conversion, color space, alpha-channel separation, and tensor helpers."""

from pathlib import Path
from typing import Optional, Tuple
import numpy as np
from PIL import Image

from stockpixel.utils.logger import logger


def load_image(image_path: Path) -> Tuple[Image.Image, dict]:
    """Loads an image with PIL and preserves metadata (ICC profile, EXIF).

    Args:
        image_path: Path to the image file.

    Returns:
        Tuple[Image.Image, dict]: (image, metadata_dict)
    """
    with Image.open(image_path) as img:
        metadata = {
            "icc_profile": img.info.get("icc_profile"),
            "exif": img.info.get("exif"),
            "dpi": img.info.get("dpi"),
            "format": img.format,
        }
        # Copy image data to prevent holding open file handles
        image_copy = img.copy()

    return image_copy, metadata


def pil_to_nchw_tensor(image: Image.Image) -> Tuple[np.ndarray, Optional[Image.Image]]:
    """Converts a PIL Image to an NCHW float32 tensor in range [0.0, 1.0].

    Separates alpha channel if present (RGBA) to allow neural inference on RGB
    and high-fidelity resampling on the alpha mask.

    Args:
        image: Source PIL image.

    Returns:
        Tuple[np.ndarray, Optional[Image.Image]]: (rgb_tensor_nchw, alpha_image_or_none)
    """
    alpha_image = None

    if image.mode == "RGBA":
        r, g, b, a = image.split()
        rgb_image = Image.merge("RGB", (r, g, b))
        alpha_image = a
    elif image.mode != "RGB":
        rgb_image = image.convert("RGB")
    else:
        rgb_image = image

    # HWC uint8 -> HWC float32 in range [0, 1]
    np_img = np.asarray(rgb_image, dtype=np.float32) / 255.0

    # HWC (H, W, 3) -> CHW (3, H, W) -> NCHW (1, 3, H, W)
    nchw = np.transpose(np_img, (2, 0, 1))[np.newaxis, ...]

    return nchw, alpha_image


def nchw_tensor_to_pil(
    tensor: np.ndarray, alpha_image: Optional[Image.Image] = None
) -> Image.Image:
    """Converts an NCHW float32 tensor in range [0.0, 1.0] back to a PIL Image.

    Args:
        tensor: (1, 3, H, W) float32 NumPy array.
        alpha_image: Optional original alpha channel to resize and re-attach.

    Returns:
        Image.Image: Reconstructed PIL Image (RGB or RGBA).
    """
    # Remove batch dimension: (1, 3, H, W) -> (3, H, W)
    if tensor.ndim == 4:
        chw = tensor[0]
    else:
        chw = tensor

    # Clamp to [0.0, 1.0] and convert to [0, 255] uint8
    clamped = np.clip(chw, 0.0, 1.0)
    # CHW -> HWC
    hwc = np.transpose(clamped, (1, 2, 0))
    rgb_uint8 = (hwc * 255.0 + 0.5).astype(np.uint8)

    rgb_pil = Image.fromarray(rgb_uint8, mode="RGB")

    # Recombine alpha channel if present
    if alpha_image is not None:
        target_size = rgb_pil.size  # (W, H)
        resized_alpha = alpha_image.resize(target_size, resample=Image.Resampling.LANCZOS)
        r, g, b = rgb_pil.split()
        return Image.merge("RGBA", (r, g, b, resized_alpha))

    return rgb_pil
