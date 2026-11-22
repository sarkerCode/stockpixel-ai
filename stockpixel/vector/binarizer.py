"""Grayscale thresholding, binary bitmap preparation, and Otsu auto-thresholding."""

from typing import Tuple
import cv2
import numpy as np
from PIL import Image

from stockpixel.utils.logger import logger


def prepare_binary_bitmap(
    image: Image.Image,
    threshold: int = 128,
    invert: bool = False,
    use_otsu: bool = False,
) -> Tuple[np.ndarray, Image.Image, int]:
    """Converts a PIL image to a binary 1-bit bitmap ready for Potrace vectorization.

    Handles RGB, RGBA (transparent pixels treated as background), grayscale,
    and supports both manual thresholding and Otsu automatic thresholding.

    Args:
        image: Source PIL image.
        threshold: Grayscale threshold (0-255). Ignored if use_otsu is True.
        invert: Invert foreground/background polarity.
        use_otsu: Automatically compute optimal bimodal threshold using Otsu's method.

    Returns:
        Tuple[np.ndarray, Image.Image, int]:
            - bool_mask: 2D boolean array where True indicates vector foreground.
            - preview_image: 1-bit PIL Image ("1") for GUI visual display.
            - computed_threshold: Actual integer threshold used.
    """
    has_alpha = image.mode == "RGBA"

    # Convert to grayscale
    if has_alpha:
        # Separate alpha mask
        arr = np.array(image, dtype=np.uint8)
        rgb = arr[:, :, :3]
        alpha = arr[:, :, 3]

        # Convert RGB to grayscale using standard luminance weights
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        # Any transparent pixel is forced to pure white background (255)
        gray[alpha < 50] = 255
    else:
        gray_img = image.convert("L")
        gray = np.array(gray_img, dtype=np.uint8)

    computed_threshold = threshold

    if use_otsu:
        # Otsu's automatic binarization
        otsu_val, thresh_arr = cv2.threshold(
            gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        computed_threshold = int(otsu_val)
        if computed_threshold <= 0 or computed_threshold >= 255:
            # Fallback for purely binary [0, 255] or uniform images
            computed_threshold = 128
            foreground_mask = gray <= 128
        else:
            foreground_mask = thresh_arr == 0
    else:
        # Standard manual thresholding: dark strokes (<= threshold) are foreground
        foreground_mask = gray <= threshold

    if invert:
        foreground_mask = ~foreground_mask

    # Create 1-bit preview image (0 for black foreground, 255 for white background)
    preview_arr = np.full(gray.shape, 255, dtype=np.uint8)
    preview_arr[foreground_mask] = 0
    preview_image = Image.fromarray(preview_arr, mode="L").convert("1")

    logger.info(
        f"Prepared binary bitmap: {preview_image.width}x{preview_image.height}, "
        f"threshold={computed_threshold} (otsu={use_otsu}), "
        f"foreground_pixels={np.count_nonzero(foreground_mask)}"
    )

    return foreground_mask, preview_image, computed_threshold
