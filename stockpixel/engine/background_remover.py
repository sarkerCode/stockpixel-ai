"""Offline background removal for flat-color artwork and studio-style images.

The engine detects the dominant border color, removes only background-colored
regions connected to the image border, and derives a soft anti-aliased alpha with
background-color decontamination. No remote API and no segmentation model required.

This is deliberately heuristic-free in the sense that it does NOT use GrabCut:
GrabCut's global color model destroys flat-color artwork whose subjects share
similar tones with the background. For flat vector art, exact color-cluster
segmentation produces cleaner, more predictable results.
"""

from typing import Tuple
import cv2
import numpy as np
from PIL import Image

from stockpixel.utils.logger import logger

MAX_SEGMENTATION_DIMENSION = 1600


def detect_background_color(image: Image.Image) -> Tuple[int, int, int]:
    """Finds the dominant color of the border ring.

    Uses the most frequent quantized color rather than the median, because flat
    illustrations often have artwork touching the edges; a median would return a
    mixture of subject and background colors.

    Args:
        image: Source PIL image.

    Returns:
        Tuple[int, int, int]: Dominant border RGB color.
    """
    small = image.convert("RGB")
    small.thumbnail((256, 256))
    arr = np.asarray(small, dtype=np.uint8)
    h, w = arr.shape[:2]
    band = max(1, min(10, min(h, w) // 16))
    border = np.concatenate(
        [
            arr[:band, :, :].reshape(-1, 3),
            arr[-band:, :, :].reshape(-1, 3),
            arr[:, :band, :].reshape(-1, 3),
            arr[:, -band:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    # Quantize into 8-value bins and pick the most populated bin.
    bins = border // 8
    patterns, counts = np.unique(bins, axis=0, return_counts=True)
    dominant = patterns[int(np.argmax(counts))]
    # Use the median of the actual pixels in the dominant bin, not the bin center,
    # so uniform colors are detected exactly (e.g. pure white = 255,255,255).
    in_bin = np.all(bins == dominant, axis=1)
    color = tuple(int(v) for v in np.median(border[in_bin], axis=0))
    logger.info(f"Detected background color: {color}")
    return color


def remove_background(
    image: Image.Image,
    tolerance: int = 32,
    feather: int = 2,
    use_grabcut: bool = False,
) -> Image.Image:
    """Removes the border-connected background and returns a full-resolution RGBA image.

    Only pixels whose color is close to the detected background AND connected to
    the image border become transparent. Same-colored regions enclosed inside the
    subject are preserved. `use_grabcut` is kept for API compatibility only and is
    ignored (GrabCut proved destructive for flat-color stock artwork).

    Args:
        image: Source PIL image (RGB/RGBA).
        tolerance: Lab color distance for background matching (0-100).
        feather: Small Gaussian blur radius applied to the alpha mask (0-6).
        use_grabcut: Deprecated, ignored.

    Returns:
        Image.Image: RGBA image with a transparent background.
    """
    had_alpha = image.mode == "RGBA"
    original_rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    height, width = original_rgb.shape[:2]
    existing_alpha = np.asarray(image.convert("RGBA"))[:, :, 3] if had_alpha else None

    scale = min(1.0, MAX_SEGMENTATION_DIMENSION / max(height, width))
    work_w = max(1, round(width * scale))
    work_h = max(1, round(height * scale))
    small_rgb = cv2.resize(original_rgb, (work_w, work_h), interpolation=cv2.INTER_AREA)

    bg_color = detect_background_color(image)
    bg_lab = cv2.cvtColor(np.uint8([[bg_color]]), cv2.COLOR_RGB2LAB)[0, 0].astype(np.float32)
    lab = cv2.cvtColor(small_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    distance = np.linalg.norm(lab - bg_lab, axis=2)

    # Seeds: everything close enough to the background color.
    seed = (distance <= tolerance).astype(np.uint8)
    _, labels = cv2.connectedComponents(seed)
    border_labels = set(labels[0, :]) | set(labels[-1, :]) | set(labels[:, 0]) | set(labels[:, -1])
    border_labels.discard(0)
    bg_region = np.isin(labels, list(border_labels)) if border_labels else np.zeros_like(
        seed, dtype=bool
    )

    # Soft ramp at the boundary: fully transparent in the background core,
    # gradually opaque across the anti-aliased edge.
    low = max(2.0, tolerance * 0.4)
    # Cap the ramp AT the tolerance. Extending beyond it would make legitimate
    # foreground colors that are merely "close-ish" to the background (e.g.
    # mint leaves on cream) semi-transparent.
    high = max(low + 1.0, float(tolerance))
    ramp = np.clip((distance - low) / (high - low), 0.0, 1.0)
    alpha_small = np.where(bg_region, ramp, 1.0).astype(np.float32)

    if feather > 0:
        alpha_small = cv2.GaussianBlur(alpha_small, (0, 0), float(feather))

    alpha = cv2.resize(alpha_small, (width, height), interpolation=cv2.INTER_LINEAR)
    if existing_alpha is not None:
        alpha = np.minimum(alpha, existing_alpha.astype(np.float32) / 255.0)
    alpha_8 = np.clip(alpha * 255.0, 0, 255).astype(np.uint8)

    # Decontaminate semi-transparent boundary pixels so cream/white backgrounds
    # do not leave a halo around the artwork.
    output_rgb = original_rgb.copy()
    edge = (alpha > 0.02) & (alpha < 0.98)
    if np.any(edge):
        bg_array = np.array(bg_color, dtype=np.float32)
        unmixed = (
            original_rgb.astype(np.float32) - (1.0 - alpha[..., np.newaxis]) * bg_array
        ) / np.maximum(alpha[..., np.newaxis], 1e-3)
        output_rgb[edge] = np.clip(unmixed[edge], 0, 255).astype(np.uint8)

    result = Image.fromarray(np.dstack((output_rgb, alpha_8)), mode="RGBA")
    logger.info(
        f"Background removed: {width}x{height}, color={bg_color}, "
        f"tolerance={tolerance}, transparent_pixels={int(np.count_nonzero(alpha_8 == 0))}"
    )
    return result
