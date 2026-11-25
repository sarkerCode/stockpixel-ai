"""Offline precision background removal for flat-color artwork.

The engine learns the background color from the most common border color, measures
its real JPEG/anti-aliasing spread, and removes every pixel in that color cluster —
including background gaps enclosed inside a pattern. The alpha mask is derived from
the measured color distance instead of a global blur, so solid artwork stays 100%
opaque and only true edges receive anti-aliased transparency.

No network calls and no segmentation model are required. GrabCut was deliberately
removed: its global color model destroys flat artwork whose subject colors share
tones with the background.
"""

from typing import Tuple

import cv2
import numpy as np
from PIL import Image

from stockpixel.utils.logger import logger

# Higher than the old 1600 px cap: a 4x upscale of the mask created a wide,
# washed-out alpha band on large 6720 px artwork. 3200 px keeps memory low
# (~120 MB for Lab data) while preserving crisp edges.
MAX_SEGMENTATION_DIMENSION = 3200

BORDER_BAND_MAX = 12
INITIAL_BACKGROUND_DISTANCE = 24.0
MIN_BACKGROUND_RADIUS = 8.0
MAX_BACKGROUND_RADIUS = 28.0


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
    band = max(1, min(BORDER_BAND_MAX, min(h, w) // 16))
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

    # Use the median of actual pixels in the dominant bin, not the bin center,
    # so uniform colors are detected exactly (e.g. pure white = 255,255,255).
    in_bin = np.all(bins == dominant, axis=1)
    color = tuple(int(v) for v in np.median(border[in_bin], axis=0))
    logger.info(f"Detected background color: {color}")
    return color


def _estimate_background_radius(distance: np.ndarray, tolerance: int) -> float:
    """Measures how far the real background color spreads in Lab space.

    JPEG compression and anti-aliasing create several near-background shades. A
    fixed threshold either leaves cream haze or eats pale artwork. The 99.5th
    percentile of the near-background border pixels captures the real cluster.

    Args:
        distance: Lab distance map from the detected background color.
        tolerance: Upper bound from the UI slider.

    Returns:
        float: Background cluster radius in Lab units.
    """
    height, width = distance.shape
    band = max(1, min(BORDER_BAND_MAX, min(height, width) // 16))
    border = np.concatenate(
        [
            distance[:band].ravel(),
            distance[-band:].ravel(),
            distance[:, :band].ravel(),
            distance[:, -band:].ravel(),
        ]
    )
    core = border[border <= INITIAL_BACKGROUND_DISTANCE]
    radius = (
        float(np.percentile(core, 99.5) + 2.0)
        if core.size
        else MIN_BACKGROUND_RADIUS
    )
    radius = min(MAX_BACKGROUND_RADIUS, max(MIN_BACKGROUND_RADIUS, radius))
    return min(radius, max(1.0, float(tolerance)))


def remove_background(
    image: Image.Image,
    tolerance: int = 32,
    feather: int = 2,
    use_grabcut: bool = False,
) -> Image.Image:
    """Removes the learned background color and returns a full-resolution RGBA image.

    Every pixel inside the measured background-color cluster becomes transparent,
    including gaps enclosed inside a seamless pattern. Every distinct subject color
    remains fully opaque; alpha is applied only across the narrow anti-aliased
    boundary. `use_grabcut` is kept for API compatibility and is ignored.

    Args:
        image: Source PIL image (RGB/RGBA).
        tolerance: Upper bound for the measured background color radius (0-100).
        feather: Edge softness (0-6). 2 is the balanced default.
        use_grabcut: Deprecated, ignored.

    Returns:
        Image.Image: RGBA image with a transparent background.
    """
    has_alpha = "A" in image.getbands() or "transparency" in image.info
    original_rgba = np.asarray(image.convert("RGBA"), dtype=np.uint8)
    original_rgb = original_rgba[:, :, :3]
    existing_alpha = original_rgba[:, :, 3] if has_alpha else None
    height, width = original_rgb.shape[:2]

    scale = min(1.0, MAX_SEGMENTATION_DIMENSION / max(height, width))
    work_w = max(1, round(width * scale))
    work_h = max(1, round(height * scale))
    small_rgb = (
        cv2.resize(original_rgb, (work_w, work_h), interpolation=cv2.INTER_AREA)
        if scale < 1.0
        else original_rgb
    )

    bg_color = detect_background_color(image)
    bg_lab = cv2.cvtColor(np.uint8([[bg_color]]), cv2.COLOR_RGB2LAB)[0, 0].astype(
        np.float32
    )
    lab = cv2.cvtColor(small_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    distance = np.linalg.norm(lab - bg_lab, axis=2)

    radius = _estimate_background_radius(distance, tolerance)

    # Smoothstep over a narrow band gives clean anti-aliased edges without the
    # global Gaussian blur that previously made most of the artwork semi-transparent.
    # Default feather=2 -> 1.4x band, tuned against the Pixelcut reference output.
    base_edge = max(6.0, min(18.0, radius * 1.4))
    softness = 0.7 + 0.35 * max(0.0, min(6.0, float(feather)))
    edge_width = max(1.0, base_edge * softness)
    ramp = np.clip((distance - radius) / edge_width, 0.0, 1.0)
    alpha_small = (ramp * ramp * (3.0 - 2.0 * ramp)).astype(np.float32)

    alpha = (
        cv2.resize(alpha_small, (width, height), interpolation=cv2.INTER_LINEAR)
        if scale < 1.0
        else alpha_small
    )
    if existing_alpha is not None:
        alpha = np.minimum(alpha, existing_alpha.astype(np.float32) / 255.0)
    alpha_8 = np.clip(alpha * 255.0, 0, 255).astype(np.uint8)

    # Decontaminate only genuine edge pixels so cream/white halos disappear.
    output_rgb = original_rgb.copy()
    edge = (alpha > 0.05) & (alpha < 0.95)
    if np.any(edge):
        bg_array = np.array(bg_color, dtype=np.float32)
        unmixed = (
            original_rgb.astype(np.float32)
            - (1.0 - alpha[..., np.newaxis]) * bg_array
        ) / np.maximum(alpha[..., np.newaxis], 1e-3)
        output_rgb[edge] = np.clip(unmixed[edge], 0, 255).astype(np.uint8)

    result = Image.fromarray(np.dstack((output_rgb, alpha_8)), mode="RGBA")
    logger.info(
        f"Background removed: {width}x{height}, color={bg_color}, "
        f"radius={radius:.1f}, edge={edge_width:.1f}, "
        f"transparent_pixels={int(np.count_nonzero(alpha_8 == 0))}"
    )
    return result
