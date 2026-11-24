"""Post-processing and quality optimization for Line Art, Silhouette, and Illustration categories.

Tailored for Microstock Contributors (Adobe Stock, Shutterstock, Freepik) preparing
raster artwork for Adobe Illustrator Image Trace and vector EPS generation.
"""

from typing import Tuple
import numpy as np
from PIL import Image

from stockpixel.config import (
    DEFAULT_BG_CLEANUP_THRESHOLD,
    DEFAULT_DARK_STROKE_THRESHOLD,
    MODE_ILLUSTRATION,
    MODE_LINE_ART,
    MODE_SILHOUETTE,
)
from stockpixel.utils.logger import logger


def detect_background_polarity(arr: np.ndarray) -> bool:
    """Detects whether an image has a light background (True) or dark background (False).

    Samples perimeter corner and border regions to determine dominant background tone.

    Args:
        arr: NumPy uint8 array of shape (H, W, C) or (H, W).

    Returns:
        bool: True if background is light/white, False if background is dark/black.
    """
    h, w = arr.shape[:2]
    # Sample 5x5 corner patches
    patch_size = max(1, min(10, min(h, w) // 10))

    corners = [
        arr[:patch_size, :patch_size],
        arr[:patch_size, -patch_size:],
        arr[-patch_size:, :patch_size],
        arr[-patch_size:, -patch_size:],
    ]

    mean_vals = []
    for c in corners:
        if c.ndim == 3:
            # Grayscale equivalent of RGB
            mean_vals.append(float(np.mean(c[:, :, :3])))
        else:
            mean_vals.append(float(np.mean(c)))

    return float(np.mean(mean_vals)) >= 128.0


def optimize_silhouette(
    image: Image.Image,
    clean_background: bool = True,
    bg_threshold: int = 244,
    solid_fill_threshold: int = 45,
) -> Image.Image:
    """Optimizes solid shapes (animals, birds, botanicals, vector clipart silhouettes).

    Key priorities:
    1. Solid fill: Purifies the interior core of the silhouette to 100% solid tone,
       eliminating internal JPEG compression blocks or sensor noise.
    2. Background clean: Clamps background haze and compression halos to pure background.
    3. Anti-Aliasing preservation: Crucially avoids hard thresholding on contour boundaries
       so Adobe Illustrator Image Trace yields smooth, organic Bezier curves without
       ugly jagged stair-stepping.

    Args:
        image: PIL Image input.
        clean_background: Whether to purify background pixels.
        bg_threshold: Cutoff for light background cleanup.
        solid_fill_threshold: Cutoff for interior solid fill normalization.

    Returns:
        Image.Image: Silhouette-optimized PIL Image.
    """
    has_alpha = image.mode == "RGBA"
    working_img = image if has_alpha or image.mode == "RGB" else image.convert("RGB")
    arr = np.array(working_img, dtype=np.uint8)

    h, w = arr.shape[:2]
    if h == 0 or w == 0:
        return image

    is_light_bg = detect_background_polarity(arr)

    if has_alpha:
        rgb = arr[:, :, :3]
        alpha = arr[:, :, 3]

        if is_light_bg:
            # Standard black silhouette on white background
            if clean_background:
                bg_mask = (
                    (rgb[:, :, 0] >= bg_threshold)
                    & (rgb[:, :, 1] >= bg_threshold)
                    & (rgb[:, :, 2] >= bg_threshold)
                )
                rgb[bg_mask] = 255

            # Purify interior solid fill (opaque and dark)
            fill_mask = (
                (rgb[:, :, 0] <= solid_fill_threshold)
                & (rgb[:, :, 1] <= solid_fill_threshold)
                & (rgb[:, :, 2] <= solid_fill_threshold)
                & (alpha > 50)
            )
            rgb[fill_mask] = 0
        else:
            # White silhouette on dark background
            if clean_background:
                dark_bg_mask = (
                    (rgb[:, :, 0] <= 15)
                    & (rgb[:, :, 1] <= 15)
                    & (rgb[:, :, 2] <= 15)
                )
                rgb[dark_bg_mask] = 0

            # Purify white shape interior
            fill_mask = (
                (rgb[:, :, 0] >= 215)
                & (rgb[:, :, 1] >= 215)
                & (rgb[:, :, 2] >= 215)
                & (alpha > 50)
            )
            rgb[fill_mask] = 255

        res = np.dstack((rgb, alpha))
        return Image.fromarray(res, mode="RGBA")
    else:
        if is_light_bg:
            if clean_background:
                bg_mask = (
                    (arr[:, :, 0] >= bg_threshold)
                    & (arr[:, :, 1] >= bg_threshold)
                    & (arr[:, :, 2] >= bg_threshold)
                )
                arr[bg_mask] = 255

            fill_mask = (
                (arr[:, :, 0] <= solid_fill_threshold)
                & (arr[:, :, 1] <= solid_fill_threshold)
                & (arr[:, :, 2] <= solid_fill_threshold)
            )
            arr[fill_mask] = 0
        else:
            if clean_background:
                dark_bg_mask = (
                    (arr[:, :, 0] <= 15)
                    & (arr[:, :, 1] <= 15)
                    & (arr[:, :, 2] <= 15)
                )
                arr[dark_bg_mask] = 0

            fill_mask = (
                (arr[:, :, 0] >= 215)
                & (arr[:, :, 1] >= 215)
                & (arr[:, :, 2] >= 215)
            )
            arr[fill_mask] = 255

        return Image.fromarray(arr, mode="RGB")


def optimize_line_art(
    image: Image.Image,
    clean_background: bool = True,
    bg_threshold: int = DEFAULT_BG_CLEANUP_THRESHOLD,
    deepen_lines: bool = True,
    dark_threshold: int = DEFAULT_DARK_STROKE_THRESHOLD,
) -> Image.Image:
    """Optimizes line art, coloring book pages, and ink drawings.

    Cleans scanner haze, purifies white background, and deepens strokes for crisp vectors.

    Args:
        image: PIL Image input.
        clean_background: Purify near-white pixels to 255.
        bg_threshold: Cutoff for background cleanup (e.g. 246).
        deepen_lines: Deepen near-black stroke pixels to 0.
        dark_threshold: Cutoff for stroke deepening (e.g. 40).

    Returns:
        Image.Image: Line-art optimized PIL Image.
    """
    has_alpha = image.mode == "RGBA"
    working_img = image if has_alpha or image.mode == "RGB" else image.convert("RGB")
    arr = np.array(working_img, dtype=np.uint8)

    if has_alpha:
        rgb = arr[:, :, :3]
        alpha = arr[:, :, 3]

        if clean_background:
            bg_mask = (
                (rgb[:, :, 0] >= bg_threshold)
                & (rgb[:, :, 1] >= bg_threshold)
                & (rgb[:, :, 2] >= bg_threshold)
            )
            rgb[bg_mask] = 255

        if deepen_lines:
            line_mask = (
                (rgb[:, :, 0] <= dark_threshold)
                & (rgb[:, :, 1] <= dark_threshold)
                & (rgb[:, :, 2] <= dark_threshold)
                & (alpha > 30)
            )
            rgb[line_mask] = 0

        res = np.dstack((rgb, alpha))
        return Image.fromarray(res, mode="RGBA")
    else:
        if clean_background:
            bg_mask = (
                (arr[:, :, 0] >= bg_threshold)
                & (arr[:, :, 1] >= bg_threshold)
                & (arr[:, :, 2] >= bg_threshold)
            )
            arr[bg_mask] = 255

        if deepen_lines:
            line_mask = (
                (arr[:, :, 0] <= dark_threshold)
                & (arr[:, :, 1] <= dark_threshold)
                & (arr[:, :, 2] <= dark_threshold)
            )
            arr[line_mask] = 0

        return Image.fromarray(arr, mode="RGB")


def optimize_illustration(
    image: Image.Image,
    clean_background: bool = True,
    bg_threshold: int = 250,
    dark_threshold: int = 25,
) -> Image.Image:
    """Optimizes vintage engravings, detailed cross-hatching, and monochrome illustrations.

    Delicate treatment: Uses non-destructive, conservative thresholds to preserve
    delicate stippling, fine engraving lines, and halftone shading without clipping.

    Args:
        image: PIL Image input.
        clean_background: Purify only extreme near-white pixels.
        bg_threshold: High threshold (250) to protect faint hatched strokes.
        dark_threshold: Conservative threshold (25) to preserve midtone shading.

    Returns:
        Image.Image: Illustration-optimized PIL Image.
    """
    return optimize_line_art(
        image=image,
        clean_background=clean_background,
        bg_threshold=bg_threshold,
        deepen_lines=True,
        dark_threshold=dark_threshold,
    )


def optimize_one_line_art(
    image: Image.Image,
    clean_background: bool = True,
    bg_threshold: int = DEFAULT_BG_CLEANUP_THRESHOLD,
) -> Image.Image:
    """Preserves the delicate continuous strokes of AI-generated one-line artwork.

    One-line drawings rely on thin, lightly anti-aliased strokes rather than heavy
    fills. Background haze is cleaned, but stroke pixels are deliberately NOT
    deepened so that single-pixel paths survive binarization and vector tracing.
    """
    return optimize_line_art(
        image=image,
        clean_background=clean_background,
        bg_threshold=bg_threshold,
        deepen_lines=False,
    )


def optimize_color_vector(
    image: Image.Image,
    clean_background: bool = True,
    bg_threshold: int = 250,
) -> Image.Image:
    """Cleans only near-white background while preserving flat colors and hard edges.

    Color vector artwork (flat-color illustrations, clipart, stickers) must keep its
    saturated fills and crisp boundaries untouched. Unlike line-art profiles, this
    function never deepens strokes or alters midtones.
    """
    if not clean_background:
        return image

    has_alpha = image.mode == "RGBA"
    working_img = image if has_alpha or image.mode == "RGB" else image.convert("RGB")
    arr = np.array(working_img, dtype=np.uint8)
    rgb = arr[:, :, :3] if has_alpha else arr

    bg_mask = (
        (rgb[:, :, 0] >= bg_threshold)
        & (rgb[:, :, 1] >= bg_threshold)
        & (rgb[:, :, 2] >= bg_threshold)
    )
    rgb[bg_mask] = 255

    if has_alpha:
        return Image.fromarray(np.dstack((rgb, arr[:, :, 3])), mode="RGBA")
    return Image.fromarray(arr, mode="RGB")


# Alias for backward compatibility
optimize_for_vector_trace = optimize_line_art


def apply_mode_post_processing(
    image: Image.Image,
    mode: str,
    clean_background: bool = True,
) -> Image.Image:
    """Unified dispatcher applying category-specific optimization to an upscaled image.

    Args:
        image: PIL Image input.
        mode: Processing category ('Line Art', 'Silhouette', 'Illustration').
        clean_background: Whether to apply background purification.

    Returns:
        Image.Image: Processed image matching the selected category profile.
    """
    mode_normalized = mode.strip().title()

    if "Color Vector" in mode_normalized:
        logger.info("Applying Color Vector category post-processing.")
        return optimize_color_vector(image, clean_background=clean_background)
    elif "Silhouette" in mode_normalized:
        logger.info("Applying Silhouette category post-processing.")
        return optimize_silhouette(image, clean_background=clean_background)
    elif "One Line" in mode_normalized:
        logger.info("Applying One Line Art category post-processing.")
        return optimize_one_line_art(image, clean_background=clean_background)
    elif "Illustration" in mode_normalized:
        logger.info("Applying Illustration category post-processing.")
        return optimize_illustration(image, clean_background=clean_background)
    else:
        # Default to Line Art
        logger.info("Applying Line Art category post-processing.")
        return optimize_line_art(image, clean_background=clean_background)
