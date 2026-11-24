"""Offline background removal for studio-style artwork, clipart, and flat-color vectors.

Uses border-connected color segmentation with optional GrabCut refinement. No remote
API and no external segmentation model are required. Best results are achieved with
uniform white / solid-color backgrounds, which is the common stock-asset case.
"""

from typing import Tuple
import cv2
import numpy as np
from PIL import Image

from stockpixel.utils.logger import logger

# Segmentation runs on a reduced copy to stay fast and memory-safe, then the
# resulting alpha mask is upsampled to the full-resolution original.
MAX_SEGMENTATION_DIMENSION = 1600


def detect_background_color(image: Image.Image) -> Tuple[int, int, int]:
    """Estimates the background color from a border ring of the image.

    Args:
        image: Source PIL image.

    Returns:
        Tuple[int, int, int]: Median background RGB color.
    """
    small = image.convert("RGB")
    small.thumbnail((256, 256))
    arr = np.asarray(small, dtype=np.uint8)
    h, w = arr.shape[:2]
    band = max(1, min(12, min(h, w) // 12))
    border = np.concatenate(
        [
            arr[:band, :, :].reshape(-1, 3),
            arr[-band:, :, :].reshape(-1, 3),
            arr[:, :band, :].reshape(-1, 3),
            arr[:, -band:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    return tuple(int(v) for v in np.median(border, axis=0))


def remove_background(
    image: Image.Image,
    tolerance: int = 32,
    feather: int = 2,
    use_grabcut: bool = True,
) -> Image.Image:
    """Removes the background and returns a full-resolution RGBA image.

    Only regions connected to the image border that are close to the detected
    background color are removed, so same-colored areas inside the subject survive.
    GrabCut (OpenCV, no model download) refines the boundary when available.

    Args:
        image: Source PIL image (RGB/RGBA).
        tolerance: Lab color distance considered "background" (0-100).
        feather: Gaussian blur radius applied to the alpha mask (0-6).
        use_grabcut: Whether to refine the mask with cv2.grabCut.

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
    color_distance = np.linalg.norm(lab - bg_lab, axis=2)

    # Background seeds: pixels near the detected color that are connected to a border.
    probable_bg = (color_distance <= tolerance).astype(np.uint8)
    _, labels = cv2.connectedComponents(probable_bg)
    border_labels = set(labels[0, :]) | set(labels[-1, :]) | set(labels[:, 0]) | set(labels[:, -1])
    border_labels.discard(0)
    definite_bg = np.isin(labels, list(border_labels)) if border_labels else np.zeros_like(
        probable_bg, dtype=bool
    )

    fg_small = ~definite_bg

    if (
        use_grabcut
        and 0 < int(definite_bg.sum()) < definite_bg.size * 0.97
        and work_w >= 32
        and work_h >= 32
    ):
        grab_mask = np.full((work_h, work_w), cv2.GC_PR_FGD, dtype=np.uint8)
        grab_mask[definite_bg] = cv2.GC_BGD
        grab_mask[color_distance <= tolerance * 1.5] = cv2.GC_PR_BGD
        # Force the outermost ring to definite background.
        grab_mask[:2, :] = cv2.GC_BGD
        grab_mask[-2:, :] = cv2.GC_BGD
        grab_mask[:, :2] = cv2.GC_BGD
        grab_mask[:, -2:] = cv2.GC_BGD

        bg_model = np.zeros((1, 65), dtype=np.float64)
        fg_model = np.zeros((1, 65), dtype=np.float64)
        try:
            cv2.grabCut(
                cv2.cvtColor(small_rgb, cv2.COLOR_RGB2BGR),
                grab_mask,
                None,
                bg_model,
                fg_model,
                4,
                cv2.GC_INIT_WITH_MASK,
            )
            grabcut_fg = (grab_mask == cv2.GC_FGD) | (grab_mask == cv2.GC_PR_FGD)
            # GrabCut uses a global color model and would happily erase white areas
            # INSIDE the subject (snowmen, highlights, eyes). Any background-colored
            # region that is not connected to the image border is forced to stay.
            enclosed_background = (~definite_bg) & (color_distance <= tolerance)
            fg_small = grabcut_fg | enclosed_background
        except cv2.error as exc:
            logger.warning(f"GrabCut refinement unavailable, using color mask: {exc}")

    # Feather and upsample the alpha to full resolution.
    alpha_small = np.where(fg_small, 255, 0).astype(np.uint8)
    if feather > 0:
        alpha_small = cv2.GaussianBlur(alpha_small, (0, 0), float(feather))
    alpha = cv2.resize(alpha_small, (width, height), interpolation=cv2.INTER_LINEAR)

    if existing_alpha is not None:
        alpha = np.minimum(alpha, existing_alpha)

    # Decontaminate semi-transparent boundary pixels: remove the blended
    # background color so light backgrounds do not leave a white halo.
    alpha_float = alpha.astype(np.float32) / 255.0
    output_rgb = original_rgb.copy()
    edge_mask = (alpha_float > 0.02) & (alpha_float < 0.98)
    if np.any(edge_mask):
        bg_array = np.array(bg_color, dtype=np.float32)
        unmixed = (
            original_rgb.astype(np.float32)
            - (1.0 - alpha_float[..., np.newaxis]) * bg_array
        ) / np.maximum(alpha_float[..., np.newaxis], 1e-3)
        output_rgb[edge_mask] = np.clip(unmixed[edge_mask], 0, 255).astype(np.uint8)

    rgba = np.dstack((output_rgb, alpha))
    result = Image.fromarray(rgba, mode="RGBA")

    logger.info(
        f"Background removed: {width}x{height}, bg={bg_color}, "
        f"tolerance={tolerance}, grabcut={use_grabcut}"
    )
    return result
