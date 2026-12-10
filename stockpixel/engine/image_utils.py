"""Image conversion, color space, alpha-channel separation, and tensor helpers."""

import io
from pathlib import Path
from typing import Optional, Tuple
import numpy as np
from PIL import Image, ImageOps

try:
    from PIL import ImageCms
except Exception:  # pragma: no cover - Pillow wheel always ships ImageCms
    ImageCms = None  # type: ignore[assignment]

from stockpixel.utils.logger import logger


def srgb_profile_bytes() -> Optional[bytes]:
    """Returns the built-in sRGB IEC61966-2.1 ICC profile bytes, if available."""
    if ImageCms is None:
        return None
    try:
        profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB"))
        return profile.tobytes()
    except Exception:
        return None


def is_srgb_icc(icc_profile: Optional[bytes]) -> bool:
    """Detects an sRGB ICC profile by signature bytes or profile description."""
    if not icc_profile:
        return False
    if b"sRGB" in icc_profile or b"IEC61966" in icc_profile:
        return True
    if ImageCms is not None:
        try:
            profile = ImageCms.ImageCmsProfile(io.BytesIO(icc_profile))
            description = ImageCms.getProfileDescription(profile).lower()
            return "srgb" in description
        except Exception:
            return False
    return False


_is_srgb_icc = is_srgb_icc


def _normalize_mode(image: Image.Image) -> Image.Image:
    """Normalizes common PIL modes to RGB or RGBA, preserving transparency."""
    if image.mode in ("RGB", "RGBA"):
        return image
    if image.mode == "P":
        if "transparency" in image.info:
            return image.convert("RGBA")
        return image.convert("RGB")
    if image.mode in ("LA", "PA"):
        return image.convert("RGBA")
    return image.convert("RGB")


def _to_srgb(
    image: Image.Image, icc_profile: Optional[bytes]
) -> Tuple[Image.Image, Optional[bytes]]:
    """Converts pixels to sRGB when a parseable non-sRGB ICC profile is present.

    Returns:
        Tuple of (image, icc_profile_bytes_for_export). On any CMS failure the
        original pixels are kept and the profile is dropped (assumed sRGB).
    """
    if not icc_profile:
        return image, None
    if _is_srgb_icc(icc_profile):
        return image, icc_profile
    if ImageCms is None:
        return image, None

    try:
        in_profile = ImageCms.ImageCmsProfile(io.BytesIO(icc_profile))
        out_profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB"))
        srgb_bytes = srgb_profile_bytes()

        if image.mode == "CMYK":
            transform = ImageCms.buildTransform(in_profile, out_profile, "CMYK", "RGB")
            return ImageCms.applyTransform(image, transform), srgb_bytes
        if image.mode == "RGBA":
            rgb = image.convert("RGB")
            alpha = image.split()[-1]
            transform = ImageCms.buildTransform(in_profile, out_profile, "RGB", "RGB")
            converted = ImageCms.applyTransform(rgb, transform)
            r, g, b = converted.split()
            return Image.merge("RGBA", (r, g, b, alpha)), srgb_bytes
        if image.mode == "RGB":
            transform = ImageCms.buildTransform(in_profile, out_profile, "RGB", "RGB")
            return ImageCms.applyTransform(image, transform), srgb_bytes
        return image, None
    except Exception as exc:
        logger.warning(f"ICC->sRGB conversion failed ({exc}); keeping pixels as-is.")
        fallback = image.convert("RGB") if image.mode == "CMYK" else image
        return fallback, None


def load_image(image_path: Path) -> Tuple[Image.Image, dict]:
    """Loads an image, applies EXIF orientation, and normalizes it to sRGB RGB/RGBA.

    Args:
        image_path: Path to the image file.

    Returns:
        Tuple[Image.Image, dict]: (normalized_image, metadata_dict). The
        metadata keeps the legacy keys (icc_profile, exif, dpi, format); the
        ICC profile is the normalized sRGB profile when one is embeddable.
    """
    with Image.open(image_path) as img:
        try:
            orientation = img.getexif().get(274, 1) or 1
        except Exception:
            orientation = 1

        metadata = {
            "icc_profile": img.info.get("icc_profile"),
            "exif": img.info.get("exif") if orientation == 1 else None,
            "dpi": img.info.get("dpi"),
            "format": img.format,
        }

        # Apply EXIF orientation so pixel data matches displayed orientation.
        transposed = ImageOps.exif_transpose(img)
        image_copy = transposed if transposed is not img else img.copy()

    # CMYK must go through CMS before generic mode normalization.
    if image_copy.mode == "CMYK":
        image_copy, metadata["icc_profile"] = _to_srgb(image_copy, metadata["icc_profile"])

    image_copy = _normalize_mode(image_copy)
    image_copy, metadata["icc_profile"] = _to_srgb(image_copy, metadata["icc_profile"])
    metadata["color_profile"] = "sRGB"

    return image_copy, metadata


def _extend_transparent_rgb(image: Image.Image) -> Image.Image:
    """Returns RGB with fully transparent pixels filled from the nearest
    pixel that has any alpha (edge color extension).

    Neural upscaling on straight RGB would otherwise see arbitrary hidden RGB
    values (often black) under transparent areas and bleed them into edges as
    a dark halo. Semi-transparent pixels keep their own RGB untouched.
    """
    if image.mode != "RGBA":
        return image.convert("RGB")

    arr = np.asarray(image)
    alpha = arr[:, :, 3]
    transparent = alpha == 0
    if not np.any(transparent) or np.all(transparent):
        return image.convert("RGB")

    try:
        import cv2
    except Exception:
        return image.convert("RGB")

    # distanceTransform finds the nearest zero pixel; seeds are alpha>0 pixels.
    seed_mask = np.where(transparent, 255, 0).astype(np.uint8)
    _, labels = cv2.distanceTransformWithLabels(
        seed_mask, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )

    # DIST_LABEL_PIXEL ids are 1..N assigned to seed pixels in row-major order.
    height, width = alpha.shape
    seed_coords = np.argwhere(~transparent)
    seed_flat = (seed_coords[:, 0] * width + seed_coords[:, 1]).astype(np.int64)
    seed_rgb = arr.reshape(-1, 4)[seed_flat, :3]

    nearest_rgb = seed_rgb[np.clip(labels.ravel() - 1, 0, len(seed_rgb) - 1)].reshape(
        height, width, 3
    )
    rgb = arr[:, :, :3].copy()
    rgb[transparent] = nearest_rgb[transparent]
    return Image.fromarray(rgb, mode="RGB")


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
        _, _, _, alpha_image = image.split()
        rgb_image = _extend_transparent_rgb(image)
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

    # Convert to uint8 in row chunks so a multi-megapixel float32 tensor never
    # spawns full-size duplicate float copies (clip + scale) at once. The
    # arithmetic per element is identical to the whole-image formula.
    _, height, width = chw.shape
    rgb_uint8 = np.empty((height, width, 3), dtype=np.uint8)
    chunk_rows = 256
    for y0 in range(0, height, chunk_rows):
        y1 = min(y0 + chunk_rows, height)
        block = np.clip(chw[:, y0:y1, :], 0.0, 1.0)
        block_hwc = np.transpose(block, (1, 2, 0))
        rgb_uint8[y0:y1] = (block_hwc * 255.0 + 0.5).astype(np.uint8)

    rgb_pil = Image.fromarray(rgb_uint8, mode="RGB")

    # Recombine alpha channel if present
    if alpha_image is not None:
        target_size = rgb_pil.size  # (W, H)
        resized_alpha = alpha_image.resize(target_size, resample=Image.Resampling.LANCZOS)
        r, g, b = rgb_pil.split()
        return Image.merge("RGBA", (r, g, b, resized_alpha))

    return rgb_pil
