"""Safe file export handling formats, metadata, and filename conflict avoidance."""

from pathlib import Path
from typing import List, Optional
import numpy as np
from PIL import Image

from stockpixel.config import (
    DEFAULT_JPEG_QUALITY,
    DEFAULT_JPEG_SUBSAMPLING,
    MICROSTOCK_MIN_MEGAPIXELS,
    OUTPUT_PRESET_MAP,
    OUTPUT_PRESETS_5X,
    OUTPUT_SUFFIX_5X,
    STOCK_JPEG_QUALITY_LADDER,
    STOCK_MAX_MB,
)
from stockpixel.utils.logger import logger


def detect_source_kind(source_path: Path, source_format: Optional[str] = None) -> str:
    """Determines the effective image kind ("JPG"/"PNG"/other) of a source file.

    The actual decoded format (when known) wins over the file extension, so a
    PNG renamed to ``.jpg`` is still detected as PNG.

    Args:
        source_path: Source image path.
        source_format: PIL format string (e.g. "JPEG", "PNG") if available.

    Returns:
        Uppercased kind label: "JPG", "PNG", or the raw format/extension.
    """
    raw = (source_format or "").upper().strip()
    if raw in ("JPEG", "JPG"):
        return "JPG"
    if raw == "PNG":
        return "PNG"
    if raw:
        return raw
    suffix = Path(source_path).suffix.lower()
    if suffix in (".jpg", ".jpeg"):
        return "JPG"
    if suffix == ".png":
        return "PNG"
    return suffix.lstrip(".").upper()


def resolve_same_format(
    source_path: Path, preset: str, source_format: Optional[str] = None
) -> str:
    """Resolves the output format for a same-format 5x preset.

    Args:
        source_path: Source image path.
        preset: One of OUTPUT_PRESETS_5X.
        source_format: Optional actual decoded format of the source.

    Returns:
        Output format label ("JPG" or "PNG").

    Raises:
        ValueError: If the preset is unknown or the source kind mismatches.
    """
    preset_key = str(preset).upper().strip()
    if preset_key not in OUTPUT_PRESET_MAP:
        raise ValueError(f"Unknown same-format preset: {preset!r}")
    expected_kind, output_format = OUTPUT_PRESET_MAP[preset_key]
    actual_kind = detect_source_kind(source_path, source_format)
    if actual_kind != expected_kind:
        raise ValueError(
            f"Preset {preset_key} requires a {expected_kind} input, "
            f"but '{Path(source_path).name}' is {actual_kind}."
        )
    return output_format


class ImageExporter:
    """Safely saves upscaled images with format conversion and conflict resolution."""

    @staticmethod
    def get_safe_output_path(
        output_dir: Path, base_name: str, extension: str, suffix: str = "_upscaled"
    ) -> Path:
        """Determines a non-conflicting output file path in the target directory.

        Example:
            flower.jpg -> output_dir / flower_upscaled.png
            If exists  -> output_dir / flower_upscaled_1.png

        Args:
            output_dir: Directory to save the file.
            base_name: Original stem name of the image (without extension).
            extension: File extension (e.g., '.png' or '.jpg').

        Returns:
            Path: Safe non-colliding file path.
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        if not extension.startswith("."):
            extension = f".{extension}"
        extension = extension.lower()

        candidate = output_dir / f"{base_name}{suffix}{extension}"
        if not candidate.exists():
            return candidate

        counter = 1
        while True:
            candidate = output_dir / f"{base_name}{suffix}_{counter}{extension}"
            if not candidate.exists():
                return candidate
            counter += 1

    @staticmethod
    def _verify_saved(path: Path, expected_format: str, expected_size) -> None:
        """Header-only verification of a just-saved Adobe preset export.

        Raises:
            ValueError: If the file format/dimensions do not match; the bad
                file is deleted so no corrupt output is left behind.
        """
        try:
            with Image.open(path) as saved:
                ok = saved.format == expected_format and saved.size == expected_size
        except Exception:
            ok = False
        if not ok:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
            raise ValueError(f"Saved file failed verification: {path.name}")

    @classmethod
    def export_image(
        cls,
        image: Image.Image,
        original_path: Path,
        output_dir: Path,
        output_format: str,
        jpeg_quality: int = DEFAULT_JPEG_QUALITY,
        metadata: Optional[dict] = None,
    ) -> List[Path]:
        """Exports the upscaled PIL image to disk according to the specified format.

        Supports:
            - 'JPG'
            - 'PNG'
            - 'JPG + PNG'

        Args:
            image: PIL Image instance (RGB or RGBA).
            original_path: Source image path (used for base filename stem).
            output_dir: Destination directory.
            output_format: Target format ('JPG', 'PNG', 'JPG + PNG').
            jpeg_quality: Quality factor for JPEG compression (1-100).
            metadata: Optional dictionary with EXIF / ICC profile metadata.

        Returns:
            List[Path]: List of successfully saved file paths.
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        base_stem = original_path.stem

        formats_to_save: List[str] = []
        fmt_upper = output_format.upper().strip()
        adobe_standard = fmt_upper in OUTPUT_PRESETS_5X
        name_suffix = OUTPUT_SUFFIX_5X if adobe_standard else "_upscaled"

        if adobe_standard:
            # Same-format 5x preset: output kind is forced to match the source.
            source_format = metadata.get("format") if metadata else None
            formats_to_save.append(
                resolve_same_format(original_path, fmt_upper, source_format)
            )
        else:
            if "JPG" in fmt_upper or "JPEG" in fmt_upper:
                formats_to_save.append("JPG")
            if "PNG" in fmt_upper:
                formats_to_save.append("PNG")

        if not formats_to_save:
            formats_to_save = ["PNG"]

        saved_paths: List[Path] = []
        meta_kwargs: dict = {}
        if metadata:
            if metadata.get("icc_profile"):
                meta_kwargs["icc_profile"] = metadata["icc_profile"]
            if metadata.get("exif"):
                meta_kwargs["exif"] = metadata["exif"]

        if adobe_standard:
            # Adobe preset exports: embed the normalized sRGB profile only
            # (never the original EXIF/thumbnail), at 300 DPI.
            from stockpixel.engine.image_utils import srgb_profile_bytes

            icc_profile = (metadata or {}).get("icc_profile") or srgb_profile_bytes()
            meta_kwargs = {"icc_profile": icc_profile} if icc_profile else {}

        for fmt in formats_to_save:
            if fmt == "JPG":
                out_path = cls.get_safe_output_path(
                    output_dir, base_stem, ".jpg", suffix=name_suffix
                )
                # If image has alpha channel, paste onto solid white background
                if image.mode in ("RGBA", "LA") or (
                    image.mode == "P" and "transparency" in image.info
                ):
                    bg = Image.new("RGB", image.size, (255, 255, 255))
                    alpha = image.split()[-1]
                    bg.paste(image.convert("RGB"), mask=alpha)
                    save_img = bg
                elif image.mode != "RGB":
                    save_img = image.convert("RGB")
                else:
                    save_img = image

                # Stock presets: walk the quality ladder down until the file
                # fits under 45 MB (re-encoding the in-memory image only).
                qualities = (
                    STOCK_JPEG_QUALITY_LADDER if adobe_standard else (jpeg_quality,)
                )
                for quality in qualities:
                    jpg_kwargs = dict(
                        format="JPEG",
                        quality=quality,
                        subsampling=DEFAULT_JPEG_SUBSAMPLING,
                        optimize=True,
                    )
                    if adobe_standard:
                        jpg_kwargs["dpi"] = (300, 300)
                    # Fresh path per attempt (retry overwrites); if libjpeg's
                    # optimize pass suspends (noisy images), retry unoptimized.
                    if out_path.exists():
                        out_path.unlink()
                    try:
                        save_img.save(out_path, **jpg_kwargs, **meta_kwargs)
                    except OSError:
                        logger.warning("JPEG optimize failed; retrying without optimize.")
                        if out_path.exists():
                            out_path.unlink()
                        jpg_kwargs["optimize"] = False
                        save_img.save(out_path, **jpg_kwargs, **meta_kwargs)
                    if not adobe_standard:
                        break
                    cls._verify_saved(out_path, "JPEG", save_img.size)
                    size_bytes = out_path.stat().st_size
                    if size_bytes <= STOCK_MAX_MB * 1024 * 1024:
                        break
                    logger.warning(
                        f"JPEG {out_path.name} is {size_bytes / (1024 * 1024):.1f} MB "
                        f"at q{quality} (limit {STOCK_MAX_MB:.0f} MB), retrying lower..."
                    )
                else:
                    out_path.unlink(missing_ok=True)
                    raise ValueError(
                        f"JPEG exceeds {STOCK_MAX_MB:.0f} MB even at quality "
                        f"{qualities[-1]}: {out_path.name}"
                    )
                saved_paths.append(out_path)
                logger.info(f"Exported JPEG: {out_path.name}")

            elif fmt == "PNG":
                out_path = cls.get_safe_output_path(
                    output_dir, base_stem, ".png", suffix=name_suffix
                )

                def _save_png(pil_img: Image.Image, level: int) -> int:
                    png_kwargs = dict(format="PNG", compress_level=level, optimize=True)
                    if adobe_standard:
                        png_kwargs["dpi"] = (300, 300)
                    pil_img.save(out_path, **png_kwargs, **meta_kwargs)
                    if adobe_standard:
                        cls._verify_saved(out_path, "PNG", pil_img.size)
                    return out_path.stat().st_size

                current = image
                size_bytes = _save_png(current, 6)
                if adobe_standard and size_bytes > STOCK_MAX_MB * 1024 * 1024:
                    logger.warning(
                        f"PNG {out_path.name} is {size_bytes / (1024 * 1024):.1f} MB "
                        f"(limit {STOCK_MAX_MB:.0f} MB), retrying level 9..."
                    )
                    size_bytes = _save_png(current, 9)

                    attempts = 0
                    while (
                        size_bytes > STOCK_MAX_MB * 1024 * 1024
                        and attempts < 2
                        and (current.width * current.height / 1_000_000.0) * 0.81
                        >= MICROSTOCK_MIN_MEGAPIXELS
                    ):
                        attempts += 1
                        current = current.resize(
                            (int(current.width * 0.9), int(current.height * 0.9)),
                            Image.Resampling.LANCZOS,
                        )
                        size_bytes = _save_png(current, 6)
                        logger.warning(
                            f"PNG retry {attempts}: {current.size} is "
                            f"{size_bytes / (1024 * 1024):.1f} MB"
                        )

                    if size_bytes > STOCK_MAX_MB * 1024 * 1024:
                        # Kept deliberately: still valid for Dreamstime (1 GB
                        # limit), just not submittable to Adobe Stock.
                        logger.warning(
                            f"PNG {out_path.name} still exceeds {STOCK_MAX_MB:.0f} MB "
                            f"({size_bytes / (1024 * 1024):.1f} MB) — file kept for "
                            f"Dreamstime, too large for Adobe Stock."
                        )
                saved_paths.append(out_path)
                logger.info(f"Exported PNG: {out_path.name}")

        return saved_paths
