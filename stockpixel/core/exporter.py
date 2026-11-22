"""Safe file export handling formats, metadata, and filename conflict avoidance."""

from pathlib import Path
from typing import List, Optional
import numpy as np
from PIL import Image

from stockpixel.config import (
    DEFAULT_JPEG_QUALITY,
    DEFAULT_JPEG_SUBSAMPLING,
)
from stockpixel.utils.logger import logger


class ImageExporter:
    """Safely saves upscaled images with format conversion and conflict resolution."""

    @staticmethod
    def get_safe_output_path(output_dir: Path, base_name: str, extension: str) -> Path:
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

        candidate = output_dir / f"{base_name}_upscaled{extension}"
        if not candidate.exists():
            return candidate

        counter = 1
        while True:
            candidate = output_dir / f"{base_name}_upscaled_{counter}{extension}"
            if not candidate.exists():
                return candidate
            counter += 1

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

        for fmt in formats_to_save:
            if fmt == "JPG":
                out_path = cls.get_safe_output_path(output_dir, base_stem, ".jpg")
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

                save_img.save(
                    out_path,
                    format="JPEG",
                    quality=jpeg_quality,
                    subsampling=DEFAULT_JPEG_SUBSAMPLING,
                    optimize=True,
                    **meta_kwargs,
                )
                saved_paths.append(out_path)
                logger.info(f"Exported JPEG: {out_path.name}")

            elif fmt == "PNG":
                out_path = cls.get_safe_output_path(output_dir, base_stem, ".png")
                image.save(
                    out_path,
                    format="PNG",
                    compress_level=6,
                    optimize=True,
                    **meta_kwargs,
                )
                saved_paths.append(out_path)
                logger.info(f"Exported PNG: {out_path.name}")

        return saved_paths
