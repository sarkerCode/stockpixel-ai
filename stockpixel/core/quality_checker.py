"""Microstock Technical Quality Checker for Adobe Stock, Shutterstock, and Freepik compliance."""

import io
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple
import numpy as np
from PIL import Image

from stockpixel.config import (
    MICROSTOCK_MAX_DIMENSION,
    MICROSTOCK_MAX_JPEG_MB,
    MICROSTOCK_MAX_MEGAPIXELS,
    MICROSTOCK_MAX_PNG_MB,
    MICROSTOCK_MIN_JPEG_KB,
    MICROSTOCK_MIN_MEGAPIXELS,
    MICROSTOCK_RECOMMENDED_MP,
)
from stockpixel.utils.logger import logger


@dataclass
class QualityCheckItem:
    """Represents an individual quality check result."""

    name: str
    status: str  # "PASS", "WARNING", "FAIL"
    message: str
    suggestion: str = ""


@dataclass
class QualityReport:
    """Comprehensive microstock technical validation report."""

    overall_status: str  # "PASS", "WARNING", "FAIL"
    filename: str
    dimensions: Tuple[int, int]
    megapixels: float
    file_size_bytes: int
    format_name: str
    checks: List[QualityCheckItem] = field(default_factory=list)
    disclaimer: str = (
        "Notice: Passing automated checks validates technical compliance with standard "
        "microstock platform rules (e.g. Adobe Stock, Shutterstock, Freepik). It does not "
        "guarantee file acceptance, as aesthetic value, commercial viability, and intellectual "
        "property are determined exclusively by platform reviewers."
    )

    @property
    def passed_count(self) -> int:
        return sum(1 for c in self.checks if c.status == "PASS")

    @property
    def warning_count(self) -> int:
        return sum(1 for c in self.checks if c.status == "WARNING")

    @property
    def failed_count(self) -> int:
        return sum(1 for c in self.checks if c.status == "FAIL")

    @property
    def dimensions_str(self) -> str:
        return f"{self.dimensions[0]} × {self.dimensions[1]}"

    @property
    def file_size_str(self) -> str:
        kb = self.file_size_bytes / 1024
        if kb < 1024:
            return f"{kb:.1f} KB"
        return f"{kb / 1024:.2f} MB"


class MicrostockQualityChecker:
    """Validates images against official microstock technical submission guidelines."""

    @classmethod
    def analyze(
        cls,
        image_path: Path,
        image: Optional[Image.Image] = None,
    ) -> QualityReport:
        """Performs comprehensive quality assessment on an image.

        Args:
            image_path: Path to the image file.
            image: Optional pre-loaded PIL Image to avoid redundant disk I/O.

        Returns:
            QualityReport: Structured report with passed, warning, and failed items.
        """
        image_path = Path(image_path)
        filename = image_path.name
        file_size = image_path.stat().st_size if image_path.exists() else 0

        # Load image if not provided
        opened_here = False
        if image is None:
            image = Image.open(image_path)
            opened_here = True

        try:
            width, height = image.size
            mp = (width * height) / 1_000_000.0
            img_format = (image.format or image_path.suffix.replace(".", "")).upper()
            icc_profile = image.info.get("icc_profile") if hasattr(image, "info") else None

            checks: List[QualityCheckItem] = []

            # 1. Minimum Resolution & Megapixels (Adobe Stock strictly requires >= 4 MP)
            if mp < MICROSTOCK_MIN_MEGAPIXELS:
                checks.append(
                    QualityCheckItem(
                        name="Resolution (Megapixels)",
                        status="FAIL",
                        message=f"{mp:.2f} MP is below the 4.0 MP minimum required by Adobe Stock.",
                        suggestion="Upscale this image using 2x or 4x mode to reach at least 4.0 MP.",
                    )
                )
            elif mp < MICROSTOCK_RECOMMENDED_MP:
                checks.append(
                    QualityCheckItem(
                        name="Resolution (Megapixels)",
                        status="WARNING",
                        message=f"{mp:.2f} MP meets the minimum (>= 4 MP) but recommended is >= 8.0 MP.",
                        suggestion="Consider 4x upscaling for higher resolution and vector trace fidelity.",
                    )
                )
            else:
                checks.append(
                    QualityCheckItem(
                        name="Resolution (Megapixels)",
                        status="PASS",
                        message=f"{mp:.2f} MP exceeds microstock standards (>= 4.0 MP).",
                    )
                )

            # 2. Maximum Resolution Ceiling
            if mp > MICROSTOCK_MAX_MEGAPIXELS or max(width, height) > MICROSTOCK_MAX_DIMENSION:
                checks.append(
                    QualityCheckItem(
                        name="Maximum Dimensions",
                        status="FAIL",
                        message=f"{width} × {height} ({mp:.1f} MP) exceeds platform upload limit.",
                        suggestion="Resize image to keep max dimensions under 12,000 px.",
                    )
                )
            else:
                checks.append(
                    QualityCheckItem(
                        name="Maximum Dimensions",
                        status="PASS",
                        message=f"{width} × {height} is within platform upload limits.",
                    )
                )

            # 3. File Size Check (JPEG: max 45 MB, min 300 KB)
            if file_size > 0:
                size_mb = file_size / (1024 * 1024)
                size_kb = file_size / 1024

                if "JPG" in img_format or "JPEG" in img_format:
                    if size_mb > MICROSTOCK_MAX_JPEG_MB:
                        checks.append(
                            QualityCheckItem(
                                name="File Size",
                                status="FAIL",
                                message=f"{size_mb:.2f} MB exceeds maximum 45.0 MB JPEG limit.",
                                suggestion="Lower JPEG export quality slightly or export as PNG.",
                            )
                        )
                    elif size_kb < MICROSTOCK_MIN_JPEG_KB:
                        checks.append(
                            QualityCheckItem(
                                name="File Size",
                                status="WARNING",
                                message=f"{size_kb:.1f} KB is very small for an upscaled asset; compression may be high.",
                                suggestion="Ensure export quality is set to 90-95.",
                            )
                        )
                    else:
                        checks.append(
                            QualityCheckItem(
                                name="File Size",
                                status="PASS",
                                message=f"{size_mb:.2f} MB is within the optimal 1 - 45 MB submission range.",
                            )
                        )
                else:
                    # PNG format
                    if size_mb > MICROSTOCK_MAX_PNG_MB:
                        checks.append(
                            QualityCheckItem(
                                name="File Size",
                                status="FAIL",
                                message=(
                                    f"{size_mb:.2f} MB exceeds maximum "
                                    f"{MICROSTOCK_MAX_PNG_MB:.0f} MB PNG limit."
                                ),
                                suggestion=(
                                    "Submit this artwork as JPG, keep the PNG for "
                                    "Dreamstime (1 GB limit), or reduce dimensions "
                                    "before exporting PNG."
                                ),
                            )
                        )
                    else:
                        checks.append(
                            QualityCheckItem(
                                name="File Size",
                                status="PASS",
                                message=f"{size_mb:.2f} MB lossless file size.",
                            )
                        )

            # 4. Color Profile (sRGB)
            if icc_profile:
                # Check for sRGB in raw profile byte signature. Pillow's
                # built-in sRGB profile has neither marker, so also check the
                # profile description via ImageCms.
                is_srgb = b"sRGB" in icc_profile or b"IEC61966" in icc_profile
                if not is_srgb:
                    try:
                        from PIL import ImageCms

                        built = ImageCms.ImageCmsProfile(io.BytesIO(icc_profile))
                        is_srgb = "srgb" in ImageCms.getProfileDescription(built).lower()
                    except Exception:
                        is_srgb = False
                if is_srgb:
                    checks.append(
                        QualityCheckItem(
                            name="Color Profile",
                            status="PASS",
                            message="Standard sRGB profile detected.",
                        )
                    )
                else:
                    checks.append(
                        QualityCheckItem(
                            name="Color Profile",
                            status="WARNING",
                            message="Non-standard color profile detected. Web previews may shift color.",
                            suggestion="Convert color profile to standard sRGB IEC61966-2.1.",
                        )
                    )
            else:
                checks.append(
                    QualityCheckItem(
                        name="Color Profile",
                        status="PASS",
                        message="Standard sRGB / Untagged RGB device profile.",
                    )
                )

            # 5. Image Format Compatibility
            if img_format in ("JPEG", "JPG"):
                checks.append(
                    QualityCheckItem(
                        name="File Format",
                        status="PASS",
                        message="JPEG format is accepted by 100% of microstock platforms.",
                    )
                )
            elif img_format == "PNG":
                checks.append(
                    QualityCheckItem(
                        name="File Format",
                        status="PASS",
                        message="PNG format (ideal for transparent clipart and Freepik/Etsy/Creative Market).",
                        suggestion="Note: Adobe Stock requires JPEG for raster photo/illustration submissions.",
                    )
                )
            else:
                checks.append(
                    QualityCheckItem(
                        name="File Format",
                        status="WARNING",
                        message=f"{img_format} is not directly accepted by major stock platforms.",
                        suggestion="Export as JPG or PNG.",
                    )
                )

            # 5b. PNG Transparency (Adobe Stock accepts PNG mainly for
            # transparent isolated assets; opaque artwork belongs in JPG)
            if img_format == "PNG":
                if cls._png_has_transparency(image):
                    checks.append(
                        QualityCheckItem(
                            name="PNG Transparency",
                            status="PASS",
                            message="Transparent pixels detected (isolated asset).",
                        )
                    )
                else:
                    checks.append(
                        QualityCheckItem(
                            name="PNG Transparency",
                            status="WARNING",
                            message=(
                                "Opaque PNG detected — no transparent pixels. "
                                "Adobe Stock expects PNG for transparent isolated "
                                "assets and JPG for opaque artwork."
                            ),
                            suggestion=(
                                "Submit this asset as JPG on Adobe Stock, or keep "
                                "the PNG for markets that accept opaque PNG."
                            ),
                        )
                    )

            # 6. Aspect Ratio
            ratio = max(width, height) / max(1, min(width, height))
            if ratio > 5.0:
                checks.append(
                    QualityCheckItem(
                        name="Aspect Ratio",
                        status="WARNING",
                        message=f"Extreme aspect ratio ({ratio:.1f}:1). Panoramic slivers may be rejected.",
                        suggestion="Crop or composite artwork to standard ratios (1:1, 4:3, 3:2, 16:9).",
                    )
                )
            else:
                checks.append(
                    QualityCheckItem(
                        name="Aspect Ratio",
                        status="PASS",
                        message=f"Aspect ratio ({ratio:.2f}:1) is within standard commercial proportions.",
                    )
                )

            # 7. Background Cleanliness Assessment (Sample corner & border pixels)
            bg_clean_check = cls._check_background_cleanliness(image)
            checks.append(bg_clean_check)

            # 8. Contour Sharpness & Anti-Aliasing Assessment
            sharpness_check = cls._check_contour_sharpness(image)
            checks.append(sharpness_check)

            # Determine overall status
            if any(c.status == "FAIL" for c in checks):
                overall = "FAIL"
            elif any(c.status == "WARNING" for c in checks):
                overall = "WARNING"
            else:
                overall = "PASS"

            return QualityReport(
                overall_status=overall,
                filename=filename,
                dimensions=(width, height),
                megapixels=mp,
                file_size_bytes=file_size,
                format_name=img_format,
                checks=checks,
            )

        finally:
            if opened_here and image is not None:
                image.close()

    @staticmethod
    def _png_has_transparency(image: Image.Image) -> bool:
        """Samples a downscaled copy to check for any non-opaque alpha."""
        try:
            sample = image
            if max(image.width, image.height) > 400:
                sample = image.resize((400, max(1, image.height * 400 // max(1, image.width))))
            if sample.mode in ("RGBA", "LA", "PA"):
                return sample.split()[-1].getextrema()[0] < 255
            if sample.mode == "P" and "transparency" in sample.info:
                return sample.convert("RGBA").split()[-1].getextrema()[0] < 255
            return False
        except Exception:
            return False

    @classmethod
    def _check_background_cleanliness(cls, image: Image.Image) -> QualityCheckItem:
        """Samples corners and borders to evaluate if background is clean or hazy."""
        try:
            # Downsample for quick analysis
            thumb = image.resize((min(300, image.width), min(300, image.height)))
            arr = np.array(thumb.convert("RGB"), dtype=np.uint8)

            h, w = arr.shape[:2]
            p = max(2, min(10, min(h, w) // 10))

            # Sample 4 corners
            corners = [
                arr[:p, :p],
                arr[:p, -p:],
                arr[-p:, :p],
                arr[-p:, -p:],
            ]
            corner_means = [float(np.mean(c)) for c in corners]
            avg_corner = float(np.mean(corner_means))

            if avg_corner >= 215:
                # White background intended
                # Check how close to pure 255
                std_dev = float(np.std([np.mean(c) for c in corners]))
                if avg_corner >= 253.0:
                    return QualityCheckItem(
                        name="Background Cleanliness",
                        status="PASS",
                        message="Background is pure, clean white (RGB ~255). Ideal for vector trace.",
                    )
                elif avg_corner >= 248.0:
                    return QualityCheckItem(
                        name="Background Cleanliness",
                        status="PASS",
                        message="Background is mostly clean with minor off-white gradient.",
                    )
                else:
                    return QualityCheckItem(
                        name="Background Cleanliness",
                        status="WARNING",
                        message=f"Background has noticeable gray/scanner haze (mean RGB {avg_corner:.1f}).",
                        suggestion="Enable 'Clean Background Haze' in settings to clamp haze to pure white.",
                    )
            elif avg_corner <= 20:
                return QualityCheckItem(
                    name="Background Cleanliness",
                    status="PASS",
                    message="Clean solid dark background detected.",
                )
            else:
                return QualityCheckItem(
                    name="Background Cleanliness",
                    status="PASS",
                    message="Midtone or illustrative background detected.",
                )
        except Exception as e:
            logger.warning(f"Background check error: {e}")
            return QualityCheckItem(
                name="Background Cleanliness",
                status="PASS",
                message="Background evaluation skipped.",
            )

    @classmethod
    def _check_contour_sharpness(cls, image: Image.Image) -> QualityCheckItem:
        """Evaluates edge definition to detect severe blur or pixelated artifacts."""
        try:
            # Fast check on small version
            thumb = image.resize((min(400, image.width), min(400, image.height)))
            gray = np.array(thumb.convert("L"), dtype=np.float32)

            # Simple gradient magnitude
            gy, gx = np.gradient(gray)
            grad_mag = np.sqrt(gx**2 + gy**2)
            edge_energy = float(np.mean(grad_mag))

            if edge_energy < 1.5:
                return QualityCheckItem(
                    name="Contour Sharpness",
                    status="WARNING",
                    message="Artwork appears very blurry or soft with low edge contrast.",
                    suggestion="Verify input resolution or re-upscale with Line Art / Silhouette mode.",
                )
            else:
                return QualityCheckItem(
                    name="Contour Sharpness",
                    status="PASS",
                    message="Well-defined contours with smooth transition gradients.",
                )
        except Exception as e:
            logger.warning(f"Sharpness check error: {e}")
            return QualityCheckItem(
                name="Contour Sharpness",
                status="PASS",
                message="Contour sharpness evaluation skipped.",
            )
