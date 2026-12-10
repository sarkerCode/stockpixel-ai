"""Unit tests for MicrostockQualityChecker compliance rules."""

from pathlib import Path
import pytest
from PIL import Image, ImageDraw

from stockpixel.core.quality_checker import MicrostockQualityChecker, QualityReport


@pytest.fixture
def low_res_image_path(tmp_path: Path) -> Path:
    """Creates a small 500x500 image (0.25 MP), which fails the Adobe Stock 4.0 MP rule."""
    p = tmp_path / "low_res.jpg"
    img = Image.new("RGB", (500, 500), (255, 255, 255))
    img.save(p, format="JPEG", quality=90)
    return p


@pytest.fixture
def high_res_image_path(tmp_path: Path) -> Path:
    """Creates a 3000x2000 image (6.0 MP), which meets Adobe Stock 4.0 MP rule."""
    p = tmp_path / "high_res.jpg"
    img = Image.new("RGB", (3000, 2000), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle([500, 500, 2500, 1500], fill=(0, 0, 0))
    img.save(p, format="JPEG", quality=95)
    return p


def test_quality_check_low_res_fails_minimum_mp(low_res_image_path: Path):
    """Verifies that an image below 4.0 MP is flagged as FAIL for resolution."""
    report = MicrostockQualityChecker.analyze(low_res_image_path)
    assert report.megapixels == 0.25
    assert report.overall_status in ("FAIL", "WARNING")

    res_check = next((c for c in report.checks if c.name == "Resolution (Megapixels)"), None)
    assert res_check is not None
    assert res_check.status == "FAIL"
    assert "4.0 MP minimum" in res_check.message


def test_quality_check_high_res_passes(high_res_image_path: Path):
    """Verifies that a 6.0 MP JPEG image meets microstock requirements."""
    report = MicrostockQualityChecker.analyze(high_res_image_path)
    assert report.megapixels == 6.0
    assert report.dimensions == (3000, 2000)

    res_check = next((c for c in report.checks if c.name == "Resolution (Megapixels)"), None)
    assert res_check is not None
    assert res_check.status in ("PASS", "WARNING")  # >= 4 MP passes minimum

    format_check = next((c for c in report.checks if c.name == "File Format"), None)
    assert format_check is not None
    assert format_check.status == "PASS"

    # Mandatory platform disclaimer
    assert "Notice:" in report.disclaimer
    assert "Adobe Stock" in report.disclaimer


def test_quality_check_aspect_ratio_warning(tmp_path: Path):
    """Tests that extreme panoramic slivers (e.g. 10:1) trigger an aspect ratio warning."""
    p = tmp_path / "extreme_sliver.png"
    img = Image.new("RGB", (2000, 100), (255, 255, 255))
    img.save(p)

    report = MicrostockQualityChecker.analyze(p)
    ratio_check = next((c for c in report.checks if c.name == "Aspect Ratio"), None)
    assert ratio_check is not None
    assert ratio_check.status == "WARNING"


def test_quality_check_png_transparency_and_size(tmp_path: Path):
    """Opaque PNG warns; transparent PNG passes; >45 MB PNG fails size check."""
    # Opaque RGB PNG -> WARNING on transparency
    p_opaque = tmp_path / "opaque.png"
    Image.new("RGB", (800, 800), (255, 255, 255)).save(p_opaque)
    report = MicrostockQualityChecker.analyze(p_opaque)
    t_check = next(c for c in report.checks if c.name == "PNG Transparency")
    assert t_check.status == "WARNING"

    # Transparent RGBA PNG -> PASS
    p_trans = tmp_path / "trans.png"
    Image.new("RGBA", (800, 800), (0, 0, 0, 0)).save(p_trans)
    report = MicrostockQualityChecker.analyze(p_trans)
    t_check = next(c for c in report.checks if c.name == "PNG Transparency")
    assert t_check.status == "PASS"

    # Oversized PNG (padded past 45 MB) -> FAIL on file size
    p_big = tmp_path / "big.png"
    Image.new("RGBA", (100, 100), (0, 0, 0, 0)).save(p_big)
    with open(p_big, "ab") as fh:
        fh.write(b"\x00" * (46 * 1024 * 1024))
    report = MicrostockQualityChecker.analyze(p_big)
    s_check = next(c for c in report.checks if c.name == "File Size")
    assert s_check.status == "FAIL"


def test_quality_check_background_cleanliness(tmp_path: Path):
    """Tests background cleanliness check detecting pure white vs hazy background."""
    # 1. Pure white
    p_clean = tmp_path / "clean_bg.png"
    img_clean = Image.new("RGB", (200, 200), (255, 255, 255))
    img_clean.save(p_clean)

    report_clean = MicrostockQualityChecker.analyze(p_clean)
    bg_check_clean = next((c for c in report_clean.checks if c.name == "Background Cleanliness"), None)
    assert bg_check_clean is not None
    assert bg_check_clean.status == "PASS"

    # 2. Hazy gray background (e.g. RGB 235)
    p_hazy = tmp_path / "hazy_bg.png"
    img_hazy = Image.new("RGB", (200, 200), (235, 235, 235))
    img_hazy.save(p_hazy)

    report_hazy = MicrostockQualityChecker.analyze(p_hazy)
    bg_check_hazy = next((c for c in report_hazy.checks if c.name == "Background Cleanliness"), None)
    assert bg_check_hazy is not None
    assert bg_check_hazy.status == "WARNING"
