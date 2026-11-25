"""Central configuration and constants for StockPixel AI."""

import os
import sys
from pathlib import Path

# Application Metadata
APP_NAME = "StockPixel AI"
APP_SUBTITLE = "Offline AI Image Upscaler"
APP_VERSION = "1.0.0"

# Base Paths (Frozen PyInstaller bundle vs Dev Environment)
if getattr(sys, "frozen", False):
    BUNDLE_DIR = Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
    ROOT_DIR = BUNDLE_DIR
    STOCKPIXEL_DIR = BUNDLE_DIR / "stockpixel"
    ASSETS_DIR = BUNDLE_DIR / "assets"
    if (BUNDLE_DIR / "models").is_dir():
        MODELS_DIR = BUNDLE_DIR / "models"
    elif (STOCKPIXEL_DIR / "engine" / "models").is_dir():
        MODELS_DIR = STOCKPIXEL_DIR / "engine" / "models"
    else:
        MODELS_DIR = BUNDLE_DIR / "stockpixel" / "engine" / "models"
else:
    ROOT_DIR = Path(__file__).resolve().parent.parent
    STOCKPIXEL_DIR = ROOT_DIR / "stockpixel"
    ASSETS_DIR = ROOT_DIR / "assets"
    MODELS_DIR = STOCKPIXEL_DIR / "engine" / "models"

DEFAULT_OUTPUT_DIR = Path.home() / "Pictures" / "StockPixel_Output"

# Auto-created folders beside each source image (organized output workflow)
UPSCALED_FOLDER_NAME = "upscaled"
BG_REMOVED_FOLDER_NAME = "BG-Removed"

# Background removal modes
BG_MODE_SMART = "smart"
BG_MODE_PURE_WHITE = "pure_white"
BACKGROUND_MODES = [
    (BG_MODE_SMART, "Smart / Colored Background"),
    (BG_MODE_PURE_WHITE, "Isolated On Pure White Background"),
]
DEFAULT_BG_MODE = BG_MODE_SMART


def bg_output_dir(source_path: Path) -> Path:
    """Returns the BG-Removed folder beside the original source folder.

    If the input came from an `upscaled` subfolder, the output goes one level up
    so that `upscaled` and `BG-Removed` remain siblings.
    """
    parent = source_path.parent
    if parent.name.lower() == UPSCALED_FOLDER_NAME:
        parent = parent.parent
    return parent / BG_REMOVED_FOLDER_NAME

# Supported Formats
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

# Processing Mode Options
# MODE_LINE_ART is kept internally as the conservative fallback for post-processing,
# but is no longer offered in the UI (One Line Art replaces it for line work).
MODE_LINE_ART = "Line Art"
MODE_SILHOUETTE = "Silhouette"
MODE_ILLUSTRATION = "Illustration"
MODE_ONE_LINE = "One Line Art"
MODE_COLOR_VECTOR = "Color Vector"
PROCESSING_MODES = [
    MODE_COLOR_VECTOR,
    MODE_ONE_LINE,
    MODE_SILHOUETTE,
    MODE_ILLUSTRATION,
]
DEFAULT_PROCESSING_MODE = MODE_COLOR_VECTOR

# Upscale Settings Options
UPSCALE_FACTORS = [2, 4, 5]
DEFAULT_UPSCALE_FACTOR = 2

OUTPUT_FORMATS = ["JPG", "PNG", "JPG + PNG"]
DEFAULT_OUTPUT_FORMAT = "PNG"

# JPEG Export Defaults
DEFAULT_JPEG_QUALITY = 95
DEFAULT_JPEG_SUBSAMPLING = 0  # 4:4:4 highest quality

# AI Inference Defaults (Optimized for Dual-Core CPU & 8 GB RAM)
# Measured on the target i5-3210M / 8 GB / CPU-only profile:
#   tile 256 + overlap 16 -> 47.5 s for 500x500 -> 1000x1000 (2x)
#   tile 384 + overlap 8  -> 30.1 s for the same job (~37% faster)
# The smaller overlap still gives 16 output pixels of linear blend border.
DEFAULT_TILE_SIZE = 384  # Larger tiles => fewer ONNX calls, still far below 2 GB RAM
DEFAULT_TILE_PAD = 8     # Overlap padding to avoid boundary seam artifacts
NUM_THREADS = max(1, min(4, (os.cpu_count() or 2)))

# Line Art Enhancement Defaults
DEFAULT_DENOISE_ENABLED = True
DEFAULT_OPTIMIZE_TRACE_ENABLED = True
DEFAULT_BG_CLEANUP_THRESHOLD = 246
DEFAULT_DARK_STROKE_THRESHOLD = 40

# Microstock Technical Compliance Standards (Adobe Stock / Shutterstock / Freepik)
MICROSTOCK_MIN_MEGAPIXELS = 4.0        # Minimum 4 MP required by Adobe Stock
MICROSTOCK_RECOMMENDED_MP = 8.0       # Recommended >= 8-12 MP for premium vector/illustration
MICROSTOCK_MAX_MEGAPIXELS = 100.0      # Maximum upload ceiling
MICROSTOCK_MAX_DIMENSION = 12000       # Maximum edge length
MICROSTOCK_MAX_JPEG_MB = 45.0          # Adobe Stock maximum file size
MICROSTOCK_MIN_JPEG_KB = 300.0         # Under 300 KB indicates excessive compression

# Color System (Modern Slate / Sky Blue Palette)
COLOR_PRIMARY = "#0EA5E9"        # Sky Blue Primary
COLOR_PRIMARY_HOVER = "#0284C7"  # Darker Sky Blue
COLOR_PRIMARY_PRESSED = "#0369A1"
COLOR_BACKGROUND = "#F1F5F9"     # Window Background
COLOR_SURFACE = "#FFFFFF"        # Card / Table Background
COLOR_TEXT_PRIMARY = "#0F172A"   # Slate 900
COLOR_TEXT_SECONDARY = "#64748B" # Slate 500
COLOR_BORDER = "#E2E8F0"         # Slate 200
COLOR_BORDER_FOCUS = "#38BDF8"   # Light Sky Blue
COLOR_SUCCESS = "#16A34A"        # Green 600
COLOR_ERROR = "#DC2626"          # Red 600
COLOR_WARNING = "#D97706"        # Amber 600
