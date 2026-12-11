"""Central configuration and constants for StockPixel AI."""

import os
import sys
from dataclasses import dataclass
from pathlib import Path

# Application Metadata
APP_NAME = "StockPixel AI"
APP_SUBTITLE = "Offline AI Image Upscaler"
APP_VERSION = "1.1.0"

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
BG_MODE_AI = "ai"
BG_MODE_AUTO = "auto"
BACKGROUND_MODES = [
    (BG_MODE_AUTO, "Auto (Recommended)"),
    (BG_MODE_SMART, "Smart / Colored Background"),
    (BG_MODE_PURE_WHITE, "Isolated On Pure White Background"),
    (BG_MODE_AI, "AI Subject (Photo)"),
]
DEFAULT_BG_MODE = BG_MODE_AUTO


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


@dataclass(frozen=True)
class ModePreset:
    """Default enhancement flags for a processing mode.

    Precedence (highest first): Adobe preset pass models > the user's
    denoise toggle > this mode default. The mode default only seeds the
    toggle and serves as the worker fallback when no model was requested.
    """

    denoise_default: bool


MODE_PRESETS = {
    MODE_COLOR_VECTOR: ModePreset(denoise_default=False),
    MODE_ONE_LINE: ModePreset(denoise_default=False),
    MODE_ILLUSTRATION: ModePreset(denoise_default=False),
    MODE_SILHOUETTE: ModePreset(denoise_default=True),
    MODE_LINE_ART: ModePreset(denoise_default=True),
}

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
# Memory audit (2026-12, process PeakWorkingSetSize): a single 384px-tile
# inference grows the ONNX arena to ~1.6 GB, while a 256px tile peaks at
# ~0.5 GB. Tile 256 is therefore the default despite being slower: it keeps
# full-cap 5x jobs inside the <2 GB budget on this 8 GB laptop.
DEFAULT_TILE_SIZE = 256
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
MICROSTOCK_MAX_PNG_MB = 45.0           # Same adopted upload ceiling for PNG assets
MICROSTOCK_MIN_JPEG_KB = 300.0         # Under 300 KB indicates excessive compression

# Same-format 5x presets (JPG -> JPG / PNG -> PNG at a locked 5x factor).
# The format sentinels are resolved per-file by ImageExporter.resolve_same_format().
OUTPUT_PRESET_JPG_TO_JPG_5X = "JPG_TO_JPG_5X"
OUTPUT_PRESET_PNG_TO_PNG_5X = "PNG_TO_PNG_5X"
OUTPUT_PRESETS_5X = (OUTPUT_PRESET_JPG_TO_JPG_5X, OUTPUT_PRESET_PNG_TO_PNG_5X)
# Preset -> (required source kind, output format label)
OUTPUT_PRESET_MAP = {
    OUTPUT_PRESET_JPG_TO_JPG_5X: ("JPG", "JPG"),
    OUTPUT_PRESET_PNG_TO_PNG_5X: ("PNG", "PNG"),
}
OUTPUT_SUFFIX_5X = "_upscaled_5x"

# Per-pass ONNX model policy for the 5x presets. Filled in after the Step 6
# A/B measurement on target hardware; PNG preset never denoises by default.
PRESET_JPG_PASS_MODELS = ("noise1_scale2x", "scale2x")
PRESET_PNG_PASS_MODELS = ("scale2x", "scale2x")
# Resampler for the final 1.25x of 5x ("lanczos" or "bicubic"); A/B-measured.
FINAL_RESAMPLER_5X = "lanczos"

# Common stock-preset ceiling so one output file can be submitted to Adobe
# Stock, Dreamstime, Shutterstock and Freepik: at most 70 MP (Dreamstime is
# the strictest MP cap), at most 10,000px per side (Freepik), under 45 MB
# (Adobe Stock). The 4 MP floor is MICROSTOCK_MIN_MEGAPIXELS above.
STOCK_MAX_MP = 70.0
STOCK_MAX_EDGE = 10_000
STOCK_MAX_MB = 45.0
# JPEG quality ladder tried (from the in-memory image) until a stock-preset
# export fits under STOCK_MAX_MB.
STOCK_JPEG_QUALITY_LADDER = (95, 92, 90, 85)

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
