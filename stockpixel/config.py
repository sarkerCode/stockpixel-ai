"""Central configuration and constants for StockPixel AI."""

import os
from pathlib import Path

# Application Metadata
APP_NAME = "StockPixel AI"
APP_SUBTITLE = "Offline AI Image Upscaler"
APP_VERSION = "1.0.0"

# Base Paths
ROOT_DIR = Path(__file__).resolve().parent.parent
STOCKPIXEL_DIR = ROOT_DIR / "stockpixel"
ASSETS_DIR = ROOT_DIR / "assets"
MODELS_DIR = STOCKPIXEL_DIR / "engine" / "models"
DEFAULT_OUTPUT_DIR = Path.home() / "Pictures" / "StockPixel_Output"

# Supported Formats
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

# Upscale Settings Options
UPSCALE_FACTORS = [2, 4]
DEFAULT_UPSCALE_FACTOR = 2

OUTPUT_FORMATS = ["JPG", "PNG", "JPG + PNG"]
DEFAULT_OUTPUT_FORMAT = "PNG"

# JPEG Export Defaults
DEFAULT_JPEG_QUALITY = 95
DEFAULT_JPEG_SUBSAMPLING = 0  # 4:4:4 highest quality

# AI Inference Defaults (Optimized for Dual-Core CPU & 8 GB RAM)
DEFAULT_TILE_SIZE = 256  # Tile dimension in pixels to keep RAM strictly < 1.5 GB
DEFAULT_TILE_PAD = 16    # Overlap padding to avoid boundary seam artifacts
NUM_THREADS = max(1, min(4, (os.cpu_count() or 2)))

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
