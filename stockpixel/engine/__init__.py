"""AI inference and image processing engine for StockPixel AI."""

from stockpixel.engine.onnx_engine import OnnxEngine
from stockpixel.engine.post_process import (
    apply_mode_post_processing,
    detect_background_polarity,
    optimize_for_vector_trace,
    optimize_illustration,
    optimize_line_art,
    optimize_silhouette,
)
from stockpixel.engine.waifu2x import Waifu2xUpscaler

__all__ = [
    "OnnxEngine",
    "Waifu2xUpscaler",
    "apply_mode_post_processing",
    "detect_background_polarity",
    "optimize_for_vector_trace",
    "optimize_illustration",
    "optimize_line_art",
    "optimize_silhouette",
]
