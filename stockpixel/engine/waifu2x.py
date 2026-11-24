"""Waifu2x Line Art Upscaler with ONNX Runtime CPU inference and seamless tiling."""

import gc
import math
from pathlib import Path
from typing import Callable, Optional, Tuple
import numpy as np
from PIL import Image

from stockpixel.config import (
    DEFAULT_TILE_PAD,
    DEFAULT_TILE_SIZE,
    MODELS_DIR,
    NUM_THREADS,
)
from stockpixel.engine.image_utils import (
    load_image,
    nchw_tensor_to_pil,
    pil_to_nchw_tensor,
)
from stockpixel.engine.onnx_engine import OnnxEngine
from stockpixel.utils.logger import logger


class Waifu2xUpscaler:
    """High-quality Line Art Upscaler powered by Waifu2x ONNX on CPU."""

    # Internal padding required by Waifu2x CUnet convolution layers
    MODEL_INTERNAL_PAD = 18

    def __init__(
        self,
        model_name: str = "scale2x",
        tile_size: int = DEFAULT_TILE_SIZE,
        tile_overlap: int = DEFAULT_TILE_PAD,
        num_threads: int = NUM_THREADS,
    ):
        """Initializes the Waifu2x Upscaler.

        Args:
            model_name: Name of model ('scale2x' or 'noise1_scale2x').
            tile_size: Dimension of square tiles for CPU processing.
            tile_overlap: Overlap margin for seamless tile stitching.
            num_threads: Number of CPU threads to use for inference.
        """
        self.model_name = model_name
        self.tile_size = max(64, tile_size)
        self.tile_overlap = max(8, tile_overlap)
        self.num_threads = num_threads

        model_file = MODELS_DIR / f"{model_name}.onnx"
        if not model_file.is_file():
            # Fallback to scale2x if specified model not present
            fallback = MODELS_DIR / "scale2x.onnx"
            if fallback.is_file():
                model_file = fallback
            else:
                raise FileNotFoundError(f"Model file not found: {model_file}")

        self.engine = OnnxEngine(model_file, num_threads=self.num_threads)
        self._blend_window_cache: dict = {}

    def _get_blend_window(self, h: int, w: int, overlap: int) -> np.ndarray:
        """Generates a 2D linear blending window to feather tile boundaries."""
        key = (h, w, overlap)
        if key in self._blend_window_cache:
            return self._blend_window_cache[key]

        # The ramp must never reach zero: at the outer image border only a single
        # tile contributes, so a zero weight there yields a 0/0 division during
        # normalization and a black 1px frame around every upscaled image.
        ramp_values = np.linspace(1.0 / overlap, 1.0, overlap, dtype=np.float32)

        win_h = np.ones(h, dtype=np.float32)
        if overlap > 0 and h > 2 * overlap:
            win_h[:overlap] = ramp_values
            win_h[-overlap:] = ramp_values[::-1]

        win_w = np.ones(w, dtype=np.float32)
        if overlap > 0 and w > 2 * overlap:
            win_w[:overlap] = ramp_values
            win_w[-overlap:] = ramp_values[::-1]

        window_2d = np.outer(win_h, win_w)[np.newaxis, np.newaxis, ...]
        self._blend_window_cache[key] = window_2d
        return window_2d

    def _upscale_tile(self, tile_tensor: np.ndarray) -> np.ndarray:
        """Pads and executes 2x super-resolution on an individual (1, 3, H, W) tile."""
        pad = self.MODEL_INTERNAL_PAD
        # Apply reflection padding on spatial dimensions
        padded = np.pad(
            tile_tensor,
            ((0, 0), (0, 0), (pad, pad), (pad, pad)),
            mode="reflect",
        )
        output = self.engine.run(padded)
        return output

    def _upscale_2x_pass(
        self,
        input_tensor: np.ndarray,
        progress_callback: Optional[Callable[[int, int], None]] = None,
        is_cancelled: Optional[Callable[[], bool]] = None,
    ) -> np.ndarray:
        """Executes a single 2x upscaling pass over the input tensor (with tiling if needed)."""
        _, _, in_h, in_w = input_tensor.shape
        out_h, out_w = in_h * 2, in_w * 2

        # Small image optimization: process in a single inference call if within tile bounds
        if in_h <= self.tile_size and in_w <= self.tile_size:
            if is_cancelled and is_cancelled():
                raise InterruptedError("Upscaling cancelled by user.")
            if progress_callback:
                progress_callback(1, 1)
            return self._upscale_tile(input_tensor)

        # Tile-based processing with overlap blending
        overlap = self.tile_overlap
        step = self.tile_size - overlap

        output_accumulator = np.zeros((1, 3, out_h, out_w), dtype=np.float32)
        weight_mask = np.zeros((1, 1, out_h, out_w), dtype=np.float32)

        # Calculate tile coordinates
        y_starts = list(range(0, in_h, step))
        x_starts = list(range(0, in_w, step))

        total_tiles = len(y_starts) * len(x_starts)
        completed_tiles = 0

        for y in y_starts:
            for x in x_starts:
                if is_cancelled and is_cancelled():
                    raise InterruptedError("Upscaling cancelled by user.")

                h = min(self.tile_size, in_h - y)
                w = min(self.tile_size, in_w - x)

                tile = input_tensor[:, :, y : y + h, x : x + w]

                # Skip neural inference for uniform background tiles. Vector art
                # and line art usually have large empty areas; running the model
                # on pure white/black tiles wastes most of the CPU time.
                tile_min = float(tile.min())
                tile_max = float(tile.max())
                if tile_min >= 0.98:  # near-white background
                    tile_out = np.ones((1, 3, h * 2, w * 2), dtype=np.float32)
                elif tile_max <= 0.02:  # near-black background
                    tile_out = np.zeros((1, 3, h * 2, w * 2), dtype=np.float32)
                else:
                    tile_out = self._upscale_tile(tile)

                # Output region
                out_y = y * 2
                out_x = x * 2
                out_tile_h = h * 2
                out_tile_w = w * 2
                out_overlap = overlap * 2

                window = self._get_blend_window(out_tile_h, out_tile_w, out_overlap)

                output_accumulator[
                    :, :, out_y : out_y + out_tile_h, out_x : out_x + out_tile_w
                ] += tile_out * window

                weight_mask[
                    :, :, out_y : out_y + out_tile_h, out_x : out_x + out_tile_w
                ] += window

                completed_tiles += 1
                if progress_callback:
                    progress_callback(completed_tiles, total_tiles)

        # Normalize by accumulated weights
        output_accumulator /= np.maximum(weight_mask, 1e-6)
        return output_accumulator

    def upscale(
        self,
        image: Image.Image,
        scale_factor: int = 2,
        progress_callback: Optional[Callable[[int, int, int, int], None]] = None,
        is_cancelled: Optional[Callable[[], bool]] = None,
    ) -> Image.Image:
        """Upscales an image by 2x, 4x, or 5x.

        The bundled ONNX model is strictly 2x. For the non-power-of-two 5x target,
        two genuine neural passes produce 4x of AI-reconstructed detail, then a
        single high-quality Lanczos resample covers the remaining 1.25x. The core
        enlargement is always neural; the traditional filter is never presented
        as AI upscaling.

        Args:
            image: PIL Image input.
            scale_factor: Upscaling multiplier (2, 4, or 5).
            progress_callback: Optional callback(current_tile, total_tiles, pass_idx, total_passes).
            is_cancelled: Optional callback returning True if cancellation was requested.

        Returns:
            Image.Image: Upscaled PIL Image.
        """
        if scale_factor not in (2, 4, 5):
            raise ValueError(f"Unsupported scale factor: {scale_factor}. Must be 2, 4, or 5.")

        total_passes = 1 if scale_factor == 2 else 2

        # Convert to tensor and extract alpha if present
        tensor, alpha_image = pil_to_nchw_tensor(image)

        try:
            # Pass 1 (2x)
            def pass1_progress(curr, total):
                if progress_callback:
                    progress_callback(curr, total, 1, total_passes)

            tensor_pass1 = self._upscale_2x_pass(
                tensor, progress_callback=pass1_progress, is_cancelled=is_cancelled
            )

            # Pass 2 (4x and 5x both need two genuine neural passes)
            if scale_factor in (4, 5):
                # Explicit garbage collection before pass 2
                del tensor
                gc.collect()

                def pass2_progress(curr, total):
                    if progress_callback:
                        progress_callback(curr, total, 2, total_passes)

                final_tensor = self._upscale_2x_pass(
                    tensor_pass1, progress_callback=pass2_progress, is_cancelled=is_cancelled
                )
                del tensor_pass1
            else:
                final_tensor = tensor_pass1

            # Convert back to PIL with preserved alpha
            result_pil = nchw_tensor_to_pil(final_tensor, alpha_image=alpha_image)

            # Clean up memory
            del final_tensor
            gc.collect()

            if scale_factor == 5:
                # Two neural passes have produced 4x. Cover the remaining 1.25x
                # with one high-quality Lanczos resample (alpha included).
                if is_cancelled and is_cancelled():
                    raise InterruptedError("Upscaling cancelled by user.")
                target_size = (image.width * scale_factor, image.height * scale_factor)
                logger.info(
                    f"Final 1.25x Lanczos resample: {result_pil.size} -> {target_size}"
                )
                result_pil = result_pil.resize(target_size, Image.Resampling.LANCZOS)

            return result_pil

        finally:
            gc.collect()

    def close(self):
        """Releases underlying ONNX inference resources."""
        if hasattr(self, "engine") and self.engine:
            self.engine.close()
