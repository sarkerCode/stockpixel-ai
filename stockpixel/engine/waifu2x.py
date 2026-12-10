"""Waifu2x Line Art Upscaler with ONNX Runtime CPU inference and seamless tiling."""

import gc
import math
from pathlib import Path
from typing import Callable, List, Optional, Tuple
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
        pass_model_name: Optional[str] = None,
        final_resampler=None,
        band_rows: int = 256,
        band_halo: int = 32,
        band_threshold_pixels: int = 4_000_000,
    ):
        """Initializes the Waifu2x Upscaler.

        Args:
            model_name: Name of model ('scale2x' or 'noise1_scale2x') for pass 1.
            tile_size: Dimension of square tiles for CPU processing.
            tile_overlap: Overlap margin for seamless tile stitching.
            num_threads: Number of CPU threads to use for inference.
            pass_model_name: Optional different model for pass 2 (4x/5x). When
                different from ``model_name`` a second ONNX session is loaded
                once for the whole batch (never reloaded per image).
            final_resampler: Resampling filter for the last 1.25x of 5x
                (PIL Resampling enum or "lanczos"/"bicubic"); default Lanczos.
        """
        self.model_name = model_name
        self.pass_model_name = pass_model_name or model_name
        self.tile_size = max(64, tile_size)
        self.tile_overlap = max(8, tile_overlap)
        self.num_threads = num_threads
        # Row-banding for large final passes (bounds float accumulator memory).
        self.band_rows = max(32, band_rows)
        self.band_halo = max(8, band_halo)
        self.band_threshold_pixels = max(0, band_threshold_pixels)

        if isinstance(final_resampler, str):
            key = final_resampler.strip().lower()
            self.final_resampler = {
                "bicubic": Image.Resampling.BICUBIC,
                "lanczos": Image.Resampling.LANCZOS,
            }.get(key, Image.Resampling.LANCZOS)
        elif final_resampler is not None:
            self.final_resampler = final_resampler
        else:
            self.final_resampler = Image.Resampling.LANCZOS

        self.engine = OnnxEngine(
            self._resolve_model_file(self.model_name), num_threads=self.num_threads
        )
        if self.pass_model_name != self.model_name:
            self.engine_pass2 = OnnxEngine(
                self._resolve_model_file(self.pass_model_name),
                num_threads=self.num_threads,
            )
        else:
            self.engine_pass2 = self.engine
        self._blend_window_cache: dict = {}

    @staticmethod
    def _resolve_model_file(model_name: str) -> Path:
        """Returns the ONNX file for a model name, falling back to scale2x."""
        model_file = MODELS_DIR / f"{model_name}.onnx"
        if not model_file.is_file():
            fallback = MODELS_DIR / "scale2x.onnx"
            if fallback.is_file():
                return fallback
            raise FileNotFoundError(f"Model file not found: {model_file}")
        return model_file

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

    @staticmethod
    def _tile_starts(dim: int, tile: int, step: int) -> List[int]:
        """Redistributed tile starts: last tile is full-size, no slivers."""
        if dim <= tile:
            return [0]
        n = int(math.ceil((dim - tile) / step)) + 1
        if n <= 1:
            return [0]
        starts = [round(i * (dim - tile) / (n - 1)) for i in range(n)]
        out = []
        for s in starts:
            if not out or s != out[-1]:
                out.append(s)
        return out

    def _upscale_tile(
        self, tile_tensor: np.ndarray, engine: Optional[OnnxEngine] = None
    ) -> np.ndarray:
        """Pads and executes 2x super-resolution on an individual (1, 3, H, W) tile."""
        pad = self.MODEL_INTERNAL_PAD
        # Apply reflection padding on spatial dimensions
        padded = np.pad(
            tile_tensor,
            ((0, 0), (0, 0), (pad, pad), (pad, pad)),
            mode="reflect",
        )
        output = (engine or self.engine).run(padded)
        return output

    def _upscale_2x_pass(
        self,
        input_tensor: np.ndarray,
        progress_callback: Optional[Callable[[int, int], None]] = None,
        is_cancelled: Optional[Callable[[], bool]] = None,
        engine: Optional[OnnxEngine] = None,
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
            if float(input_tensor.max()) - float(input_tensor.min()) == 0.0:
                # Exact-uniform: identity within 1 LSB (measured on target).
                const = input_tensor[0, :, 0, 0].reshape(1, 3, 1, 1)
                return np.ones((1, 3, out_h, out_w), dtype=np.float32) * const
            return self._upscale_tile(input_tensor, engine=engine)

        # Tile-based processing with overlap blending
        overlap = self.tile_overlap
        step = self.tile_size - overlap

        output_accumulator = np.zeros((1, 3, out_h, out_w), dtype=np.float32)
        weight_mask = np.zeros((1, 1, out_h, out_w), dtype=np.float32)

        # Calculate tile coordinates (redistributed: no sliver tiles)
        y_starts = self._tile_starts(in_h, self.tile_size, step)
        x_starts = self._tile_starts(in_w, self.tile_size, step)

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
                elif tile_max == tile_min:  # exact-uniform any color: identity fill
                    const = tile[0, :, 0, 0].reshape(1, 3, 1, 1)
                    tile_out = np.ones((1, 3, h * 2, w * 2), dtype=np.float32) * const
                else:
                    tile_out = self._upscale_tile(tile, engine=engine)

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

    def _upscale_2x_pass_banded(
        self,
        input_tensor: np.ndarray,
        progress_callback: Optional[Callable[[int, int], None]] = None,
        is_cancelled: Optional[Callable[[], bool]] = None,
        engine: Optional[OnnxEngine] = None,
    ) -> Image.Image:
        """Runs a 2x pass in horizontal row bands into a uint8 canvas.

        Each band is upscaled with a halo of extra input rows on both sides;
        only the center rows are written out, so band seams sit well outside
        the model's border-effect zone. This bounds peak memory on very large
        outputs (the float accumulator only exists per band).
        """
        _, _, in_h, in_w = input_tensor.shape
        out_h, out_w = in_h * 2, in_w * 2
        canvas = np.zeros((out_h, out_w, 3), dtype=np.uint8)

        for y0 in range(0, in_h, self.band_rows):
            if is_cancelled and is_cancelled():
                raise InterruptedError("Upscaling cancelled by user.")
            y1 = min(y0 + self.band_rows, in_h)
            slice_start = max(0, y0 - self.band_halo)
            slice_end = min(in_h, y1 + self.band_halo)

            band_tensor = self._upscale_2x_pass(
                input_tensor[:, :, slice_start:slice_end, :],
                progress_callback=None,
                is_cancelled=is_cancelled,
                engine=engine,
            )

            crop_start = (y0 - slice_start) * 2
            crop_end = crop_start + (y1 - y0) * 2
            band_pil = nchw_tensor_to_pil(
                band_tensor[:, :, crop_start:crop_end, :], alpha_image=None
            )
            del band_tensor
            gc.collect()

            canvas[y0 * 2 : y1 * 2] = np.asarray(band_pil)
            del band_pil

            if progress_callback:
                progress_callback(y1, in_h)

        result = Image.fromarray(canvas, mode="RGB")
        del canvas
        return result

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
            result_pil = None
            if scale_factor in (4, 5):
                # Explicit garbage collection before pass 2
                del tensor
                gc.collect()

                def pass2_progress(curr, total):
                    if progress_callback:
                        progress_callback(curr, total, 2, total_passes)

                pass2_pixels = tensor_pass1.shape[2] * tensor_pass1.shape[3]
                if pass2_pixels > self.band_threshold_pixels:
                    # Large final pass: banded stitching bounds peak memory.
                    logger.info(
                        f"Banded pass 2 for {pass2_pixels / 1e6:.1f} MP intermediate"
                    )
                    result_pil = self._upscale_2x_pass_banded(
                        tensor_pass1,
                        progress_callback=pass2_progress,
                        is_cancelled=is_cancelled,
                        engine=self.engine_pass2,
                    )
                    del tensor_pass1
                else:
                    final_tensor = self._upscale_2x_pass(
                        tensor_pass1,
                        progress_callback=pass2_progress,
                        is_cancelled=is_cancelled,
                        engine=self.engine_pass2,
                    )
                    del tensor_pass1
            else:
                final_tensor = tensor_pass1

            if result_pil is None:
                # Convert back to PIL without alpha; the alpha channel is resized
                # exactly once (below) straight to the final size, instead of
                # being resized to 4x here and again to 5x by the final resample.
                result_pil = nchw_tensor_to_pil(final_tensor, alpha_image=None)
                del final_tensor
            gc.collect()

            if scale_factor == 5:
                # Two neural passes have produced 4x. Cover the remaining 1.25x
                # with one high-quality Lanczos resample (alpha included).
                if is_cancelled and is_cancelled():
                    raise InterruptedError("Upscaling cancelled by user.")
                target_size = (image.width * scale_factor, image.height * scale_factor)
                logger.info(
                    f"Final 1.25x resample ({self.final_resampler}): "
                    f"{result_pil.size} -> {target_size}"
                )
                result_pil = result_pil.resize(target_size, self.final_resampler)

            if alpha_image is not None:
                resized_alpha = alpha_image.resize(
                    result_pil.size, resample=Image.Resampling.LANCZOS
                )
                if result_pil.mode == "RGB":
                    r, g, b = result_pil.split()
                    result_pil = Image.merge("RGBA", (r, g, b, resized_alpha))
                elif result_pil.mode == "RGBA":
                    r, g, b, _ = result_pil.split()
                    result_pil = Image.merge("RGBA", (r, g, b, resized_alpha))

            return result_pil

        finally:
            gc.collect()

    def close(self):
        """Releases underlying ONNX inference resources."""
        closed = set()
        for engine in (getattr(self, "engine", None), getattr(self, "engine_pass2", None)):
            if engine is not None and id(engine) not in closed:
                engine.close()
                closed.add(id(engine))
