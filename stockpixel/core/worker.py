"""Background QThread worker for sequential image upscaling batch execution."""

import gc
from pathlib import Path
from typing import List, Optional, Tuple
from PySide6.QtCore import QThread, Signal
from PIL import Image

from stockpixel.config import (
    DEFAULT_JPEG_QUALITY,
    DEFAULT_PROCESSING_MODE,
    DEFAULT_TILE_PAD,
    DEFAULT_TILE_SIZE,
    FINAL_RESAMPLER_5X,
    MODE_PRESETS,
    MODE_LINE_ART,
    MODE_SILHOUETTE,
    OUTPUT_PRESET_JPG_TO_JPG_5X,
    OUTPUT_PRESET_PNG_TO_PNG_5X,
    PRESET_JPG_PASS_MODELS,
    PRESET_PNG_PASS_MODELS,
    STOCK_MAX_MB,
    UPSCALED_FOLDER_NAME,
)
from stockpixel.core.exporter import ImageExporter
from stockpixel.core.preflight import evaluate_preflight, plan_stock_output
from stockpixel.core.queue_manager import ImageItem, ItemStatus
from stockpixel.engine.image_utils import load_image
from stockpixel.engine.post_process import apply_mode_post_processing
from stockpixel.engine.waifu2x import Waifu2xUpscaler
from stockpixel.utils.logger import logger


class BatchWorker(QThread):
    """QThread worker executing sequential image upscaling in the background.

    Keeps the PySide6 UI responsive at 60 FPS, processes images strictly one by one,
    supports tile progress updates, safe cancellation, and error isolation.
    """

    # Signals
    item_started = Signal(int, str)  # row_index, filename
    tile_progress = Signal(int, int, str)  # current_tile, total_tiles, stage_msg
    item_fraction = Signal(int, float)  # row_index, 0..1 fraction of this item
    item_completed = Signal(int, list)  # row_index, list of saved Path strings
    item_failed = Signal(int, str)  # row_index, error_message
    batch_progress = Signal(int, int, int, int)  # processed, total, completed, failed
    batch_finished = Signal(int, int, int)  # total, completed, failed
    cancelled = Signal()

    def __init__(
        self,
        items: List[Tuple[int, ImageItem]],
        scale_factor: int = 2,
        output_format: str = "PNG",
        output_dir: Optional[Path] = None,
        save_in_source_folder: bool = True,
        mode: str = DEFAULT_PROCESSING_MODE,
        model_name: Optional[str] = None,
        clean_background: bool = True,
        tile_size: int = DEFAULT_TILE_SIZE,
        tile_overlap: int = DEFAULT_TILE_PAD,
        jpeg_quality: int = DEFAULT_JPEG_QUALITY,
        pass_models: Optional[Tuple[str, str]] = None,
        allow_below_min_mp: bool = False,
        parent=None,
    ):
        """Initializes the BatchWorker.

        Args:
            items: Indexed list of tuples (row_index, ImageItem) to process.
            scale_factor: Multiplier (2 or 4).
            output_format: Destination format ('JPG', 'PNG', 'JPG + PNG').
            output_dir: Destination folder path.
            save_in_source_folder: If True, save each image into its own source directory.
            mode: Processing mode ('Line Art', 'Silhouette', 'Illustration').
            model_name: Optional override for ONNX model name.
            clean_background: Whether to apply background purification.
            tile_size: Tile dimension for CPU inference.
            tile_overlap: Tile overlap border.
            jpeg_quality: Quality for JPEG compression (1-100).
            parent: Optional QObject parent.
        """
        super().__init__(parent)
        self.items = items
        self.scale_factor = scale_factor
        self.output_format = output_format
        self.output_dir = Path(output_dir) if output_dir else Path.cwd()
        self.save_in_source_folder = save_in_source_folder
        self.mode = mode
        self.clean_background = clean_background

        if not model_name:
            # Lowest precedence: mode default (see ModePreset in config.py).
            mode_preset = MODE_PRESETS.get(mode)
            self.model_name = (
                "noise1_scale2x"
                if mode_preset is None or mode_preset.denoise_default
                else "scale2x"
            )
        else:
            self.model_name = model_name

        self.tile_size = tile_size
        self.tile_overlap = tile_overlap
        self.jpeg_quality = jpeg_quality
        self.pass_models = tuple(pass_models) if pass_models else None
        self.allow_below_min_mp = allow_below_min_mp

        self._is_cancelled: bool = False

    def cancel(self):
        """Requests cooperative cancellation of the running batch."""
        self._is_cancelled = True
        logger.info("Batch cancellation requested by user.")

    def is_cancelled(self) -> bool:
        """Returns True if user has requested batch cancellation."""
        return self._is_cancelled

    def run(self):
        """Executes the sequential batch processing loop."""
        total_items = len(self.items)
        completed_count = 0
        failed_count = 0
        processed_count = 0

        logger.info(
            f"Starting batch worker: {total_items} items, {self.scale_factor}x, "
            f"format={self.output_format}, dir={self.output_dir}"
        )

        upscaler: Optional[Waifu2xUpscaler] = None

        try:
            # Initialize AI upscaler once for the entire batch
            try:
                # Same-format 5x presets carry a measured per-pass model policy.
                effective_pass_models = self.pass_models
                fmt_upper = str(self.output_format).upper().strip()
                if not effective_pass_models:
                    if fmt_upper == OUTPUT_PRESET_JPG_TO_JPG_5X:
                        effective_pass_models = PRESET_JPG_PASS_MODELS
                    elif fmt_upper == OUTPUT_PRESET_PNG_TO_PNG_5X:
                        effective_pass_models = PRESET_PNG_PASS_MODELS

                if effective_pass_models:
                    upscaler = Waifu2xUpscaler(
                        model_name=effective_pass_models[0],
                        pass_model_name=effective_pass_models[1],
                        tile_size=self.tile_size,
                        tile_overlap=self.tile_overlap,
                        final_resampler=FINAL_RESAMPLER_5X,
                    )
                else:
                    upscaler = Waifu2xUpscaler(
                        model_name=self.model_name,
                        tile_size=self.tile_size,
                        tile_overlap=self.tile_overlap,
                    )
            except Exception as e:
                logger.error(f"Failed to load AI model '{self.model_name}': {e}")
                for row_idx, item in self.items:
                    item.status = ItemStatus.FAILED
                    item.error_message = f"Model load error: {e}"
                    failed_count += 1
                    processed_count += 1
                    self.item_failed.emit(row_idx, item.error_message)
                    self.batch_progress.emit(
                        processed_count, total_items, completed_count, failed_count
                    )
                # batch_finished is emitted once by the finally block.
                return

            for row_idx, item in self.items:
                if self.is_cancelled():
                    logger.info("Batch processing cancelled before starting next item.")
                    break

                self.item_started.emit(row_idx, item.filename)
                item.status = ItemStatus.PROCESSING
                img: Optional[Image.Image] = None
                upscaled: Optional[Image.Image] = None

                try:
                    # 0. Pre-flight gate: reject ineligible files before any
                    # expensive inference work is spent on them.
                    eligible_items, issues = evaluate_preflight(
                        [(row_idx, item)],
                        self.scale_factor,
                        self.output_format,
                        allow_below_min_mp=self.allow_below_min_mp,
                    )
                    if not eligible_items:
                        reason = issues[0].reason if issues else "Failed pre-flight check."
                        raise ValueError(reason)

                    # 1. Load image and metadata
                    img, metadata = load_image(item.path)

                    # 2. Define tile progress callback
                    def on_tile_progress(
                        curr_tile: int, total_tiles: int, pass_idx: int, total_passes: int
                    ):
                        if total_passes > 1:
                            stage = f"Pass {pass_idx}/{total_passes} (Tile {curr_tile}/{total_tiles})"
                        else:
                            stage = f"Tile {curr_tile}/{total_tiles}"
                        self.tile_progress.emit(curr_tile, total_tiles, stage)
                        if total_tile_count > 0:
                            before = pass1_tile_count if pass_idx > 1 else 0
                            self.item_fraction.emit(
                                row_idx, min(1.0, (before + curr_tile) / total_tile_count)
                            )

                    # 3. AI Upscaling inference. Stock presets adapt the
                    # neural factor (5/4/2) so output fits <=70 MP / 10000px;
                    # huge inputs are pre-shrunk so intermediates stay bounded.
                    fmt_upper = str(self.output_format).upper().strip()
                    stock_plan = (
                        plan_stock_output(img.width, img.height)
                        if fmt_upper
                        in (OUTPUT_PRESET_JPG_TO_JPG_5X, OUTPUT_PRESET_PNG_TO_PNG_5X)
                        else None
                    )
                    effective_scale = self.scale_factor
                    upscale_input = img
                    if stock_plan is not None:
                        effective_scale = stock_plan.neural_factor
                        if stock_plan.preshrink_input:
                            pre_w = max(
                                1, round(stock_plan.target_width / stock_plan.neural_factor)
                            )
                            pre_h = max(
                                1, round(stock_plan.target_height / stock_plan.neural_factor)
                            )
                            if (pre_w, pre_h) != img.size:
                                upscale_input = img.resize(
                                    (pre_w, pre_h), Image.Resampling.LANCZOS
                                )
                        logger.info(
                            f"Stock plan for {item.filename}: neural "
                            f"{effective_scale}x -> target "
                            f"{stock_plan.target_width}x{stock_plan.target_height} "
                            f"({stock_plan.megapixels:.1f} MP)"
                        )

                    _step = self.tile_size - self.tile_overlap

                    def _tile_count(w: int, h: int) -> int:
                        return len(
                            Waifu2xUpscaler._tile_starts(w, self.tile_size, _step)
                        ) * len(Waifu2xUpscaler._tile_starts(h, self.tile_size, _step))

                    pass1_tile_count = _tile_count(upscale_input.width, upscale_input.height)
                    pass2_tile_count = (
                        _tile_count(upscale_input.width * 2, upscale_input.height * 2)
                        if effective_scale >= 4
                        else 0
                    )
                    total_tile_count = pass1_tile_count + pass2_tile_count

                    upscaled = upscaler.upscale(
                        image=upscale_input,
                        scale_factor=effective_scale,
                        progress_callback=on_tile_progress,
                        is_cancelled=self.is_cancelled,
                    )

                    if stock_plan is not None and upscaled.size != (
                        stock_plan.target_width,
                        stock_plan.target_height,
                    ):
                        upscaled = upscaled.resize(
                            (stock_plan.target_width, stock_plan.target_height),
                            Image.Resampling.LANCZOS,
                        )

                    # Check for cancellation before post-processing / exporting
                    if self.is_cancelled():
                        item.status = ItemStatus.CANCELLED
                        break

                    # 4. Mode-specific optimization (Silhouette, Line Art, Illustration)
                    upscaled = apply_mode_post_processing(
                        image=upscaled,
                        mode=self.mode,
                        clean_background=self.clean_background,
                    )

                    # 5. Export to disk (use image source folder if configured)
                    target_out_dir = (
                        item.path.parent / UPSCALED_FOLDER_NAME
                        if self.save_in_source_folder
                        else self.output_dir
                    )
                    target_out_dir.mkdir(parents=True, exist_ok=True)

                    saved_paths = ImageExporter.export_image(
                        image=upscaled,
                        original_path=item.path,
                        output_dir=target_out_dir,
                        output_format=self.output_format,
                        jpeg_quality=self.jpeg_quality,
                        metadata=metadata,
                    )

                    item.status = ItemStatus.COMPLETED
                    item.output_paths = saved_paths
                    item.error_message = ""
                    item.output_warnings = [
                        f"{p.name} exceeds {STOCK_MAX_MB:.0f} MB "
                        f"({p.stat().st_size / (1024 * 1024):.1f} MB) - kept for "
                        f"Dreamstime, too large for Adobe Stock."
                        for p in saved_paths
                        if p.exists() and p.stat().st_size > STOCK_MAX_MB * 1024 * 1024
                    ]
                    completed_count += 1
                    self.item_completed.emit(row_idx, [str(p) for p in saved_paths])
                    logger.info(f"Item completed ({row_idx}): {item.filename}")

                except InterruptedError:
                    item.status = ItemStatus.CANCELLED
                    logger.info(f"Inference interrupted for {item.filename}")
                    break

                except Exception as e:
                    item.status = ItemStatus.FAILED
                    item.error_message = str(e)
                    failed_count += 1
                    self.item_failed.emit(row_idx, str(e))
                    logger.error(f"Item failed ({row_idx}) {item.filename}: {e}", exc_info=True)

                finally:
                    # Explicit memory cleanup after every single image
                    if img is not None:
                        del img
                    if upscaled is not None:
                        del upscaled
                    gc.collect()

                    processed_count += 1
                    self.batch_progress.emit(
                        processed_count, total_items, completed_count, failed_count
                    )

        finally:
            if upscaler is not None:
                upscaler.close()
                del upscaler
                gc.collect()

            if self.is_cancelled():
                self.cancelled.emit()

            self.batch_finished.emit(total_items, completed_count, failed_count)
            logger.info(
                f"Batch worker finished. Total: {total_items}, "
                f"Completed: {completed_count}, Failed: {failed_count}"
            )
