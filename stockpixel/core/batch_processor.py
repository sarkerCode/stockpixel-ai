"""Batch processing coordinator managing batch configuration and worker lifecycle."""

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

from stockpixel.config import (
    DEFAULT_JPEG_QUALITY,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_OUTPUT_FORMAT,
    DEFAULT_PROCESSING_MODE,
    DEFAULT_TILE_PAD,
    DEFAULT_TILE_SIZE,
    DEFAULT_UPSCALE_FACTOR,
)
from stockpixel.core.queue_manager import ImageItem
from stockpixel.core.worker import BatchWorker


@dataclass
class BatchConfig:
    """Configuration options for a batch upscaling execution."""

    scale_factor: int = DEFAULT_UPSCALE_FACTOR
    output_format: str = DEFAULT_OUTPUT_FORMAT
    output_dir: Path = DEFAULT_OUTPUT_DIR
    save_in_source_folder: bool = True
    mode: str = DEFAULT_PROCESSING_MODE
    model_name: Optional[str] = None
    clean_background: bool = True
    tile_size: int = DEFAULT_TILE_SIZE
    tile_overlap: int = DEFAULT_TILE_PAD
    jpeg_quality: int = DEFAULT_JPEG_QUALITY
    pass_models: Optional[Tuple[str, str]] = None
    allow_below_min_mp: bool = False


class BatchProcessor:
    """Coordinator for orchestrating batch upscaling tasks."""

    def __init__(self, config: Optional[BatchConfig] = None):
        self.config = config or BatchConfig()
        self._active_worker: Optional[BatchWorker] = None

    def create_worker(
        self,
        items: List[Tuple[int, ImageItem]],
        config: Optional[BatchConfig] = None,
        parent=None,
    ) -> BatchWorker:
        """Creates and configures a BatchWorker QThread instance.

        Args:
            items: Indexed pending items to process.
            config: Optional override configuration.
            parent: Optional QObject parent.

        Returns:
            BatchWorker: Ready-to-start worker thread.
        """
        cfg = config or self.config
        worker = BatchWorker(
            items=items,
            scale_factor=cfg.scale_factor,
            output_format=cfg.output_format,
            output_dir=cfg.output_dir,
            save_in_source_folder=cfg.save_in_source_folder,
            mode=cfg.mode,
            model_name=cfg.model_name,
            clean_background=cfg.clean_background,
            tile_size=cfg.tile_size,
            tile_overlap=cfg.tile_overlap,
            jpeg_quality=cfg.jpeg_quality,
            pass_models=cfg.pass_models,
            allow_below_min_mp=cfg.allow_below_min_mp,
            parent=parent,
        )
        self._active_worker = worker
        return worker

    @property
    def active_worker(self) -> Optional[BatchWorker]:
        """Returns the currently active worker if one exists."""
        return self._active_worker
