"""Image queue state management, metadata extraction, validation, and deduplication."""

from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import List, Optional, Set, Tuple
from PIL import Image

from stockpixel.config import SUPPORTED_EXTENSIONS
from stockpixel.utils.logger import logger


class ItemStatus(StrEnum):
    """Queue item lifecycle states (values are the displayed strings)."""

    PENDING = "Pending"
    PROCESSING = "Processing..."
    COMPLETED = "Completed"
    FAILED = "Failed"
    CANCELLED = "Cancelled"


@dataclass
class ImageItem:
    """Represents a validated image queued for upscaling."""

    path: Path
    filename: str
    width: int
    height: int
    file_size_bytes: int
    image_format: str
    status: ItemStatus = ItemStatus.PENDING
    error_message: str = ""
    output_paths: List[Path] = field(default_factory=list)
    output_warnings: List[str] = field(default_factory=list)

    @property
    def dimensions_str(self) -> str:
        """Returns formatted dimensions string (e.g., '1200 x 800')."""
        return f"{self.width} × {self.height}"

    @property
    def preferred_output_path(self) -> Optional[Path]:
        """First existing processed output, or None if not processed yet."""
        for p in self.output_paths:
            if Path(p).exists():
                return Path(p)
        return None

    @property
    def file_size_str(self) -> str:
        """Returns human-readable file size (KB or MB)."""
        bytes_val = self.file_size_bytes
        if bytes_val < 1024:
            return f"{bytes_val} B"
        elif bytes_val < 1024 * 1024:
            return f"{bytes_val / 1024:.1f} KB"
        else:
            return f"{bytes_val / (1024 * 1024):.1f} MB"


class QueueManager:
    """Manages the list of queued images, handles deduplication, and performs file validation."""

    def __init__(self):
        self._items: List[ImageItem] = []
        self._path_set: Set[str] = set()

    @property
    def items(self) -> List[ImageItem]:
        """Returns a copy of the queued items."""
        return list(self._items)

    def __len__(self) -> int:
        return len(self._items)

    def validate_file(self, file_path: Path) -> Tuple[bool, Optional[ImageItem], str]:
        """Validates that a file exists, has a supported format, and is a valid image.

        Args:
            file_path: Absolute or relative Path to test.

        Returns:
            Tuple[bool, Optional[ImageItem], str]: (is_valid, item_or_none, reason_if_invalid)
        """
        try:
            resolved_path = file_path.resolve()
        except Exception as e:
            return False, None, f"Invalid path: {e}"

        if not resolved_path.is_file():
            return False, None, "File does not exist or is a directory."

        # Check extension
        ext = resolved_path.suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            return False, None, f"Unsupported format '{ext}'. Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"

        # Prevent duplicate entries
        if str(resolved_path) in self._path_set:
            return False, None, "File is already in the queue."

        # Validate image integrity without loading all pixel data into RAM
        try:
            file_size = resolved_path.stat().st_size
            if file_size == 0:
                return False, None, "File is empty (0 bytes)."

            with Image.open(resolved_path) as img:
                width, height = img.size
                img_format = img.format or ext.replace(".", "").upper()
                # O(1) EXIF orientation swap so displayed dims match load_image().
                try:
                    orientation = img.getexif().get(274, 1) or 1
                except Exception:
                    orientation = 1
                if orientation in (5, 6, 7, 8):
                    width, height = height, width

                if width <= 0 or height <= 0:
                    return False, None, "Invalid image dimensions (<= 0)."

            item = ImageItem(
                path=resolved_path,
                filename=resolved_path.name,
                width=width,
                height=height,
                file_size_bytes=file_size,
                image_format=img_format,
            )
            return True, item, ""

        except Exception as e:
            logger.warning(f"Validation failed for {resolved_path.name}: {e}")
            return False, None, f"Unreadable or corrupted image: {e}"

    def add_file(self, file_path: Path) -> Tuple[bool, Optional[ImageItem], str]:
        """Validates and adds an individual file to the queue."""
        is_valid, item, message = self.validate_file(file_path)
        if is_valid and item is not None:
            self._items.append(item)
            self._path_set.add(str(item.path))
            logger.info(f"Added to queue: {item.filename} ({item.dimensions_str})")
            return True, item, ""
        return False, None, message

    def add_files(self, file_paths: List[Path]) -> Tuple[List[ImageItem], List[Tuple[Path, str]]]:
        """Adds multiple files to the queue.

        Returns:
            Tuple[List[ImageItem], List[Tuple[Path, str]]]:
                (successfully_added_items, list_of_failed_files_with_reasons)
        """
        added = []
        failed = []

        for p in file_paths:
            success, item, reason = self.add_file(p)
            if success and item:
                added.append(item)
            else:
                failed.append((p, reason))

        return added, failed

    def add_directory(
        self, dir_path: Path, recursive: bool = False
    ) -> Tuple[List[ImageItem], List[Tuple[Path, str]]]:
        """Scans a directory for supported images and adds them to the queue."""
        if not dir_path.is_dir():
            return [], [(dir_path, "Not a directory.")]

        found_paths: List[Path] = []
        pattern = "**/*" if recursive else "*"
        for p in dir_path.glob(pattern):
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS:
                found_paths.append(p)

        found_paths.sort(key=lambda x: x.name.lower())
        return self.add_files(found_paths)

    def remove_at(self, index: int) -> Optional[ImageItem]:
        """Removes an item at the given index."""
        if 0 <= index < len(self._items):
            item = self._items.pop(index)
            self._path_set.discard(str(item.path))
            return item
        return None

    def remove_indices(self, indices: List[int]) -> List[ImageItem]:
        """Removes multiple items by index."""
        # Sort in reverse to remove without index shifting
        removed = []
        for idx in sorted(set(indices), reverse=True):
            item = self.remove_at(idx)
            if item:
                removed.append(item)
        return removed

    def clear(self):
        """Clears all items from the queue."""
        self._items.clear()
        self._path_set.clear()
        logger.info("Image queue cleared.")

    def get_pending_items(self) -> List[Tuple[int, ImageItem]]:
        """Returns indexed list of items that are in 'Pending' status."""
        return [
            (idx, item)
            for idx, item in enumerate(self._items)
            if item.status == ItemStatus.PENDING
        ]
