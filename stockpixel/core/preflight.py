"""Pre-flight eligibility checks for same-format 5x batches.

This module is deliberately free of Qt and of the batch worker so the same
pure helper can be used by the UI (confirmation dialog) and by the worker
thread (authoritative re-check before any inference work starts).
"""

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

from stockpixel.config import (
    MICROSTOCK_MAX_DIMENSION,
    MICROSTOCK_MAX_MEGAPIXELS,
    MICROSTOCK_MIN_MEGAPIXELS,
    OUTPUT_PRESETS_5X,
)
from stockpixel.core.exporter import resolve_same_format
from stockpixel.core.queue_manager import ImageItem


@dataclass
class PreflightIssue:
    """One pre-flight finding for a queued item."""

    row_index: int
    item: ImageItem
    kind: str  # "hard" (never eligible) or "warning" (eligible only if confirmed)
    reason: str
    output_width: int
    output_height: int
    megapixels: float

    @property
    def eligible(self) -> bool:
        """Whether the item may proceed (warnings require confirmation)."""
        return self.kind == "warning"


def evaluate_preflight(
    items: List[Tuple[int, ImageItem]],
    scale_factor: int,
    output_format: str,
    allow_below_min_mp: bool = False,
) -> Tuple[List[Tuple[int, ImageItem]], List[PreflightIssue]]:
    """Splits queued items into eligible items and pre-flight issues.

    Hard rejects (>100 MP output, >12000px edge, same-format mismatch) are
    never eligible. Outputs below the 4 MP microstock minimum are warnings:
    eligible only when ``allow_below_min_mp`` is True (user confirmed in UI).

    Args:
        items: Indexed pending items.
        scale_factor: Upscale multiplier that will be applied.
        output_format: Requested output format or same-format 5x preset.
        allow_below_min_mp: Whether below-minimum warnings are accepted.

    Returns:
        Tuple of (eligible items, all issues including accepted warnings).
    """
    fmt_upper = str(output_format).upper().strip()
    is_preset = fmt_upper in OUTPUT_PRESETS_5X

    if not is_preset:
        # Manual formats keep the legacy behaviour: the Adobe size rules are
        # only enforced for the locked same-format 5x presets.
        return list(items), []

    eligible: List[Tuple[int, ImageItem]] = []
    issues: List[PreflightIssue] = []

    for row_idx, item in items:
        out_w = int(item.width) * int(scale_factor)
        out_h = int(item.height) * int(scale_factor)
        out_mp = (out_w * out_h) / 1_000_000.0

        def _issue(kind: str, reason: str) -> PreflightIssue:
            return PreflightIssue(
                row_index=row_idx,
                item=item,
                kind=kind,
                reason=reason,
                output_width=out_w,
                output_height=out_h,
                megapixels=out_mp,
            )

        if is_preset:
            try:
                resolve_same_format(Path(item.path), fmt_upper, item.image_format)
            except ValueError as exc:
                issues.append(_issue("hard", str(exc)))
                continue

        if out_mp > MICROSTOCK_MAX_MEGAPIXELS or max(out_w, out_h) > MICROSTOCK_MAX_DIMENSION:
            issues.append(
                _issue(
                    "hard",
                    f"Output {out_w}x{out_h} ({out_mp:.1f} MP) exceeds the "
                    f"{MICROSTOCK_MAX_MEGAPIXELS:.0f} MP / {MICROSTOCK_MAX_DIMENSION}px limit.",
                )
            )
            continue

        if out_mp < MICROSTOCK_MIN_MEGAPIXELS:
            issues.append(
                _issue(
                    "warning",
                    f"Output {out_w}x{out_h} ({out_mp:.2f} MP) is below the "
                    f"{MICROSTOCK_MIN_MEGAPIXELS:.1f} MP microstock minimum.",
                )
            )
            if allow_below_min_mp:
                eligible.append((row_idx, item))
            continue

        eligible.append((row_idx, item))

    return eligible, issues
