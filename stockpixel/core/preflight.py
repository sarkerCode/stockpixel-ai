"""Pre-flight eligibility checks for same-format 5x batches.

This module is deliberately free of Qt and of the batch worker so the same
pure helper can be used by the UI (confirmation dialog) and by the worker
thread (authoritative re-check before any inference work starts).
"""

import math
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

from stockpixel.config import (
    MICROSTOCK_MIN_MEGAPIXELS,
    OUTPUT_PRESETS_5X,
    STOCK_MAX_EDGE,
    STOCK_MAX_MP,
)
from stockpixel.core.exporter import resolve_same_format
from stockpixel.core.queue_manager import ImageItem


@dataclass
class StockPlan:
    """Effective output plan for one stock-preset item."""

    neural_factor: int  # discrete ONNX factor actually run (5, 4 or 2)
    target_width: int
    target_height: int
    megapixels: float
    needs_resize: bool  # True when final size differs from neural output size
    preshrink_input: bool = False  # True only when desired scale < 2


def plan_stock_output(width: int, height: int) -> StockPlan:
    """Chooses the output size for a stock preset within 70 MP / 10000px.

    The desired scale is the largest that fits both ceilings (capped at 5x).
    A discrete neural factor near that scale does the AI work and a final
    Lanczos resize lands exactly on target — e.g. a 2752px-wide input runs
    4x neural then resizes to 10000px wide instead of dropping to 2x. Only
    when the desired scale is below 2x is the input pre-shrunk (so tensor
    intermediates stay bounded) before a single 2x neural pass.
    """
    w = max(1, int(width))
    h = max(1, int(height))
    max_pixels = STOCK_MAX_MP * 1_000_000

    desired = min(
        5.0,
        math.sqrt(max_pixels / float(w * h)),
        STOCK_MAX_EDGE / float(max(w, h)),
    )
    tw = max(1, int(w * desired))
    th = max(1, int(h * desired))

    if desired >= 5.0:
        neural = 5
    elif desired >= 4.5:
        neural = 5
    elif desired >= 3.0:
        neural = 4
    elif desired >= 2.0:
        neural = 2
    else:
        neural = 2

    return StockPlan(
        neural_factor=neural,
        target_width=tw,
        target_height=th,
        megapixels=(tw * th) / 1_000_000.0,
        needs_resize=(tw, th) != (w * neural, h * neural),
        preshrink_input=desired < 2.0,
    )


@dataclass
class PreflightIssue:
    """One pre-flight finding for a queued item."""

    row_index: int
    item: ImageItem
    kind: str  # "hard", "warning" (needs confirm) or "info" (adjustment notice)
    reason: str
    output_width: int
    output_height: int
    megapixels: float
    neural_factor: int = 5
    resized_to_fit: bool = False

    @property
    def eligible(self) -> bool:
        """Whether the item may proceed without extra confirmation."""
        return self.kind in ("warning", "info")


def evaluate_preflight(
    items: List[Tuple[int, ImageItem]],
    scale_factor: int,
    output_format: str,
    allow_below_min_mp: bool = False,
) -> Tuple[List[Tuple[int, ImageItem]], List[PreflightIssue]]:
    """Splits queued items into eligible items and pre-flight issues.

    Stock presets adapt the neural factor (5/4/2) so output always fits the
    common stock ceiling (<=70 MP, <=10000px); same-format mismatch is a hard
    reject. Outputs below the 4 MP microstock minimum are warnings: eligible
    only when ``allow_below_min_mp`` is True (user confirmed in UI). Items
    whose factor had to be reduced carry an "info" adjustment notice.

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
        plan = plan_stock_output(int(item.width), int(item.height))
        out_w, out_h = plan.target_width, plan.target_height
        out_mp = plan.megapixels

        def _issue(kind: str, reason: str) -> PreflightIssue:
            return PreflightIssue(
                row_index=row_idx,
                item=item,
                kind=kind,
                reason=reason,
                output_width=out_w,
                output_height=out_h,
                megapixels=out_mp,
                neural_factor=plan.neural_factor,
                resized_to_fit=plan.needs_resize,
            )

        if is_preset:
            try:
                resolve_same_format(Path(item.path), fmt_upper, item.image_format)
            except ValueError as exc:
                issues.append(_issue("hard", str(exc)))
                continue

        if plan.neural_factor < 5 or plan.needs_resize:
            if plan.needs_resize:
                detail = (
                    f"Large input: neural 2x then resized to fit "
                    f"{STOCK_MAX_MP:.0f} MP / {STOCK_MAX_EDGE}px ceiling"
                )
            else:
                detail = f"Large input: using {plan.neural_factor}x instead of 5x"
            issues.append(
                _issue(
                    "info",
                    f"{detail} — output {out_w}x{out_h} ({out_mp:.1f} MP).",
                )
            )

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
