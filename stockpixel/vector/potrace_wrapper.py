"""Potrace vector tracing engine wrapping potracer for bitmap-to-vector path generation."""

from dataclasses import dataclass, field
from typing import List, Union
import cv2
import numpy as np
import potrace
from PIL import Image

from stockpixel.utils.logger import logger
from stockpixel.vector.binarizer import prepare_binary_bitmap


@dataclass
class VectorTraceResult:
    """Holds vector tracing results including paths, geometry, and SVG representations."""

    width: int
    height: int
    curves: list
    curve_count: int
    segment_count: int
    path_d: str
    svg_data: str

    @property
    def summary_str(self) -> str:
        return f"{self.curve_count} paths, {self.segment_count} segments ({self.width} × {self.height})"


class PotraceTracer:
    """Vector tracing engine that transforms raster line art into smooth Bezier vector paths."""

    @classmethod
    def trace(
        cls,
        image: Image.Image,
        threshold: int = 128,
        turdsize: int = 2,
        alphamax: float = 1.0,
        opticurve: bool = True,
        opttolerance: float = 0.2,
        use_otsu: bool = False,
        invert: bool = False,
    ) -> VectorTraceResult:
        """Traces a raster image and generates continuous Bezier vector paths.

        Args:
            image: Input PIL Image (RGB, RGBA, L, etc.).
            threshold: Grayscale binarization threshold (0-255).
            turdsize: Despeckle threshold (suppress noise speckles smaller than N pixels).
            alphamax: Corner threshold parameter (0.0 = sharp corners, 1.0+ = smoother curves).
            opticurve: Curve optimization to reduce redundant Bezier segments.
            opttolerance: Curve optimization tolerance.
            use_otsu: Automatic Otsu threshold calculation.
            invert: Invert foreground and background.

        Returns:
            VectorTraceResult: Vectorized paths and SVG string.
        """
        width, height = image.size

        # 1. Prepare 1-bit binary bitmap
        mask, binary_preview, actual_threshold = prepare_binary_bitmap(
            image=image,
            threshold=threshold,
            invert=invert,
            use_otsu=use_otsu,
        )

        # 2. Fast OpenCV noise suppression to prevent pure-Python potracer loop stalls
        if turdsize >= 2 and min(width, height) > 100:
            uint8_fg = mask.astype(np.uint8) * 255
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
            cleaned_fg = cv2.morphologyEx(uint8_fg, cv2.MORPH_OPEN, kernel) > 128
            preview_arr = np.full((height, width), 255, dtype=np.uint8)
            preview_arr[cleaned_fg] = 0
            trace_image = Image.fromarray(preview_arr, mode="L").convert("1")
        else:
            trace_image = binary_preview

        # 3. Run Potrace vector tracing
        bmp = potrace.Bitmap(trace_image)
        path = bmp.trace(
            turdsize=turdsize,
            alphamax=alphamax,
            opticurve=opticurve,
            opttolerance=opttolerance,
        )

        # 3. Construct SVG path description string (d="...")
        svg_commands: List[str] = []
        total_segments = 0

        for curve in path:
            start = curve.start_point
            svg_commands.append(f"M {start.x:.2f} {start.y:.2f}")

            for seg in curve:
                total_segments += 1
                if isinstance(seg, potrace.BezierSegment):
                    svg_commands.append(
                        f"C {seg.c1.x:.2f} {seg.c1.y:.2f} "
                        f"{seg.c2.x:.2f} {seg.c2.y:.2f} "
                        f"{seg.end_point.x:.2f} {seg.end_point.y:.2f}"
                    )
                elif isinstance(seg, potrace.CornerSegment):
                    svg_commands.append(
                        f"L {seg.c.x:.2f} {seg.c.y:.2f} "
                        f"L {seg.end_point.x:.2f} {seg.end_point.y:.2f}"
                    )

            svg_commands.append("Z")

        path_d = " ".join(svg_commands)

        # 4. Generate standalone SVG document
        svg_data = (
            f'<?xml version="1.0" encoding="UTF-8"?>\n'
            f'<svg xmlns="http://www.w3.org/2000/svg" '
            f'viewBox="0 0 {width} {height}" width="{width}" height="{height}">\n'
            f'  <path d="{path_d}" fill="#000000" fill-rule="evenodd" stroke="none"/>\n'
            f'</svg>'
        )

        logger.info(
            f"Vector tracing complete: {len(path)} curves, {total_segments} segments, "
            f"size={width}x{height}, threshold={actual_threshold}"
        )

        return VectorTraceResult(
            width=width,
            height=height,
            curves=list(path),
            curve_count=len(path),
            segment_count=total_segments,
            path_d=path_d,
            svg_data=svg_data,
        )
