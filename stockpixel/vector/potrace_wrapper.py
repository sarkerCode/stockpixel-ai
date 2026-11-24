"""Potrace vector tracing engine wrapping potracer for bitmap-to-vector path generation."""

from dataclasses import dataclass
from typing import List, Tuple
import potrace
from PIL import Image

from stockpixel.utils.logger import logger
from stockpixel.vector.binarizer import prepare_binary_bitmap

# Pure-Python potracer becomes impractically slow on full-resolution upscaled artwork.
# Tracing is performed at a reduced working resolution and path coordinates are
# scaled back to the original image dimensions when building SVG / EPS output.
MAX_TRACE_DIMENSION = 2000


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
    scale_factor: float = 1.0

    @property
    def summary_str(self) -> str:
        return f"{self.curve_count} paths, {self.segment_count} segments ({self.width} × {self.height})"

    def scaled_point(self, point) -> Tuple[float, float]:
        """Maps a point traced at working resolution back to original image coordinates."""
        return point.x / self.scale_factor, point.y / self.scale_factor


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
        _, binary_preview, actual_threshold = prepare_binary_bitmap(
            image=image,
            threshold=threshold,
            invert=invert,
            use_otsu=use_otsu,
        )

        # 2. Downsample very large bitmaps to a practical tracing resolution.
        #    IMPORTANT: No morphological pre-filter is applied here. An earlier
        #    implementation used a 2x2 MORPH_OPEN for despeckling, which eroded
        #    1px-wide strokes entirely and produced EMPTY vector paths for line art.
        #    Potrace's own `turdsize` already suppresses speckles without erasing
        #    connected strokes, so the binary preview is passed through unchanged.
        trace_image = binary_preview
        scale_factor = 1.0
        if max(width, height) > MAX_TRACE_DIMENSION:
            scale_factor = MAX_TRACE_DIMENSION / max(width, height)
            working_w = max(1, round(width * scale_factor))
            working_h = max(1, round(height * scale_factor))
            scaled = binary_preview.convert("L").resize(
                (working_w, working_h), Image.Resampling.LANCZOS
            )
            trace_image = scaled.point(lambda value: 0 if value < 128 else 255).convert("1")
            logger.info(
                f"Downsampled bitmap for tracing: {width}x{height} -> "
                f"{working_w}x{working_h} (scale={scale_factor:.4f})"
            )

        # 3. Run Potrace vector tracing (native despeckle via turdsize)
        bmp = potrace.Bitmap(trace_image)
        path = bmp.trace(
            turdsize=turdsize,
            alphamax=alphamax,
            opticurve=opticurve,
            opttolerance=opttolerance,
        )

        # 4. Construct SVG path description string, scaling points back to original size
        def scaled_point(point) -> Tuple[float, float]:
            # Traced at working resolution; divide by the trace scale to return
            # to the original image coordinate space.
            return point.x / scale_factor, point.y / scale_factor

        svg_commands: List[str] = []
        total_segments = 0

        for curve in path:
            start_x, start_y = scaled_point(curve.start_point)
            svg_commands.append(f"M {start_x:.2f} {start_y:.2f}")

            for seg in curve:
                total_segments += 1
                if isinstance(seg, potrace.BezierSegment):
                    c1x, c1y = scaled_point(seg.c1)
                    c2x, c2y = scaled_point(seg.c2)
                    ex, ey = scaled_point(seg.end_point)
                    svg_commands.append(
                        f"C {c1x:.2f} {c1y:.2f} {c2x:.2f} {c2y:.2f} {ex:.2f} {ey:.2f}"
                    )
                elif isinstance(seg, potrace.CornerSegment):
                    cx, cy = scaled_point(seg.c)
                    ex, ey = scaled_point(seg.end_point)
                    svg_commands.append(f"L {cx:.2f} {cy:.2f} L {ex:.2f} {ey:.2f}")

            svg_commands.append("Z")

        path_d = " ".join(svg_commands)

        # 5. Generate standalone SVG document at the original image dimensions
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
            scale_factor=scale_factor,
        )
