"""Full-color vector tracing for flat-color artwork (clipart, stickers, illustrations).

Uses median-cut color quantization, then traces each color region with Potrace into
genuine Bezier paths. Exports multi-color EPS/SVG with zero embedded raster data.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple
import numpy as np
import potrace
from PIL import Image

from stockpixel.utils.logger import logger
from stockpixel.vector.potrace_wrapper import MAX_TRACE_DIMENSION


@dataclass
class ColorVectorLayer:
    """One traced color region of the artwork."""

    color: Tuple[int, int, int]
    area: int
    curve_count: int
    segment_count: int
    path_d: str
    ps_commands: List[str] = field(default_factory=list)


@dataclass
class ColorVectorResult:
    """Complete multi-color vector trace result."""

    width: int
    height: int
    layers: List[ColorVectorLayer]
    scale_factor: float
    svg_data: str

    @property
    def summary_str(self) -> str:
        curves = sum(layer.curve_count for layer in self.layers)
        return f"{len(self.layers)} colors, {curves} paths ({self.width} × {self.height})"

    @property
    def color_count(self) -> int:
        return len(self.layers)

    @property
    def segment_count(self) -> int:
        return sum(layer.segment_count for layer in self.layers)


def trace_color(
    image: Image.Image,
    max_colors: int = 8,
    turdsize: int = 2,
    alphamax: float = 1.0,
    opticurve: bool = True,
    opttolerance: float = 0.2,
) -> ColorVectorResult:
    """Traces a color image into layered Bezier paths, one per quantized color.

    Args:
        image: Source PIL image (RGB/RGBA).
        max_colors: Maximum number of quantized color layers (2-16).
        turdsize: Potrace despeckle threshold.
        alphamax: Corner smoothness.
        opticurve: Enable curve optimization.
        opttolerance: Curve optimization tolerance.

    Returns:
        ColorVectorResult: Ordered color layers plus standalone SVG data.
    """
    width, height = image.size
    working = image.convert("RGB")
    if image.mode == "RGBA":
        # Transparent areas become a clean white background, never a color layer.
        white = Image.new("RGB", image.size, (255, 255, 255))
        white.paste(working, mask=image.getchannel("A"))
        working = white

    scale_factor = 1.0
    if max(width, height) > MAX_TRACE_DIMENSION:
        scale_factor = MAX_TRACE_DIMENSION / max(width, height)
        working = working.resize(
            (max(1, round(width * scale_factor)), max(1, round(height * scale_factor))),
            Image.Resampling.LANCZOS,
        )
        logger.info(f"Color tracing downsample: {width}x{height} -> {working.size}")

    work_w, work_h = working.size
    max_colors = max(2, min(16, int(max_colors)))
    quantized = working.quantize(
        colors=max_colors, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE
    )
    palette = quantized.getpalette() or []
    palette_colors = [
        tuple(palette[i * 3 : i * 3 + 3])
        for i in range(max_colors)
        if len(palette) >= i * 3 + 3
    ]
    arr = np.asarray(quantized)

    bucket_areas = [
        (int(np.count_nonzero(arr == idx)), idx) for idx in range(len(palette_colors))
    ]
    bucket_areas = [item for item in bucket_areas if item[0] > 0]
    bucket_areas.sort(reverse=True)  # Largest regions first (background at bottom).

    min_area = max(4, int(work_w * work_h * 0.0002))

    def mapped(point) -> Tuple[float, float]:
        return point.x / scale_factor, point.y / scale_factor

    layers: List[ColorVectorLayer] = []
    for area, idx in bucket_areas:
        if area < min_area:
            continue

        preview = np.full((work_h, work_w), 255, dtype=np.uint8)
        preview[arr == idx] = 0
        bitmap = potrace.Bitmap(Image.fromarray(preview, mode="L").convert("1"))
        path = bitmap.trace(
            turdsize=turdsize,
            alphamax=alphamax,
            opticurve=opticurve,
            opttolerance=opttolerance,
        )

        svg_commands: List[str] = []
        ps_commands: List[str] = []
        segment_count = 0

        for curve in path:
            sx, sy = mapped(curve.start_point)
            svg_commands.append(f"M {sx:.2f} {sy:.2f}")
            ps_commands.append(f"{sx:.3f} {sy:.3f} m")

            for seg in curve:
                segment_count += 1
                if isinstance(seg, potrace.BezierSegment):
                    c1x, c1y = mapped(seg.c1)
                    c2x, c2y = mapped(seg.c2)
                    ex, ey = mapped(seg.end_point)
                    svg_commands.append(
                        f"C {c1x:.2f} {c1y:.2f} {c2x:.2f} {c2y:.2f} {ex:.2f} {ey:.2f}"
                    )
                    ps_commands.append(
                        f"{c1x:.3f} {c1y:.3f} {c2x:.3f} {c2y:.3f} {ex:.3f} {ey:.3f} c"
                    )
                elif isinstance(seg, potrace.CornerSegment):
                    cx, cy = mapped(seg.c)
                    ex, ey = mapped(seg.end_point)
                    svg_commands.append(f"L {cx:.2f} {cy:.2f} L {ex:.2f} {ey:.2f}")
                    ps_commands.append(f"{cx:.3f} {cy:.3f} l {ex:.3f} {ey:.3f} l")

            svg_commands.append("Z")
            ps_commands.append("h")

        if not svg_commands:
            continue

        layers.append(
            ColorVectorLayer(
                color=palette_colors[idx],
                area=area,
                curve_count=len(path),
                segment_count=segment_count,
                path_d=" ".join(svg_commands),
                ps_commands=ps_commands,
            )
        )

    svg_parts = [
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}">'
    ]
    for layer in layers:
        r, g, b = layer.color
        svg_parts.append(
            f'<path d="{layer.path_d}" fill="#{r:02X}{g:02X}{b:02X}" '
            f'fill-rule="evenodd" stroke="none"/>'
        )
    svg_parts.append("</svg>")
    svg_data = "\n".join(svg_parts)

    logger.info(
        f"Color vector tracing complete: {len(layers)} layers, "
        f"{sum(l.curve_count for l in layers)} paths, {width}x{height}"
    )
    return ColorVectorResult(
        width=width,
        height=height,
        layers=layers,
        scale_factor=scale_factor,
        svg_data=svg_data,
    )


class ColorVectorExporter:
    """Exports layered color vectors to True Vector EPS and SVG files."""

    @classmethod
    def export_eps(
        cls, result: ColorVectorResult, output_path: Path, title: str | None = None
    ) -> Path:
        """Writes a multi-color PostScript EPS containing only Bezier vector paths."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if output_path.suffix.lower() != ".eps":
            output_path = output_path.with_suffix(".eps")

        doc_title = "".join(c if ord(c) < 128 else "_" for c in (title or output_path.stem))
        w, h = result.width, result.height

        body: List[str] = []
        for layer in result.layers:
            r, g, b = layer.color
            body.append(f"{r / 255.0:.4f} {g / 255.0:.4f} {b / 255.0:.4f} setrgbcolor")
            body.append("newpath")
            body.extend(layer.ps_commands)
            body.append("eofill")

        content = (
            f"%!PS-Adobe-3.0 EPSF-3.0\n"
            f"%%Creator: StockPixel AI Color Vector Converter\n"
            f"%%Title: {doc_title}\n"
            f"%%Pages: 1\n"
            f"%%BoundingBox: 0 0 {w} {h}\n"
            f"%%HiResBoundingBox: 0 0 {w} {h}\n"
            f"%%LanguageLevel: 2\n"
            f"%%EndComments\n"
            f"%%Page: 1 1\n"
            f"gsave\n"
            f"0 {h} translate\n"
            f"1 -1 scale\n"
            f"{chr(10).join(body)}\n"
            f"grestore\n"
            f"showpage\n"
            f"%%EOF\n"
        )
        output_path.write_text(content, encoding="utf-8")
        logger.info(f"Exported Color Vector EPS: {output_path.name}")
        return output_path

    @classmethod
    def export_svg(cls, result: ColorVectorResult, output_path: Path) -> Path:
        """Writes the standalone multi-color SVG document."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if output_path.suffix.lower() != ".svg":
            output_path = output_path.with_suffix(".svg")
        output_path.write_text(result.svg_data, encoding="utf-8")
        logger.info(f"Exported Color Vector SVG: {output_path.name}")
        return output_path
