"""Adobe Illustrator-compatible True Vector EPS and SVG export engine.

Generates genuine PostScript Language Level 2/3 vector paths with mathematical
Bezier curves and even-odd fill rules for enclosed holes. Does NOT embed raster bitmaps.
"""

from pathlib import Path
from typing import List, Optional
import potrace

from stockpixel.utils.logger import logger
from stockpixel.vector.potrace_wrapper import VectorTraceResult


class EpsExporter:
    """Exports Potrace vector curves to Adobe Illustrator-compatible True Vector EPS and SVG."""

    @classmethod
    def export_eps(
        cls,
        trace_result: VectorTraceResult,
        output_path: Path,
        title: Optional[str] = None,
    ) -> Path:
        """Writes genuine PostScript 3.0 / Level 2 EPS with mathematical vector curves.

        Unlike raster EPS files that merely package a JPEG inside PostScript headers,
        this file contains genuine vector paths editable via Adobe Illustrator's
        Direct Selection Tool (A) and acceptable for microstock vector submissions.

        Args:
            trace_result: VectorTraceResult containing parsed Potrace curves.
            output_path: Destination file path ending with .eps.
            title: Optional document title.

        Returns:
            Path: Absolute path to the saved EPS file.
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        if output_path.suffix.lower() != ".eps":
            output_path = output_path.with_suffix(".eps")

        # Ensure ASCII-safe title for PostScript DSC comments
        raw_title = title or output_path.stem
        doc_title = "".join(c if ord(c) < 128 else "_" for c in raw_title)
        w = trace_result.width
        h = trace_result.height

        # Build PostScript vector path instructions
        ps_commands: List[str] = []

        for curve in trace_result.curves:
            start = curve.start_point
            ps_commands.append(f"{start.x:.3f} {start.y:.3f} m")

            for seg in curve:
                if isinstance(seg, potrace.BezierSegment):
                    ps_commands.append(
                        f"{seg.c1.x:.3f} {seg.c1.y:.3f} "
                        f"{seg.c2.x:.3f} {seg.c2.y:.3f} "
                        f"{seg.end_point.x:.3f} {seg.end_point.y:.3f} c"
                    )
                elif isinstance(seg, potrace.CornerSegment):
                    ps_commands.append(
                        f"{seg.c.x:.3f} {seg.c.y:.3f} l "
                        f"{seg.end_point.x:.3f} {seg.end_point.y:.3f} l"
                    )

            ps_commands.append("h")  # closepath

        paths_body = "\n".join(ps_commands)

        # Standard Illustrator-compatible EPS template
        eps_content = (
            f"%!PS-Adobe-3.0 EPSF-3.0\n"
            f"%%Creator: StockPixel AI True Vector EPS Converter\n"
            f"%%Title: {doc_title}\n"
            f"%%Pages: 1\n"
            f"%%BoundingBox: 0 0 {w} {h}\n"
            f"%%HiResBoundingBox: 0 0 {w} {h}\n"
            f"%%LanguageLevel: 2\n"
            f"%%EndComments\n"
            f"%%Page: 1 1\n"
            f"gsave\n"
            f"/m {{ moveto }} bind def\n"
            f"/l {{ lineto }} bind def\n"
            f"/c {{ curveto }} bind def\n"
            f"/h {{ closepath }} bind def\n"
            f"0 {h} translate\n"
            f"1 -1 scale\n"
            f"0 0 0 setrgbcolor\n"
            f"newpath\n"
            f"{paths_body}\n"
            f"eofill\n"
            f"grestore\n"
            f"showpage\n"
            f"%%EOF\n"
        )

        output_path.write_text(eps_content, encoding="utf-8")
        logger.info(
            f"Exported True Vector EPS: {output_path.name} "
            f"({w}x{h}, {trace_result.curve_count} paths, {trace_result.segment_count} segments)"
        )
        return output_path

    @classmethod
    def export_svg(
        cls,
        trace_result: VectorTraceResult,
        output_path: Path,
    ) -> Path:
        """Exports vector paths as a standalone SVG document.

        Args:
            trace_result: VectorTraceResult containing SVG data.
            output_path: Destination file path ending with .svg.

        Returns:
            Path: Absolute path to the saved SVG file.
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        if output_path.suffix.lower() != ".svg":
            output_path = output_path.with_suffix(".svg")

        output_path.write_text(trace_result.svg_data, encoding="utf-8")
        logger.info(f"Exported SVG: {output_path.name}")
        return output_path
