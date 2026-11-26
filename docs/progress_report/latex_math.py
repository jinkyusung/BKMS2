"""Compile real LaTeX to cached vector paths with transparent PNG fallbacks."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", "/tmp/bkms2-matplotlib-cache")
support = str(HERE / "latex_support")
if support not in os.environ.get("TEXINPUTS", "").split(os.pathsep):
    os.environ["TEXINPUTS"] = support + os.pathsep + os.environ.get("TEXINPUTS", "")

import matplotlib
matplotlib.use("Agg")
from matplotlib import rc_context
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MplPath
from matplotlib.textpath import TextPath
from matplotlib.transforms import Affine2D

PREAMBLE = r"\usepackage{amsmath,amssymb,bm}\usepackage{sansmath}\sansmath"
ASSETS = HERE / "latex_assets"


@dataclass
class Equation:
    key: str
    tex: str
    size: float
    color: str
    width: float
    height: float
    path: MplPath

    @property
    def svg_file(self):
        return ASSETS / f"{self.key}.svg"

    @property
    def png_file(self):
        return ASSETS / f"{self.key}.png"

    def svg_path(self):
        pieces = []
        commands = {MplPath.MOVETO: "M", MplPath.LINETO: "L",
                    MplPath.CURVE3: "Q", MplPath.CURVE4: "C"}
        for values, code in self.path.iter_segments(curves=True, simplify=False):
            if code == MplPath.CLOSEPOLY:
                pieces.append("Z")
            elif code in commands:
                pieces.append(commands[code] + " ".join(f"{v:.5f}" for v in values))
        return " ".join(pieces)

    def save(self):
        import html
        ASSETS.mkdir(exist_ok=True)
        svg = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.width:.6f}" '
            f'height="{self.height:.6f}" viewBox="0 0 {self.width:.6f} {self.height:.6f}">'
            f'<title>{html.escape(self.tex)}</title>'
            f'<path d="{self.svg_path()}" fill="#{self.color}"/></svg>'
        )
        self.svg_file.write_text(svg, encoding="utf-8")
        # PowerPoint uses SVG when supported and this 6x PNG as its fallback.
        dpi = 120
        fig = Figure(figsize=(self.width / dpi, self.height / dpi), dpi=dpi * 6)
        FigureCanvasAgg(fig)
        ax = fig.add_axes((0, 0, 1, 1), xlim=(0, self.width), ylim=(self.height, 0))
        ax.set_axis_off()
        ax.add_patch(PathPatch(self.path, facecolor="#" + self.color, edgecolor="none"))
        fig.savefig(self.png_file, dpi=dpi * 6, transparent=True)


_CACHE: dict[tuple, Equation] = {}


def equation(tex, size=28, color="000000"):
    tex = tex.strip()
    if tex.startswith("$") and tex.endswith("$"):
        tex = tex[1:-1]
    cache_key = PREAMBLE, tex, float(size), color
    if cache_key in _CACHE:
        return _CACHE[cache_key]
    with rc_context({"text.usetex": True, "text.latex.preamble": PREAMBLE}):
        path = TextPath((0, 0), "$" + tex + "$", size=size, usetex=True)
    bounds = path.get_extents()
    pad = 1.3
    transform = (Affine2D().translate(-bounds.x0, -bounds.y0).scale(1, -1)
                 .translate(pad, bounds.height + pad))
    path = path.transformed(transform)
    key = "latex_" + hashlib.sha256(repr(cache_key).encode()).hexdigest()[:16]
    result = Equation(key, tex, size, color,
                      bounds.width + 2 * pad, bounds.height + 2 * pad, path)
    result.save()
    _CACHE[cache_key] = result
    return result


def write_source(slides, path):
    lines = [r"\documentclass{article}", PREAMBLE,
             r"\begin{document}",
             "% These expressions are compiled with LaTeX and inserted as SVG.",
             "% Position and styling are defined in paper_layouts.py."]
    for slide in slides:
        lines.append(r"\section*{Slide " + str(slide.page) + "}")
        seen = set()
        for op in slide.ops:
            if op["kind"] != "math" or op["equation"].tex in seen:
                continue
            eq = op["equation"]
            seen.add(eq.tex)
            lines.extend([f"% {eq.key}", r"\[", eq.tex, r"\]"])
    lines.append(r"\end{document}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
