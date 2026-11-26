"""Draw paper-style slides as editable PowerPoint and standalone SVG/PNG/PDF.

The diagrams describe embedder/dataset.py and embedder/model.py in this repo.
The design follows architecture.pdf. Prose uses Pretendard; math is actual LaTeX.
Only the three assigned slide XML parts in the uploaded deck are replaced.
"""

from __future__ import annotations

import argparse
import copy
import html
import math
import re
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from lxml import etree as ET
from PIL import Image, ImageDraw, ImageFont
from latex_math import equation, write_source


ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
DEFAULT_INPUT = Path(
    "/home/jinkyusung/.paseo/uploads/"
    "upload_a3e3775f-72c3-4793-9b51-4000b0fe1452/"
    "(draft)Team_7_progress_report_v2.pptx"
)
W, H = 1600, 900
EMU = 7620
# Flat fills sampled from the supplied architecture.pdf. All diagram edges and
# arrows are black; color distinguishes states and operations, never panels.
BLUE = "97D2FB"
INK = "000000"
TEXT = "000000"
MUTED = "555555"
LINE = "000000"
PALE = "F2F2F2"
TRAIN = "E8E8E8"
TRAIN_EDGE = "000000"
VAL = "ECCBD9"
VAL_EDGE = "000000"
TEST = "97D2FB"
TEST_EDGE = "000000"
PAD = "FFFFFF"
PAD_EDGE = "999999"
PURPLE = "000000"
PURPLE_PALE = "ECCBD9"
GREEN = "C1DBB3"
TEAL = "83C5BE"
ORANGE = "FBD1A2"

NS = {
    "p": "http://schemas.openxmlformats.org/presentationml/2006/main",
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
    "asvg": "http://schemas.microsoft.com/office/drawing/2016/SVG/main",
}
FONT = str(OUT / "fonts" / "uploaded" / "Pretendard-Regular.ttf")
BOLD_FONT = str(OUT / "fonts" / "uploaded" / "Pretendard-Bold.ttf")
TITLE_FONT = str(OUT / "fonts" / "uploaded" / "Pretendard-ExtraBold.ttf")


def el(parent, tag, **attrs):
    prefix, local = tag.split(":")
    return ET.SubElement(
        parent, f"{{{NS[prefix]}}}{local}",
        {k: str(v) for k, v in attrs.items()},
    )


def fill(parent, color):
    if color:
        el(el(parent, "a:solidFill"), "a:srgbClr", val=color)
    else:
        el(parent, "a:noFill")


class Canvas:
    def __init__(self, page, title, subtitle):
        self.page = page
        self.ops = []
        self.text(44.4, 48, title, 50, "1A7BD3", True, w=1512,
                  family="Pretendard ExtraBold")
        if subtitle:
            self.text(65, 112, subtitle, 23, MUTED, w=1470)
        self.text(1450, 856, str(page), 15, MUTED, w=82, align="right")

    def rect(self, x, y, w, h, color="FFFFFF", edge=LINE, radius=0, lw=1.65,
             geometry="rect"):
        self.ops.append(dict(kind="rect", x=x, y=y, w=w, h=h,
                             color=color, edge=edge, radius=radius, lw=lw,
                             geometry=geometry))

    def text(self, x, y, text, size=25, color=TEXT, bold=False, w=None,
             align="left", line_height=None, family="Pretendard"):
        if "$" in str(text):
            self.richtext(x, y, str(text), size, color, bold, w, align, line_height)
            return
        lines = str(text).split("\n")
        font_path = TITLE_FONT if family == "Pretendard ExtraBold" else BOLD_FONT if bold else FONT
        font = ImageFont.truetype(font_path, size * 2)
        widest = max(font.getlength(line) / 2 for line in lines)
        if w is not None and widest > w + 1:
            raise ValueError(f"Text too wide on slide {self.page}: {text!r}: {widest} > {w}")
        self.ops.append(dict(kind="text", x=x, y=y, text=str(text), size=size,
                             color=color, bold=bold, w=w or widest + 5,
                             align=align, line_height=line_height or size * 1.23,
                             family=family))

    def math(self, x, y, tex, size=28, color=TEXT, w=None, h=None, align="left"):
        eq = equation(tex, size, color)
        if w is not None:
            if eq.width > w + 1:
                raise ValueError(f"Slide {self.page}: equation too wide: {tex}: {eq.width:.1f} > {w}")
            x += {"left": 0, "center": (w - eq.width) / 2, "right": w - eq.width}[align]
        if h is not None:
            if eq.height > h + 1:
                raise ValueError(f"Slide {self.page}: equation too tall: {tex}: {eq.height:.1f} > {h}")
            y += (h - eq.height) / 2
        self.ops.append(dict(kind="math", x=x, y=y, w=eq.width, h=eq.height, equation=eq))

    def richtext(self, x, y, text, size, color, bold, w, align, line_height):
        """Lay out Pretendard prose and actual LaTeX fragments on the same line."""
        font = ImageFont.truetype(BOLD_FONT if bold else FONT, size * 2)
        for row, line in enumerate(text.split("\n")):
            parts = [part for part in re.split(r"(\$[^$]+\$)", line) if part]
            widths = [equation(part, size, color).width if part.startswith("$")
                      else font.getlength(part) / 2 for part in parts]
            total = sum(widths)
            if w is not None and total > w + 1:
                raise ValueError(f"Slide {self.page}: mixed label too wide: {line}: {total:.1f} > {w}")
            dx = {"left": 0, "center": ((w or total) - total) / 2,
                  "right": (w or total) - total}[align]
            cursor = x + dx
            top = y + row * (line_height or size * 1.23)
            for part, width in zip(parts, widths):
                if part.startswith("$"):
                    eq = equation(part, size, color)
                    self.math(cursor, top + (size - eq.height) / 2, part, size, color)
                else:
                    self.text(cursor, top, part, size, color, bold, w=width + .5)
                cursor += width

    def path(self, points, color=INK, lw=1.8, arrow=True, dash=False):
        self.ops.append(dict(kind="path", points=points, color=color,
                             lw=lw, arrow=arrow, dash=dash))

    def box(self, x, y, w, h, text, color="FFFFFF", edge=LINE, size=25,
            text_color=INK, bold=False, radius=0):
        self.rect(x, y, w, h, color, edge, radius)
        if text.startswith("$") and text.endswith("$") and text.count("$") == 2:
            self.math(x + 5, y, text, size, text_color, w=w - 10, h=h, align="center")
            return
        lines = text.count("\n") + 1
        self.text(x + 5, y + (h - size * 1.23 * lines) / 2,
                  text, size, text_color, bold, w=w - 10, align="center")

    def token(self, x, y, text, role="train", w=65, h=48, size=24):
        color, edge, fg = {
            "train": (TRAIN, TRAIN_EDGE, INK),
            "val": (VAL, VAL_EDGE, INK),
            "test": (TEST, TEST_EDGE, INK),
            "pad": (PAD, PAD_EDGE, "888888"),
            "hidden": (PURPLE_PALE, INK, INK),
        }[role]
        self.box(x, y, w, h, text, color, edge, size, fg, False, 0)

    def person(self, x, y, label=None):
        self.rect(x + 11, y, 18, 18, INK, None, geometry="ellipse")
        self.rect(x, y + 22, 40, 25, INK, None, geometry="ellipse")
        self.rect(x, y + 34, 40, 13, INK, None)
        if label:
            self.text(x + 62, y + 10, label, 24, INK, w=120)

    def vector(self, x, y, color=VAL, cells=8, cell_w=22, cell_h=48):
        for i in range(cells):
            self.rect(x + i * cell_w, y, cell_w, cell_h, color, INK, lw=1.4)

    def bracket(self, x1, x2, y, label, size=22):
        self.path([(x1, y - 8), (x1, y), (x2, y), (x2, y - 8)], lw=1.5, arrow=False)
        self.text(x1 - 15, y + 9, label, size, INK, w=x2 - x1 + 30, align="center")

    def add(self, x, y, r=16):
        self.box(x - 26, y - 15, 52, 30, "Add", "FFFFFF", INK, 18,
                 INK, False, 6)

    def footer(self, text):
        self.text(72, 855, text, 18, MUTED, w=1360)

    def png(self, path):
        scale = 2
        im = Image.new("RGB", (W * scale, H * scale), "white")
        draw = ImageDraw.Draw(im)
        for op in self.ops:
            kind = op["kind"]
            if kind == "rect":
                x, y, w, h = [op[k] * scale for k in ("x", "y", "w", "h")]
                draw_shape = draw.ellipse if op["geometry"] == "ellipse" else draw.rounded_rectangle
                kwargs = {} if op["geometry"] == "ellipse" else {"radius": op["radius"] * scale}
                draw_shape(
                    (x, y, x + w, y + h), **kwargs,
                    fill="#" + op["color"] if op["color"] else None,
                    outline="#" + op["edge"] if op["edge"] else None,
                    width=max(1, round(op["lw"] * scale)),
                )
            elif kind == "text":
                font = ImageFont.truetype(
                    TITLE_FONT if op["family"] == "Pretendard ExtraBold" else BOLD_FONT if op["bold"] else FONT,
                    op["size"] * scale
                )
                for i, line in enumerate(op["text"].split("\n")):
                    width = font.getlength(line) / scale
                    dx = {"left": 0, "center": (op["w"] - width) / 2,
                          "right": op["w"] - width}[op["align"]]
                    draw.text(
                        ((op["x"] + dx) * scale,
                         (op["y"] + i * op["line_height"]) * scale),
                        line, fill="#" + op["color"], font=font, anchor="lt",
                    )
            elif kind == "math":
                asset = Image.open(op["equation"].png_file).convert("RGBA")
                asset = asset.resize((max(1, round(op["w"] * scale)),
                                      max(1, round(op["h"] * scale))), Image.Resampling.LANCZOS)
                im.paste(asset, (round(op["x"] * scale), round(op["y"] * scale)), asset)
            else:
                pts = [(x * scale, y * scale) for x, y in op["points"]]
                if op["dash"]:
                    for p1, p2 in zip(pts, pts[1:]):
                        length = math.dist(p1, p2)
                        for step in range(0, int(length), 15):
                            a, b = step / length, min(step + 8, length) / length
                            start = tuple(v + a * (u - v) for v, u in zip(p1, p2))
                            end = tuple(v + b * (u - v) for v, u in zip(p1, p2))
                            draw.line([start, end], fill="#" + op["color"],
                                      width=round(op["lw"] * scale))
                else:
                    draw.line(pts, fill="#" + op["color"],
                              width=round(op["lw"] * scale), joint="curve")
                if op["arrow"]:
                    x, y = pts[-1]
                    px, py = pts[-2]
                    angle = math.atan2(y - py, x - px)
                    length, half = 10 * scale, 4.5 * scale
                    bx, by = x - length * math.cos(angle), y - length * math.sin(angle)
                    draw.polygon([(x, y),
                                  (bx + half * math.sin(angle), by - half * math.cos(angle)),
                                  (bx - half * math.sin(angle), by + half * math.cos(angle))],
                                 fill="#" + op["color"])
        im.save(path)

    def svg(self, path):
        parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
                 '<rect width="1600" height="900" fill="white"/>',
                 '<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0L10 5L0 10Z" fill="context-stroke"/></marker></defs>']
        for op in self.ops:
            if op["kind"] == "rect":
                style = f'fill="#{op["color"]}" stroke="{("#" + op["edge"]) if op["edge"] else "none"}" stroke-width="{op["lw"]}"'
                if op["geometry"] == "ellipse":
                    parts.append(f'<ellipse cx="{op["x"] + op["w"] / 2}" cy="{op["y"] + op["h"] / 2}" rx="{op["w"] / 2}" ry="{op["h"] / 2}" {style}/>')
                else:
                    parts.append(f'<rect x="{op["x"]}" y="{op["y"]}" width="{op["w"]}" height="{op["h"]}" rx="{op["radius"]}" {style}/>')
            elif op["kind"] == "text":
                anchor = {"left": "start", "center": "middle", "right": "end"}[op["align"]]
                dx = {"left": 0, "center": op["w"] / 2, "right": op["w"]}[op["align"]]
                for i, line in enumerate(op["text"].split("\n")):
                    parts.append(f'<text x="{op["x"] + dx}" y="{op["y"] + op["size"] * .84 + i * op["line_height"]}" font-family="{op["family"]}, sans-serif" font-size="{op["size"]}" font-weight="{800 if op["family"] == "Pretendard ExtraBold" else 700 if op["bold"] else 400}" text-anchor="{anchor}" fill="#{op["color"]}">{html.escape(line)}</text>')
            elif op["kind"] == "math":
                eq = op["equation"]
                parts.append(f'<g transform="translate({op["x"]:.5f},{op["y"]:.5f})"><title>{html.escape(eq.tex)}</title><path d="{eq.svg_path()}" fill="#{eq.color}"/></g>')
            else:
                pts = " ".join(f"{x},{y}" for x, y in op["points"])
                dash = 'stroke-dasharray="8 6"' if op["dash"] else ""
                arrow = 'marker-end="url(#arrow)"' if op["arrow"] else ""
                parts.append(f'<polyline points="{pts}" fill="none" stroke="#{op["color"]}" stroke-width="{op["lw"]}" stroke-linejoin="round" {dash} {arrow}/>')
        parts.append("</svg>")
        path.write_text("\n".join(parts), encoding="utf-8")

    def ppt_xml(self, original, math_relationships):
        root = ET.fromstring(original)
        tree = root.find("p:cSld/p:spTree", NS)
        template_shapes = tree.findall("p:sp", NS)
        template_title = copy.deepcopy(template_shapes[0])
        template_number = copy.deepcopy(template_shapes[1])
        for child in list(tree)[2:]:
            tree.remove(child)
        for idx, op in enumerate(self.ops, 2):
            if op["kind"] == "math":
                eq = op["equation"]
                png_rid, svg_rid = math_relationships[eq.key]
                pic = el(tree, "p:pic")
                nv = el(pic, "p:nvPicPr")
                el(nv, "p:cNvPr", id=idx * 100, name=f"LaTeX {eq.key}", descr="$" + eq.tex + "$")
                el(el(nv, "p:cNvPicPr"), "a:picLocks", noChangeAspect="1")
                el(nv, "p:nvPr")
                image_fill = el(pic, "p:blipFill")
                blip = el(image_fill, "a:blip", **{f"{{{NS['r']}}}embed": png_rid})
                ext = el(el(blip, "a:extLst"), "a:ext", uri="{96DAC541-7B7A-43D3-8B79-37D633B846F1}")
                el(ext, "asvg:svgBlip", **{f"{{{NS['r']}}}embed": svg_rid})
                el(el(image_fill, "a:stretch"), "a:fillRect")
                sp = el(pic, "p:spPr")
                xf = el(sp, "a:xfrm")
                el(xf, "a:off", x=round(op["x"] * EMU), y=round(op["y"] * EMU))
                el(xf, "a:ext", cx=round(op["w"] * EMU), cy=round(op["h"] * EMU))
                el(el(sp, "a:prstGeom", prst="rect"), "a:avLst")
                continue
            if op["kind"] == "path":
                # Individual native connectors keep every segment editable.
                for j, (a, b) in enumerate(zip(op["points"], op["points"][1:])):
                    shape = el(tree, "p:cxnSp")
                    nv = el(shape, "p:nvCxnSpPr")
                    el(nv, "p:cNvPr", id=idx * 100 + j, name=f"Connector {idx}.{j}")
                    el(nv, "p:cNvCxnSpPr")
                    el(nv, "p:nvPr")
                    sp = el(shape, "p:spPr")
                    xf = el(sp, "a:xfrm", **({"flipH": "1"} if b[0] < a[0] else {}),
                            **({"flipV": "1"} if b[1] < a[1] else {}))
                    el(xf, "a:off", x=round(min(a[0], b[0]) * EMU), y=round(min(a[1], b[1]) * EMU))
                    el(xf, "a:ext", cx=round(abs(b[0] - a[0]) * EMU), cy=round(abs(b[1] - a[1]) * EMU))
                    el(el(sp, "a:prstGeom", prst="line"), "a:avLst")
                    ln = el(sp, "a:ln", w=round(op["lw"] * EMU))
                    fill(ln, op["color"])
                    if op["dash"]:
                        el(ln, "a:prstDash", val="dash")
                    if op["arrow"] and j == len(op["points"]) - 2:
                        el(ln, "a:tailEnd", type="triangle", w="sm", len="sm")
                continue
            shape = el(tree, "p:sp")
            nv = el(shape, "p:nvSpPr")
            el(nv, "p:cNvPr", id=idx * 100, name=f"{op['kind'].title()} {idx}")
            el(nv, "p:cNvSpPr", **({"txBox": "1"} if op["kind"] == "text" else {}))
            el(nv, "p:nvPr")
            sp = el(shape, "p:spPr")
            xf = el(sp, "a:xfrm")
            height = op.get("h", op.get("line_height", 0) * len(op.get("text", "").split("\n")) + 8)
            el(xf, "a:off", x=round(op["x"] * EMU), y=round(op["y"] * EMU))
            el(xf, "a:ext", cx=round(op["w"] * EMU), cy=round(height * EMU))
            geometry = "ellipse" if op.get("geometry") == "ellipse" else "roundRect" if op.get("radius") else "rect"
            geom = el(sp, "a:prstGeom", prst=geometry)
            av = el(geom, "a:avLst")
            if op.get("radius"):
                el(av, "a:gd", name="adj", fmla=f"val {round(op['radius'] / min(op['w'], height) * 100000)}")
            if op["kind"] == "rect":
                fill(sp, op["color"])
                ln = el(sp, "a:ln", w=round(op["lw"] * EMU))
                fill(ln, op["edge"])
            else:
                fill(sp, None)
                fill(el(sp, "a:ln"), None)
                body = el(shape, "p:txBody")
                props = el(body, "a:bodyPr", wrap="none", lIns="0", tIns="0", rIns="0", bIns="0", anchor="t")
                el(props, "a:noAutofit")
                el(body, "a:lstStyle")
                for line in op["text"].split("\n"):
                    para = el(body, "a:p")
                    ppr = el(para, "a:pPr", algn={"left": "l", "center": "ctr", "right": "r"}[op["align"]])
                    el(el(ppr, "a:lnSpc"), "a:spcPts", val=round(op["line_height"] * 60))
                    el(el(ppr, "a:spcAft"), "a:spcPts", val="0")
                    run = el(para, "a:r")
                    rpr = el(run, "a:rPr", lang="en-US", sz=round(op["size"] * 60), b="1" if op["bold"] else "0")
                    fill(rpr, op["color"])
                    el(rpr, "a:latin", typeface=op["family"])
                    el(rpr, "a:ea", typeface=op["family"])
                    el(rpr, "a:cs", typeface=op["family"])
                    el(run, "a:t").text = line
        # Preserve the source deck's exact title and slide-number formatting.
        template_title.find(".//a:t", NS).text = self.ops[0]["text"]
        tree.replace(tree[2], template_title)
        tree.replace(tree[3], template_number)
        return ET.tostring(root, encoding="UTF-8", xml_declaration=True, standalone=True)








def vector_pdf(slides, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.font_manager import FontProperties
    from matplotlib.patches import Ellipse, FancyBboxPatch, PathPatch
    from matplotlib.transforms import Affine2D

    matplotlib.rcParams["pdf.fonttype"] = 42
    with PdfPages(path) as pdf:
        for c in slides:
            fig = plt.figure(figsize=(13 + 1 / 3, 7.5))
            ax = fig.add_axes((0, 0, 1, 1), xlim=(0, W), ylim=(H, 0))
            ax.set_axis_off()
            for op in c.ops:
                if op["kind"] == "rect":
                    r = op["radius"]
                    style = dict(facecolor="#" + op["color"],
                                 edgecolor="#" + op["edge"] if op["edge"] else "none",
                                 linewidth=op["lw"] * .6, zorder=2)
                    if op["geometry"] == "ellipse":
                        ax.add_patch(Ellipse(
                            (op["x"] + op["w"] / 2, op["y"] + op["h"] / 2),
                            op["w"], op["h"], **style))
                    else:
                        ax.add_patch(FancyBboxPatch(
                            (op["x"], op["y"]), op["w"], op["h"],
                            boxstyle=f"round,pad=0,rounding_size={r}", **style))
                elif op["kind"] == "text":
                    dx = {"left": 0, "center": op["w"] / 2, "right": op["w"]}[op["align"]]
                    fp = FontProperties(fname=TITLE_FONT if op["family"] == "Pretendard ExtraBold" else BOLD_FONT if op["bold"] else FONT,
                                        size=op["size"] * .6)
                    for i, line in enumerate(op["text"].split("\n")):
                        ax.text(op["x"] + dx, op["y"] + i * op["line_height"],
                                line, color="#" + op["color"], fontproperties=fp,
                                ha=op["align"], va="top", zorder=3)
                elif op["kind"] == "math":
                    eq = op["equation"]
                    ax.add_patch(PathPatch(
                        eq.path, facecolor="#" + eq.color, edgecolor="none", zorder=3,
                        transform=Affine2D().translate(op["x"], op["y"]) + ax.transData))
                else:
                    points = op["points"]
                    ax.plot(*zip(*points), color="#" + op["color"],
                            linewidth=op["lw"] * .6,
                            linestyle="--" if op["dash"] else "-", zorder=2)
                    if op["arrow"]:
                        ax.annotate("", xy=points[-1], xytext=points[-2],
                                    arrowprops=dict(arrowstyle="-|>",
                                                    color="#" + op["color"],
                                                    linewidth=op["lw"] * .6,
                                                    shrinkA=0, shrinkB=0), zorder=2)
            pdf.savefig(fig)
            plt.close(fig)


def validate_deck(source, dest):
    changed = []
    with ZipFile(source) as a, ZipFile(dest) as b:
        assert set(a.namelist()).issubset(b.namelist()), "A source part was removed"
        for name in a.namelist():
            if a.read(name) != b.read(name):
                changed.append(name)
            if name.endswith(".xml"):
                ET.fromstring(b.read(name))
        required = {f"ppt/slides/slide{i}.xml" for i in [3, 4, 5]}
        expected = required | {"[Content_Types].xml"}
        expected.update(f"ppt/slides/_rels/slide{i}.xml.rels" for i in [3, 4, 5])
        assert required.issubset(changed) and set(changed).issubset(expected), changed
        added = set(b.namelist()) - set(a.namelist())
        assert all(re.fullmatch(r"ppt/media/latex_[0-9a-f]+\.(png|svg)", name) for name in added)
        for n in [3, 4, 5]:
            root = ET.fromstring(b.read(f"ppt/slides/slide{n}.xml"))
            ids = root.xpath("//p:cNvPr/@id", namespaces=NS)
            assert len(ids) == len(set(ids)), f"Duplicate shape IDs on slide {n}"
            assert "[Jinkyu]" not in " ".join(root.xpath("//a:t/text()", namespaces=NS))
    print("Verified: valid XML, unique shape IDs; changes limited to slides 3–5 and their LaTeX assets.")


def math_relationships(original, slide):
    uri = "http://schemas.openxmlformats.org/package/2006/relationships"
    root = ET.fromstring(original)
    relationships = {}
    for op in slide.ops:
        if op["kind"] != "math":
            continue
        eq = op["equation"]
        if eq.key in relationships:
            continue
        relationships[eq.key] = (eq.key + "Png", eq.key + "Svg")
        for extension, rid in zip(["png", "svg"], relationships[eq.key]):
            ET.SubElement(root, f"{{{uri}}}Relationship", Id=rid,
                          Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image",
                          Target=f"../media/{eq.key}.{extension}")
    return ET.tostring(root, encoding="UTF-8", xml_declaration=True, standalone=True), relationships


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    from prepare_pretendard import prepare, embed
    prepare()
    from aligned_layouts import make_slides
    slides = make_slides(Canvas)
    stems = ["aligned_slide_03_sequences", "aligned_slide_04_sasrec", "aligned_slide_05_next_item"]
    for c, stem in zip(slides, stems):
        c.png(OUT / f"{stem}.png")
        c.svg(OUT / f"{stem}.svg")
    dest = OUT / "Team_7_progress_report_aligned.pptx"
    with ZipFile(args.input) as source, ZipFile(dest, "w") as output:
        replacements = {}
        assets = {}
        for c in slides:
            rel_name = f"ppt/slides/_rels/slide{c.page}.xml.rels"
            rel_xml, relationships = math_relationships(source.read(rel_name), c)
            if relationships:
                replacements[rel_name] = rel_xml
            slide_name = f"ppt/slides/slide{c.page}.xml"
            replacements[slide_name] = c.ppt_xml(source.read(slide_name), relationships)
            for op in c.ops:
                if op["kind"] == "math":
                    assets[op["equation"].key] = op["equation"]
        content = ET.fromstring(source.read("[Content_Types].xml"))
        ct_ns = "http://schemas.openxmlformats.org/package/2006/content-types"
        if assets:
            if not any(child.get("Extension") == "svg" for child in content):
                ET.SubElement(content, f"{{{ct_ns}}}Default", Extension="svg", ContentType="image/svg+xml")
            replacements["[Content_Types].xml"] = ET.tostring(content, encoding="UTF-8", xml_declaration=True, standalone=True)
        for info in source.infolist():
            data = replacements.get(info.filename, source.read(info.filename))
            output.writestr(copy.copy(info), data)
        for key, eq in assets.items():
            for extension, path in [("png", eq.png_file), ("svg", eq.svg_file)]:
                output.writestr(f"ppt/media/{key}.{extension}", path.read_bytes(), compress_type=ZIP_DEFLATED)
    validate_deck(args.input, dest)
    embed(dest)
    vector_pdf(slides, OUT / "SASRec_diagrams_aligned_layout.pdf")
    if assets:
        write_source(slides, OUT / "latex_equations_named.tex")
    ims = [Image.open(OUT / f"{stem}.png") for stem in stems]
    sheet = Image.new("RGB", (1600, 3 * 900 + 32), "#E0E0E0")
    for i, im in enumerate(ims):
        sheet.paste(im.resize((1600, 900), Image.Resampling.LANCZOS), (0, i * 916))
    sheet.save(OUT / "diagrams_aligned_layout_preview.png")
    print(dest)


if __name__ == "__main__":
    main()
