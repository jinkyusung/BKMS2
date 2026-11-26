"""Apply the exact uploaded font family throughout the entire presentation.

This covers inherited styles, all writing systems, notes, chart labels inside
the three supplied plot images, and the embedded font family itself.
"""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile
import copy
import hashlib
import io
import json
import re

from fontTools.ttLib import TTFont
from lxml import etree as ET

from prepare_pretendard import prepare, eot, FONT_DIR as DERIVED, SOURCE, P, R, PKG, CT

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FAMILY = "Pretendard Variable"
FONTS = HERE / "fonts" / "all_pretendard"
FIGURES = HERE / "all_pretendard_figures"
INPUT = HERE / "Team_7_progress_report_aligned.pptx"
OUTPUT = HERE / "Team_7_progress_report_all_pretendard.pptx"
A = "http://schemas.openxmlformats.org/drawingml/2006/main"


def prepare_faces():
    prepare()
    FONTS.mkdir(parents=True, exist_ok=True)
    for style in ["Regular", "Bold"]:
        font = TTFont(DERIVED / f"Pretendard-{style}.ttf")
        names = {1: FAMILY, 2: style, 4: FAMILY if style == "Regular" else FAMILY + " Bold",
                 6: f"PretendardVariable-{style}", 16: FAMILY, 17: style}
        for name_id, text in names.items():
            for platform, encoding, language in [(3, 1, 0x409), (1, 0, 0)]:
                font["name"].setName(text, name_id, platform, encoding, language)
        font.save(FONTS / f"PretendardVariable-{style}.ttf")
    (FONTS / "source.json").write_text(json.dumps({
        "source": str(SOURCE), "sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        "family": FAMILY, "weights": [400, 700],
    }, indent=2))


def redraw_figures():
    """Replot only the three embedded figures from the stored result tables."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.text import Text
    import numpy as np
    import pandas as pd

    FIGURES.mkdir(exist_ok=True)
    for style in ["Regular", "Bold"]:
        font_manager.fontManager.addfont(FONTS / f"PretendardVariable-{style}.ttf")
    plt.rcParams.update({"font.family": FAMILY, "font.sans-serif": [FAMILY],
                         "axes.unicode_minus": False, "text.usetex": False})
    source = ROOT / "ann_search/results/numbers.csv"
    tables = {}
    for block in re.split(r"(?m)^# ", source.read_text())[1:]:
        title, body = block.split("\n", 1)
        tables[title] = pd.read_csv(io.StringIO(body.strip()))
    labels = ["1-5", "6-10", "11-20", "21-50", "51-100", "101-200", "201-500", "501+"]
    x = np.arange(len(labels))
    metadata = {"Font": FAMILY, "DataSource": str(source.relative_to(ROOT)),
                "DataSHA256": hashlib.sha256(source.read_bytes()).hexdigest()}

    def save(fig, name):
        fig.tight_layout()
        fig.canvas.draw()
        for text in fig.findobj(Text):
            assert text.get_fontfamily() == [FAMILY]
        fig.savefig(FIGURES / name, dpi=150, metadata=metadata)
        plt.close(fig)

    sizes = tables["2c. Group sizes and Exact quality by reviewer count"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].bar(x - .2, sizes["share of items"], .4, label="catalog items")
    ax[0].bar(x + .2, sizes["share of users"], .4, label="test users (by their target item)")
    ax[0].set_xticks(x, labels, rotation=30)
    ax[0].set_ylabel("share")
    ax[0].set_xlabel("training reviewers of the item")
    ax[0].legend()
    ax[0].set_title("Who is in each reviewer-count bin")
    ax[1].bar(x, sizes["exact HR@10"], color="gray")
    ax[1].set_xticks(x, labels, rotation=30)
    ax[1].set_ylabel("Exact HR@10")
    ax[1].set_xlabel("training reviewers of the target item")
    ax[1].set_title("Exact search quality")
    save(fig, "1_review_counts.png")

    intervals = tables["2d. Confidence intervals (95%, Wilson) for the main IVF-PQ settings"]
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for nprobe in [4, 16, 64, 256]:
        label = f"IVF-PQ 64B nprobe={nprobe}"
        data = intervals[(intervals.level == "items") & (intervals.method == label)].set_index("reviewers").loc[labels]
        ax.errorbar(x, data["share"], yerr=[data["share"] - data.ci_low, data.ci_high - data["share"]],
                    marker="o", capsize=3, label=label)
    ax.set_xticks(x, labels, rotation=30)
    ax.set_xlabel("training reviewers of the item")
    ax.set_ylabel("ANN recall@10 on Exact top-10 items in the bin")
    ax.set_ylim(0, 1.02)
    ax.grid(True, alpha=.3)
    ax.legend(fontsize=8)
    save(fig, "4_items_kept_by_reviews.png")

    hr = tables["2f. HR@10 by the target's reviewer count, relative to Exact on the same users (95% paired bootstrap)"]
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for nprobe, color in [(64, "C0"), (256, "C3")]:
        for name, label, line in [
            (f"ivf_flat_np{nprobe}", f"IVF-Flat nprobe={nprobe}", "--"),
            (f"ivf_pq64_np{nprobe}", f"IVF-PQ 64B nprobe={nprobe}", "-"),
        ]:
            data = hr[hr.name == name].set_index("reviewers").loc[labels]
            value = data["HR@10 / exact HR@10"]
            ax.errorbar(x, value, yerr=[value - data.ci_low, data.ci_high - value],
                        color=color, linestyle=line, marker="o", capsize=3, label=label)
    ax.axhline(1, color="gray", linewidth=.8)
    ax.set_xticks(x, labels, rotation=30)
    ax.set_xlabel("training reviewers of the held-out item")
    ax.set_ylabel("HR@10 relative to Exact (same users)")
    ax.set_ylim(0, 1.15)
    ax.grid(True, alpha=.3)
    ax.legend(fontsize=8)
    save(fig, "5_hr_by_reviews.png")
    print("Regenerated all three plot images using the uploaded font and stored results.", flush=True)


def normalize_xml(data):
    tree = ET.fromstring(data)
    for element in tree.iter():
        # The provided font has U+25BA but not U+25B8. Keep a triangular bullet
        # while avoiding the renderer's implicit fallback to DejaVu Sans.
        if element.tag == f"{{{A}}}t" and element.text:
            element.text = element.text.replace("▸", "►")
        if element.get("char"):
            element.set("char", element.get("char").replace("▸", "►"))
        old = element.get("typeface")
        if old is not None:
            element.set("typeface", FAMILY)
            element.attrib.pop("panose", None)
            parent = element.getparent()
            if ("bold" in old.lower() and parent is not None and
                    ET.QName(parent).localname in {"rPr", "defRPr", "endParaRPr"}):
                parent.set("b", "1")
    # Make all existing character-property elements explicit for Latin, Korean,
    # and complex scripts, including empty/inherited paragraph defaults.
    for props in tree.iter():
        if props.tag not in {f"{{{A}}}rPr", f"{{{A}}}defRPr", f"{{{A}}}endParaRPr"}:
            continue
        for child in list(props):
            if child.tag in {f"{{{A}}}latin", f"{{{A}}}ea", f"{{{A}}}cs"}:
                props.remove(child)
        before = {"sym", "hlinkClick", "hlinkMouseOver", "rtl", "extLst"}
        index = next((i for i, child in enumerate(props)
                      if ET.QName(child).localname in before), len(props))
        for offset, tag in enumerate(["latin", "ea", "cs"]):
            props.insert(index + offset, ET.Element(f"{{{A}}}{tag}", typeface=FAMILY))
    return tree


def main():
    prepare_faces()
    redraw_figures()
    replacements = {}
    with ZipFile(INPUT) as source:
        for info in source.infolist():
            if info.filename.endswith(".xml"):
                replacements[info.filename] = normalize_xml(source.read(info.filename))
        cover = replacements["ppt/slides/slide1.xml"]
        title = cover.find(f"{{{P}}}cSld/{{{P}}}spTree/{{{P}}}sp")
        for paragraph in title.findall(f".//{{{A}}}p"):
            props = paragraph.find(f"{{{A}}}pPr")
            if props is None:
                props = ET.Element(f"{{{A}}}pPr")
                paragraph.insert(0, props)
            props.set("latinLnBrk", "0")
        presentation = replacements["ppt/presentation.xml"]
        old = presentation.find(f"{{{P}}}embeddedFontLst")
        index = presentation.index(old)
        presentation.remove(old)
        font_list = ET.Element(f"{{{P}}}embeddedFontLst")
        font = ET.SubElement(font_list, f"{{{P}}}embeddedFont")
        ET.SubElement(font, f"{{{P}}}font", typeface=FAMILY, pitchFamily="34", charset="0")
        font_parts = {}
        for style in ["Regular", "Bold"]:
            rid = "rIdGivenPretendardVariable" + style
            ET.SubElement(font, f"{{{P}}}{style.lower()}", {f"{{{R}}}id": rid})
            font_parts[f"ppt/fonts/PretendardVariable-{style}.fntdata"] = eot(FONTS / f"PretendardVariable-{style}.ttf")
        presentation.insert(index, font_list)
        presentation.set("embedTrueTypeFonts", "1")
        presentation.set("saveSubsetFonts", "0")
        rel_name = "ppt/_rels/presentation.xml.rels"
        rels = ET.fromstring(source.read(rel_name))
        for rel in list(rels):
            if rel.get("Type") == R + "/font":
                rels.remove(rel)
        for style in ["Regular", "Bold"]:
            ET.SubElement(rels, f"{{{PKG}}}Relationship", Id="rIdGivenPretendardVariable" + style,
                          Type=R + "/font", Target=f"fonts/PretendardVariable-{style}.fntdata")
        pictures = {"ppt/media/image3.png": "1_review_counts.png",
                    "ppt/media/image4.png": "5_hr_by_reviews.png",
                    "ppt/media/image5.png": "4_items_kept_by_reviews.png"}
        with ZipFile(OUTPUT, "w") as output:
            for info in source.infolist():
                if info.filename.startswith("ppt/fonts/"):
                    continue
                data = source.read(info.filename)
                if info.filename in replacements:
                    data = ET.tostring(replacements[info.filename], encoding="UTF-8", xml_declaration=True, standalone=True)
                if info.filename == rel_name:
                    data = ET.tostring(rels, encoding="UTF-8", xml_declaration=True, standalone=True)
                if info.filename in pictures:
                    data = (FIGURES / pictures[info.filename]).read_bytes()
                output.writestr(copy.copy(info), data)
            for name, data in font_parts.items():
                output.writestr(name, data, compress_type=ZIP_DEFLATED)
    verify()
    print(OUTPUT)


def verify():
    faces = set()
    with ZipFile(INPUT) as source, ZipFile(OUTPUT) as output:
        for name in output.namelist():
            if not name.endswith(".xml"):
                continue
            tree = ET.fromstring(output.read(name))
            faces.update(tree.xpath("//@typeface"))
        assert faces == {FAMILY}, faces
        for page in range(1, 11):
            name = f"ppt/slides/slide{page}.xml"
            old, new = ET.fromstring(source.read(name)), ET.fromstring(output.read(name))
            assert [text.replace("▸", "►") for text in old.xpath("//a:t/text()", namespaces={"a": A})] == new.xpath("//a:t/text()", namespaces={"a": A})
            assert [ET.tostring(x) for x in old.findall(f".//{{{A}}}xfrm")] == [ET.tostring(x) for x in new.findall(f".//{{{A}}}xfrm")]
    print("Verified: all font references use Pretendard Variable; all slide text and geometry preserved.", flush=True)


if __name__ == "__main__":
    main()
