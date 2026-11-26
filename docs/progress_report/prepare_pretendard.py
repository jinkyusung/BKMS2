"""Make Office-compatible font faces from the user-provided variable font."""

from pathlib import Path
import hashlib
import json
import struct
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile

from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont
from lxml import etree as ET

HERE = Path(__file__).resolve().parent
FONT_DIR = HERE / "fonts" / "uploaded"
SOURCE = Path('/home/jinkyusung/.paseo/uploads/upload_f978ab71-8d31-4e46-804f-f7336c2e71d7/PretendardVariable.ttf')
P = "http://schemas.openxmlformats.org/presentationml/2006/main"
R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
PKG = "http://schemas.openxmlformats.org/package/2006/relationships"
CT = "http://schemas.openxmlformats.org/package/2006/content-types"
FACES = [(400, "Regular", "Pretendard", "Regular"),
         (700, "Bold", "Pretendard", "Bold"),
         (800, "ExtraBold", "Pretendard ExtraBold", "Regular")]


def prepare():
    FONT_DIR.mkdir(parents=True, exist_ok=True)
    sha = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    manifest = FONT_DIR / "source.json"
    if manifest.exists() and json.loads(manifest.read_text()).get("sha256") == sha and all(
            (FONT_DIR / f"Pretendard-{style}.ttf").exists() for _, style, _, _ in FACES):
        return
    variable = TTFont(SOURCE)
    assert variable["OS/2"].fsType == 0
    for weight, style, family, subfamily in FACES:
        font = instantiateVariableFont(variable, {"wght": weight}, inplace=False,
                                       updateFontNames=True)
        values = {1: family, 2: subfamily, 4: family if subfamily == "Regular" else family + " " + subfamily,
                  6: "Pretendard-" + style, 16: family, 17: subfamily}
        for name_id, value in values.items():
            for platform, encoding, language in [(3, 1, 0x409), (1, 0, 0)]:
                font["name"].setName(value, name_id, platform, encoding, language)
        if subfamily == "Regular":
            font["OS/2"].fsSelection = (font["OS/2"].fsSelection & ~32) | 64
            font["head"].macStyle &= ~1
        path = FONT_DIR / f"Pretendard-{style}.ttf"
        font.save(path)
        print(f"Prepared uploaded Pretendard: {style}, weight {weight}", flush=True)
    manifest.write_text(json.dumps({"source": str(SOURCE), "sha256": sha,
                                    "weights": [400, 700, 800]}, indent=2))


def eot(path):
    """Uncompressed EOT 2.1 container for a PresentationML font part.

    Format: https://www.w3.org/submissions/EOT/#Version20001
    """
    font = TTFont(path)
    os2 = font["OS/2"]
    assert not os2.fsType & 2, "Font embedding is restricted"
    data = Path(path).read_bytes()
    panose = bytes(getattr(os2.panose, key) for key in [
        "bFamilyType", "bSerifStyle", "bWeight", "bProportion", "bContrast",
        "bStrokeVariation", "bArmStyle", "bLetterForm", "bMidline", "bXHeight"])
    header = bytearray(struct.pack("<IIII10sBBIHH", 0, len(data), 0x00020001, 0,
                                   panose, 1, os2.fsSelection & 1, os2.usWeightClass,
                                   os2.fsType, 0x504C))
    header += struct.pack("<11I", os2.ulUnicodeRange1, os2.ulUnicodeRange2,
                          os2.ulUnicodeRange3, os2.ulUnicodeRange4,
                          os2.ulCodePageRange1, os2.ulCodePageRange2,
                          font["head"].checkSumAdjustment, 0, 0, 0, 0)
    for name_id in [1, 2, 5, 4]:
        value = (font["name"].getDebugName(name_id) or "").encode("utf-16le")
        header += struct.pack("<HH", 0, len(value)) + value
    header += struct.pack("<HH", 0, 0)  # empty root string
    struct.pack_into("<I", header, 0, len(header) + len(data))
    return bytes(header) + data


def embed(path):
    """Add the regular, bold, and original-template ExtraBold font faces."""
    prepare()
    path = Path(path)
    with ZipFile(path) as source:
        presentation = ET.fromstring(source.read("ppt/presentation.xml"))
        presentation.set("embedTrueTypeFonts", "1")
        presentation.set("saveSubsetFonts", "0")
        font_list = presentation.find(f"{{{P}}}embeddedFontLst")
        if font_list is not None:
            presentation.remove(font_list)
        font_list = ET.Element(f"{{{P}}}embeddedFontLst")
        successors = {"custShowLst", "photoAlbum", "custDataLst", "kinsoku",
                      "defaultTextStyle", "modifyVerifier", "extLst"}
        insert_at = next((i for i, child in enumerate(presentation)
                          if ET.QName(child).localname in successors), len(presentation))
        presentation.insert(insert_at, font_list)
        relationships = ET.fromstring(source.read("ppt/_rels/presentation.xml.rels"))
        types = ET.fromstring(source.read("[Content_Types].xml"))
        if not any(child.get("Extension") == "fntdata" for child in types):
            ET.SubElement(types, f"{{{CT}}}Default", Extension="fntdata",
                          ContentType="application/x-fontdata")
        blobs = {}
        for _, style, _, _ in FACES:
            name = f"ppt/fonts/Pretendard-{style}.fntdata"
            rid = "rIdEmbeddedPretendard" + style
            blobs[name] = eot(FONT_DIR / f"Pretendard-{style}.ttf")
            ET.SubElement(relationships, f"{{{PKG}}}Relationship", Id=rid,
                          Type=R + "/font", Target=f"fonts/Pretendard-{style}.fntdata")
        regular = ET.SubElement(font_list, f"{{{P}}}embeddedFont")
        ET.SubElement(regular, f"{{{P}}}font", typeface="Pretendard", pitchFamily="34", charset="0")
        ET.SubElement(regular, f"{{{P}}}regular", {f"{{{R}}}id": "rIdEmbeddedPretendardRegular"})
        ET.SubElement(regular, f"{{{P}}}bold", {f"{{{R}}}id": "rIdEmbeddedPretendardBold"})
        extra = ET.SubElement(font_list, f"{{{P}}}embeddedFont")
        ET.SubElement(extra, f"{{{P}}}font", typeface="Pretendard ExtraBold", pitchFamily="34", charset="0")
        for variant in ["regular", "bold"]:
            ET.SubElement(extra, f"{{{P}}}{variant}", {f"{{{R}}}id": "rIdEmbeddedPretendardExtraBold"})
        replacements = {"ppt/presentation.xml": presentation,
                        "ppt/_rels/presentation.xml.rels": relationships,
                        "[Content_Types].xml": types}
        with NamedTemporaryFile(dir=path.parent, suffix=".pptx", delete=False) as temp:
            temporary = Path(temp.name)
        with ZipFile(temporary, "w") as output:
            for info in source.infolist():
                data = source.read(info.filename)
                if info.filename in replacements:
                    data = ET.tostring(replacements[info.filename], encoding="UTF-8",
                                       xml_declaration=True, standalone=True)
                output.writestr(info, data)
            for name, blob in blobs.items():
                output.writestr(name, blob, compress_type=ZIP_DEFLATED)
    temporary.replace(path)
    print("Embedded uploaded Pretendard Regular / Bold / ExtraBold into PPTX.", flush=True)


if __name__ == "__main__":
    prepare()
