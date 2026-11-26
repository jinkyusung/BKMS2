"""Render the actual PPTX with a private Pretendard font configuration."""

from pathlib import Path
import argparse
import os
import subprocess
import tempfile
from xml.sax.saxutils import escape


def render(source, out, embedded_only=False, font_dir=None, font_family="Pretendard"):
    source, out = Path(source).resolve(), Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    fonts = Path(font_dir).resolve() if font_dir else Path(__file__).resolve().parent / "fonts" / "uploaded"
    scratch = Path(tempfile.mkdtemp(prefix="bkms2-pptx-render-"))
    runtime = scratch / "runtime"
    runtime.mkdir(mode=0o700)
    config = scratch / "fonts.conf"
    config.write_text(
        '<?xml version="1.0"?><!DOCTYPE fontconfig SYSTEM "fonts.dtd">'
        '<fontconfig><include ignore_missing="yes">/etc/fonts/fonts.conf</include>' +
        ('' if embedded_only else f'<dir>{escape(str(fonts))}</dir>') +
        f'<cachedir>{scratch / "font-cache"}</cachedir>'
        '</fontconfig>'
    )
    env = os.environ.copy()
    env.update({"FONTCONFIG_FILE": str(config), "GSETTINGS_BACKEND": "memory",
                "SAL_USE_VCLPLUGIN": "svp", "XDG_RUNTIME_DIR": str(runtime),
                "XDG_CONFIG_HOME": str(scratch / "config"),
                "XDG_CACHE_HOME": str(scratch / "cache")})
    match = subprocess.run(["fc-match", "-f", "%{family}\n", font_family],
                           env=env, text=True, capture_output=True, check=True)
    if not embedded_only:
        assert font_family in match.stdout, match.stdout
    print("Font before opening document:", match.stdout.strip(), flush=True)
    result = subprocess.run(
        ["/usr/bin/libreoffice", "-env:UserInstallation=" + (scratch / "profile").as_uri(),
         "--headless", "--norestore", "--nodefault", "--nofirststartwizard",
         "--convert-to", "pdf:impress_pdf_Export", "--outdir", str(out), str(source)],
        env=env, text=True, capture_output=True, timeout=90, check=True,
    )
    print(result.stdout.strip(), flush=True)
    if result.stderr.strip():
        print(result.stderr.strip(), flush=True)
    pdf = out / (source.stem + ".pdf")
    assert pdf.is_file(), pdf
    return pdf


def export_review(pdf, destination, stem="revised"):
    """Publish slides 3–5 and their previews from the PPTX renderer output."""
    from PIL import Image
    from pypdf import PdfReader, PdfWriter

    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    reader, writer = PdfReader(pdf), PdfWriter()
    for index in [2, 3, 4]:
        page = reader.pages[index]
        used = set()

        def collect(text, cm, tm, font, size):
            if text.strip() and font:
                used.add(str(font.get("/BaseFont")))

        page.extract_text(visitor_text=collect)
        assert used and all("Pretendard" in name for name in used), (index + 1, used)
        print("Rendered slide", index + 1, "uses Pretendard", flush=True)
        writer.add_page(page)
    selected = destination / f"SASRec_diagrams_{stem}.pdf"
    with selected.open("wb") as f:
        writer.write(f)
    scratch = Path(tempfile.mkdtemp(prefix="bkms2-pptx-previews-"))
    subprocess.run(
        ["gs", "-q", "-dSAFER", "-dBATCH", "-dNOPAUSE", "-sDEVICE=pngalpha", "-r120",
         "-sOutputFile=" + str(scratch / "slide-%d.png"), str(selected.resolve())], check=True,
    )
    contact = Image.new("RGB", (1600, 2732), "#E0E0E0")
    for offset, page in enumerate([3, 4, 5]):
        im = Image.open(scratch / f"slide-{offset + 1}.png").convert("RGB")
        im.save(destination / f"{stem}_pptx_slide_{page:02d}.png")
        contact.paste(im.resize((1600, 900), Image.Resampling.LANCZOS), (0, offset * 916))
    contact.save(destination / f"diagrams_{stem}_pptx_preview.png")
    return selected


def export_full_review(pdf, destination):
    from PIL import Image
    from pypdf import PdfReader
    import shutil

    destination = Path(destination)
    reader = PdfReader(pdf)
    for number, page in enumerate(reader.pages, 1):
        used = set()

        def collect(text, cm, tm, font, size):
            if text.strip() and font:
                used.add(str(font.get("/BaseFont")))

        page.extract_text(visitor_text=collect)
        assert used and all("PretendardVariable" in name for name in used), (number, used)
        print("All text on rendered slide", number, "uses the uploaded Pretendard Variable", flush=True)
    selected = destination / "Team_7_progress_report_all_pretendard.pdf"
    shutil.copyfile(pdf, selected)
    scratch = Path(tempfile.mkdtemp(prefix="bkms2-all-font-preview-"))
    subprocess.run(["gs", "-q", "-dSAFER", "-dBATCH", "-dNOPAUSE", "-sDEVICE=pngalpha", "-r120",
                    "-sOutputFile=" + str(scratch / "slide-%d.png"), str(selected.resolve())], check=True)
    contact = Image.new("RGB", (1600, 5 * 458), "#E0E0E0")
    for number in range(1, len(reader.pages) + 1):
        image = Image.open(scratch / f"slide-{number}.png").convert("RGB")
        image.save(destination / f"all_pretendard_slide_{number:02d}.png")
        contact.paste(image.resize((800, 450), Image.Resampling.LANCZOS),
                      (((number - 1) % 2) * 800, ((number - 1) // 2) * 458))
    contact.save(destination / "all_pretendard_preview.png")
    return selected


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--review-dir", type=Path)
    p.add_argument("--review-stem", default="revised")
    p.add_argument("--embedded-only", action="store_true")
    p.add_argument("--font-dir", type=Path)
    p.add_argument("--font-family", default="Pretendard")
    p.add_argument("--full-review", action="store_true")
    args = p.parse_args()
    pdf = render(args.source, args.out, args.embedded_only, args.font_dir, args.font_family)
    print(pdf)
    if args.full_review:
        print(export_full_review(pdf, args.review_dir or args.source.parent))
    elif args.review_dir:
        print(export_review(pdf, args.review_dir, args.review_stem))
