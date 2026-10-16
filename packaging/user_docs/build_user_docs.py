"""Build the PDF user guides from docs/user_guide/{en,ko}.md.

Usage (from any folder):  python packaging/user_docs/build_user_docs.py [--out-dir DIR]

Markdown (python-markdown: tables, toc, attr_list, md_in_html) -> standalone
HTML with print CSS (A4, page numbers in the page margin) -> PDF with headless
Microsoft Edge, or Google Chrome when Edge is not found. Writes
docs/user_guide/sprayod_User_Guide.pdf and docs/user_guide/sprayod_사용자_설명서.pdf
(or to --out-dir; packaging/build_exe.ps1 uses build/user_docs so that a build
does not change the committed PDFs). The HTML files go to build/user_docs. Exit code 0 on success.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "docs" / "user_guide"
HTML_DIR = ROOT / "build" / "user_docs"
GUIDES = {  # source -> (PDF name, html lang)
    "en.md": ("sprayod_User_Guide.pdf", "en"),
    "ko.md": ("sprayod_사용자_설명서.pdf", "ko"),
}
BROWSERS = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
]

CSS = """
@page {
  size: A4;
  margin: 16mm 16mm 18mm 16mm;
  @bottom-center { content: "sprayod · " counter(page) " / " counter(pages);
                   font-family: "Malgun Gothic", "Segoe UI", sans-serif; font-size: 8.5pt; color: #666; }
}
@page :first { @bottom-center { content: none; } }
html { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
body { font-family: "Segoe UI", "Malgun Gothic", "맑은 고딕", "Apple SD Gothic Neo", sans-serif;
       font-size: 10pt; line-height: 1.45; color: #111; margin: 0; background: #fff; }
:lang(ko) body, body:lang(ko) { font-family: "Malgun Gothic", "맑은 고딕", "Segoe UI", sans-serif;
       word-break: keep-all; }
h1 { font-size: 22pt; margin: 0 0 6mm 0; color: #0b3d6b; }
h2 { font-size: 14pt; color: #0b3d6b; border-bottom: 1.5px solid #0b3d6b; padding-bottom: 1mm;
     margin: 6mm 0 2.5mm 0; break-after: avoid; }
h3 { font-size: 11pt; margin: 4mm 0 1.5mm 0; color: #133; break-after: avoid; }
p { margin: 1.5mm 0; }
ul, ol { margin: 1mm 0 1.5mm 0; padding-left: 6mm; }
li { margin: 0.4mm 0; }
table { border-collapse: collapse; width: 100%; margin: 2mm 0 3mm 0; font-size: 9pt;
        break-inside: avoid; }
th, td { border: 1px solid #9aa; padding: 1mm 1.6mm; vertical-align: top; text-align: left; }
th { background: #e7eef5; }
td:empty { background: #fafafa; }
code { font-family: Consolas, "Malgun Gothic", monospace; font-size: 8.8pt; background: #f1f3f5;
       padding: 0 0.6mm; border-radius: 2px; }
pre { background: #f1f3f5; padding: 2mm 3mm; border-radius: 3px; white-space: pre-wrap;
      word-break: break-all; break-inside: avoid; }
pre code { padding: 0; background: none; }
img { display: block; margin: 2mm auto 1mm auto; border: 1px solid #ccc; }
img.fig-lg { width: 92%; }
img.fig-res { width: 68%; }
img.fig-md { width: 56%; border: none; }
img.fig-sm { width: 52%; }
.caption { font-size: 8.8pt; color: #444; text-align: center; margin: 0 0 3mm 0; }
.formula { font-family: "Cambria Math", "Times New Roman", "Malgun Gothic", serif; font-size: 12pt;
           text-align: center; margin: 2mm 0; padding: 1.5mm; background: #f6f8fa;
           border-left: 3px solid #0b3d6b; }
.pagebreak { break-after: page; }
.cover { margin-top: 35mm; text-align: center; }
.cover h1 { font-size: 30pt; }
.cover p { font-size: 13pt; margin: 4mm 0; }
.toc-title { font-size: 14pt; font-weight: bold; color: #0b3d6b; margin-top: 20mm; }
.toc ul { list-style: none; padding-left: 0; font-size: 11pt; }
.toc li { margin: 1.6mm 0; }
.toc a { color: #111; text-decoration: none; }
a { color: #0b3d6b; }
"""


def find_browser() -> str:
    for b in BROWSERS:
        if Path(b).exists():
            return b
    for name in ("msedge", "chrome"):
        p = shutil.which(name)
        if p:
            return p
    raise FileNotFoundError("Microsoft Edge or Google Chrome is necessary to print the PDF")


def to_html(md_path: Path, lang: str) -> str:
    md = markdown.Markdown(extensions=["tables", "toc", "attr_list", "md_in_html", "fenced_code"],
                           extension_configs={"toc": {"toc_depth": "2-2"}})
    body = md.convert(md_path.read_text(encoding="utf-8"))
    title = "sprayod User Guide" if lang == "en" else "sprayod 사용자 설명서"
    base = SRC.as_uri() + "/"
    return (f'<!doctype html><html lang="{lang}"><head><meta charset="utf-8">'
            f'<base href="{base}"><title>{title}</title><style>{CSS}</style></head>'
            f"<body>{body}</body></html>")


def print_pdf(browser: str, html: Path, pdf: Path) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "guide.pdf"  # ASCII name for the browser; moved afterwards
        cmd = [browser, "--headless", "--disable-gpu", "--no-pdf-header-footer",
               "--no-first-run", f"--user-data-dir={Path(tmp) / 'profile'}",
               "--allow-file-access-from-files", f"--print-to-pdf={out}", html.as_uri()]
        subprocess.run(cmd, check=False, timeout=180, capture_output=True)
        if not out.exists() or out.stat().st_size < 1000:
            raise RuntimeError(f"PDF printing failed for {html}")
        pdf.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(out, pdf)


def main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="Build the sprayod PDF user guides")
    ap.add_argument("--out-dir", type=Path, default=SRC, help="folder for the PDFs (default docs/user_guide)")
    out_dir = ap.parse_args(argv).out_dir.resolve()
    browser = find_browser()
    HTML_DIR.mkdir(parents=True, exist_ok=True)
    for src, (pdf_name, lang) in GUIDES.items():
        html = HTML_DIR / (Path(src).stem + ".html")
        html.write_text(to_html(SRC / src, lang), encoding="utf-8")
        pdf = out_dir / pdf_name
        print_pdf(browser, html, pdf)
        try:
            from pypdf import PdfReader

            pages = len(PdfReader(str(pdf)).pages)
        except ImportError:
            pages = "?"
        print(f"wrote {pdf} ({pages} pages)")
    return 0


if __name__ == "__main__":
    os.chdir(ROOT)
    sys.exit(main())
