"""The end-user documentation for the exe folder exists and has the key content."""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
README = [ROOT / "packaging" / "user_docs" / n for n in ("README_EN.txt", "README_KO.txt")]
PDFS = [ROOT / "docs" / "user_guide" / n for n in ("sprayod_User_Guide.pdf", "sprayod_사용자_설명서.pdf")]


def _norm(text: str) -> str:
    return " ".join(text.replace("−", "-").split())


GUIDES_MD = [ROOT / "docs" / "user_guide" / n for n in ("en.md", "ko.md")]
CLI_DOCS = [ROOT / "docs" / "usage.md", ROOT / "README.md", *GUIDES_MD]


def _n_eq_only_internal(text: str) -> None:
    """N_eq may appear only in a sentence that says it is internal (the table axis)."""
    for line in text.splitlines():
        if "N_eq" in line or "equivalent F-stop" in line:
            assert "internal" in line or "내부" in line, line


@pytest.mark.parametrize("path", README, ids=lambda p: p.name)
def test_readme(path):
    raw = path.read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf"), "UTF-8 with BOM, so that Notepad shows Korean"
    text = raw.decode("utf-8-sig")
    for key in ("examples", "self-test", "CNP^2", "67200", "collection angle", "θc = atan(D / (2z))",
                "0.394–3.141°"):
        assert key in text, key
    assert "FTPL" not in text
    _n_eq_only_internal(text)


@pytest.mark.parametrize("path", CLI_DOCS, ids=lambda p: p.name)
def test_docs_collection_angle(path):
    text = path.read_text(encoding="utf-8")
    for key in ("θc = atan(D / (2z))", "0.394–3.141°", "--collection-angle"):
        assert key in text, key
    assert "collection angle" in text.lower()
    assert "FTPL" not in text
    _n_eq_only_internal(text)


@pytest.mark.parametrize("path", GUIDES_MD, ids=lambda p: p.name)
def test_guide_keeps_on_axis_caution(path):
    text = path.read_text(encoding="utf-8")
    assert "on-axis" in text or "축 위" in text
    assert "135 mm" in text and "1230 mm" in text


@pytest.mark.parametrize("path", PDFS, ids=lambda p: p.name)
def test_pdf_guide(path):
    pypdf = pytest.importorskip("pypdf")
    reader = pypdf.PdfReader(str(path))
    assert 8 <= len(reader.pages) <= 16  # en 15 pages after the a2_mlp / V2c / V2d validation text (2026-11-21)
    text = _norm(" ".join(page.extract_text() or "" for page in reader.pages))
    assert "θc" in text
    assert "τ = -ln" in text or "-ln(I/I0)" in text
    for key in ("67200", "table limit", "CNP²", "1.739", "1.985", "0.394–3.141°", "--collection-angle"):
        assert key in text, key
    assert "FTPL" not in text
    for page in reader.pages:  # per page: extracted lines keep the sentence that says "internal"
        _n_eq_only_internal(page.extract_text() or "")


def test_build_script_copies_docs():
    ps1 = (ROOT / "packaging" / "build_exe.ps1").read_text(encoding="utf-8")
    for key in ("build_user_docs.py", "README_EN.txt", "README_KO.txt", "sprayod_User_Guide.pdf"):
        assert key in ps1, key


@pytest.mark.parametrize("path", README, ids=lambda p: p.name)
def test_readme_mentions_cine_and_image_folders(path):
    text = path.read_text(encoding="utf-8-sig")
    assert ".cine" in text and "I0" in text and ".bmp" in text


@pytest.mark.parametrize("path", PDFS, ids=lambda p: p.name)
def test_pdf_guide_covers_camera_formats(path):
    pypdf = pytest.importorskip("pypdf")
    text = _norm(" ".join(page.extract_text() or "" for page in pypdf.PdfReader(str(path)).pages))
    for key in (".cine", "I0 frames", "start:stop", "JPEG", "AVI", "17000"):
        assert key in text, key


def test_usage_md_covers_frames():
    text = (ROOT / "docs" / "usage.md").read_text(encoding="utf-8")
    for key in ("--frames", "--i0-frames", "--dark-frames", ".cine", "cine header", "JPEG"):
        assert key in text, key
