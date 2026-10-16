"""The end-user documentation for the exe folder exists and has the key content."""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
README = [ROOT / "packaging" / "user_docs" / n for n in ("README_EN.txt", "README_KO.txt")]
PDFS = [ROOT / "docs" / "user_guide" / n for n in ("sprayod_User_Guide.pdf", "sprayod_사용자_설명서.pdf")]


def _norm(text: str) -> str:
    return " ".join(text.replace("−", "-").split())


@pytest.mark.parametrize("path", README, ids=lambda p: p.name)
def test_readme(path):
    raw = path.read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf"), "UTF-8 with BOM, so that Notepad shows Korean"
    text = raw.decode("utf-8-sig")
    for key in ("examples", "self-test", "CNP^2", "67200", "N_eq"):
        assert key in text, key
    assert "FTPL" not in text


@pytest.mark.parametrize("path", PDFS, ids=lambda p: p.name)
def test_pdf_guide(path):
    pypdf = pytest.importorskip("pypdf")
    reader = pypdf.PdfReader(str(path))
    assert 8 <= len(reader.pages) <= 14
    text = _norm(" ".join(page.extract_text() or "" for page in reader.pages))
    assert "N_eq" in text
    assert "τ = -ln" in text or "-ln(I/I0)" in text
    for key in ("67200", "table limit", "CNP²", "1.81", "1.985"):
        assert key in text, key
    assert "FTPL" not in text


def test_build_script_copies_docs():
    ps1 = (ROOT / "packaging" / "build_exe.ps1").read_text(encoding="utf-8")
    for key in ("build_user_docs.py", "README_EN.txt", "README_KO.txt", "sprayod_User_Guide.pdf"):
        assert key in ps1, key
