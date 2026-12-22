"""Build the static deploy folder for the sprayod browser app.

Usage: python web/build_web.py [--out PATH]      (default: web/dist)

Makes a pure-Python wheel of this repo without sprayod/gui/ (Qt is not
available in Pyodide), writes wheel.json, and copies the static files and
the G2 example. Needs only the standard library and pip.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"
STATIC = ["index.html", "app.js", "worker.js", "worker_core.js", "style.css"]
EXAMPLE_DIR = Path("examples") / "g2_plvf"
SOURCE_FILES = ["pyproject.toml", "README.md", "LICENSE"]  # + src/ : what the wheel build reads
EXAMPLE_FILES =["iso_octane_G2_PLVF_4frames.npz", "expected_summary.json"]


def _prepare_out(out: Path) -> None:
    if out.exists():
        if not out.is_dir():
            raise RuntimeError(f"{out} is not a directory")
        if any(out.iterdir()):
            if not (out / "wheel.json").is_file():
                raise RuntimeError(
                    f"refusing to clear {out}: not empty and no wheel.json from a previous build"
                )
            shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)


def _record_hash(data: bytes) -> str:
    digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
    return f"sha256={digest},{len(data)}"


def _strip_gui(src: Path, dst: Path) -> None:
    with zipfile.ZipFile(src) as zin:
        infos = [i for i in zin.infolist() if not i.filename.startswith("sprayod/gui/")]
        files = {i.filename: zin.read(i.filename) for i in infos}
    record_name = next(n for n in files if n.endswith(".dist-info/RECORD"))
    for name in list(files):
        if name.endswith(".dist-info/entry_points.txt"):
            files[name] = _strip_gui_entry_points(files[name].decode("utf-8")).encode("utf-8")
    rows = []
    for ln in files[record_name].decode("utf-8").splitlines():
        path = ln.split(",", 1)[0]
        if path.startswith("sprayod/gui/"):
            continue
        if path in files and path != record_name:
            ln = f"{path},{_record_hash(files[path])}"
        rows.append(ln)
    files[record_name] = ("\n".join(rows) + "\n").encode("utf-8")
    with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as zout:
        for info in infos:
            zout.writestr(info, files[info.filename])


def _strip_gui_entry_points(text: str) -> str:
    blocks = []  # (header, lines)
    for ln in text.splitlines():
        if ln.startswith("["):
            blocks.append((ln, []))
        elif blocks:
            blocks[-1][1].append(ln)
    out = []
    for header, lines in blocks:
        lines = [x for x in lines if x.strip() and "sprayod.gui" not in x]
        if lines:
            out.append(header)
            out.extend(lines)
            out.append("")
    return "\n".join(out).rstrip("\n") + "\n"


def build(out: Path = Path("web/dist")) -> Path:
    out = Path(out)
    _prepare_out(out)
    with tempfile.TemporaryDirectory() as tmp:
        # Build from a clean copy: an in-tree build reuses ROOT/build/lib, and stale files there
        # (for example the old sprayod/models/lut.npz) would go into the wheel.
        srcdir = Path(tmp) / "src_copy"
        srcdir.mkdir()
        for name in SOURCE_FILES:
            shutil.copy2(ROOT / name, srcdir / name)
        shutil.copytree(ROOT / "src", srcdir / "src",
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.egg-info"))
        wheels = Path(tmp) / "wheels"
        subprocess.run(
            [sys.executable, "-m", "pip", "wheel", str(srcdir), "--no-deps", "-w", str(wheels),
             "--disable-pip-version-check", "--no-input"],
            check=True,
        )
        tmp = wheels
        built = list(Path(tmp).glob("sprayod-*.whl"))
        if len(built) != 1:
            raise RuntimeError(f"expected one wheel, found {built}")
        wheel = out / built[0].name
        _strip_gui(built[0], wheel)

    sha = hashlib.sha256(wheel.read_bytes()).hexdigest()
    (out / "wheel.json").write_text(json.dumps({"wheel": wheel.name, "sha256": sha}), encoding="utf-8")

    if not (WEB / "pyodide_version.txt").is_file():
        raise RuntimeError("web/pyodide_version.txt is missing")
    shutil.copy2(WEB / "pyodide_version.txt", out / "pyodide_version.txt")
    for name in STATIC:
        if not (WEB / name).is_file():
            raise RuntimeError(f"web/{name} is missing")
        shutil.copy2(WEB / name, out / name)

    ex_out = out / EXAMPLE_DIR
    ex_out.mkdir(parents=True, exist_ok=True)
    for name in EXAMPLE_FILES:
        shutil.copy2(ROOT / EXAMPLE_DIR / name, ex_out / name)
    return wheel


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=WEB / "dist")
    args = ap.parse_args()
    w = build(args.out)
    print(f"built {w} ({w.stat().st_size / 1024:.0f} KiB)")
