"""Runtime packaging checks: the runtime must not need the training stack."""
import ast
from pathlib import Path

import pytest

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    tomllib = pytest.importorskip("tomli")

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN = {"lightgbm", "pandas", "torch", "sklearn"}


def _imported_roots(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    roots = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            roots.add(node.module.split(".")[0])
    return roots


def test_runtime_modules_do_not_import_training_stack():
    files = sorted((ROOT / "src" / "sprayod").rglob("*.py"))
    assert files
    bad = {str(f.relative_to(ROOT)): sorted(_imported_roots(f) & FORBIDDEN) for f in files}
    assert {k: v for k, v in bad.items() if v} == {}


def _names(reqs):
    return {r.split(">")[0].split("=")[0].split("<")[0].strip().lower() for r in reqs}


def test_runtime_dependencies_exclude_training_stack():
    proj = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    runtime = _names(proj["dependencies"])
    assert not runtime & {"lightgbm", "pandas", "torch", "scikit-learn"}
    assert {"lightgbm", "pandas"} <= _names(proj["optional-dependencies"]["train"])
    assert "miepython>=3,<4" in proj["dependencies"]  # 3.3 changed single_sphere; pin the major


def test_pycine_runtime_dependency_pinned_and_bundled():
    proj = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert "pycine>=0.3,<0.4" in proj["dependencies"]
    assert "pycine==0.3.2" in (ROOT / "packaging" / "constraints.txt").read_text(encoding="utf-8").splitlines()
    spec = (ROOT / "packaging" / "sprayod_gui.spec").read_text(encoding="utf-8")
    assert '"pycine.cine"' in spec and 'module_collection_mode={"pycine": "py"}' in spec
    assert "pycine" in (ROOT / "packaging" / "licenses" / "THIRD_PARTY_NOTICES.txt").read_text(encoding="utf-8")
