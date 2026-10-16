# PyInstaller spec for the sprayod GUI: Windows onedir build, no console.
# Build with packaging/build_exe.ps1 (or: pyinstaller --noconfirm packaging/sprayod_gui.spec).
# onedir (not onefile) keeps the Qt DLLs as separate files, so users can replace them (LGPL).
import os

from PyInstaller.utils.hooks import collect_data_files, collect_submodules, copy_metadata

ROOT = os.path.abspath(os.path.join(SPECPATH, ".."))
SRC = os.path.join(ROOT, "src")

# the correction table and model card, loaded with importlib.resources("sprayod.models")
datas = collect_data_files("sprayod", includes=["models/*.npz", "models/*.json"])
# imageio reads its own version from the package metadata at import time; the other
# dist-info folders carry the licence fields and licence files of the bundled packages
for dist in ("imageio", "PySide6", "PySide6_Essentials", "shiboken6", "numpy", "scipy",
             "matplotlib", "pillow", "h5py", "tifffile", "miepython", "pycine"):
    datas += copy_metadata(dist)

hiddenimports = (
    collect_submodules("sprayod")
    + ["matplotlib.backends.backend_qtagg", "matplotlib.backends.backend_agg"]
    + ["scipy.interpolate", "scipy.io", "scipy.io.matlab"]
    + ["h5py", "tifffile", "imageio", "imageio.v2", "PIL.Image", "PIL.PngImagePlugin"]
    + ["miepython"]
    + ["pycine", "pycine.file", "pycine.raw", "pycine.cine", "pycine.linLUT"]  # not pycine.color (needs cv2)
)

excludes = [
    "torch", "sklearn", "lightgbm", "pandas", "joblib",
    "tkinter", "_tkinter", "matplotlib.backends.backend_tkagg",
    "numba", "llvmlite",  # miepython uses numba only with MIEPYTHON_USE_JIT=1
    "IPython", "jupyter", "notebook", "pytest", "PyQt5", "PyQt6", "PySide2",
    # optional back ends that a full Python install can pull in (array API, imageio plugins)
    "cupy", "cupyx", "jax", "jaxlib", "dask", "pyarrow", "cv2", "av", "imageio_ffmpeg",
    "sympy", "numexpr", "bottleneck", "tensorflow", "xarray", "zarr",
]

a = Analysis(
    [os.path.join(SRC, "sprayod", "gui", "__main__.py")],
    pathex=[SRC],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={
        # Qt plugins: PyInstaller's PySide6 hook adds platforms/qwindows and styles
        "matplotlib": {"backends": ["QtAgg", "Agg"]},
    },
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    # pycine is LGPL-3.0: ship it as plain .py files in _internal\pycine (not inside the PYZ
    # archive) so users can replace it
    module_collection_mode={"pycine": "py"},
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="sprayod-gui",
    debug=False,
    strip=False,
    upx=False,
    console=False,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="sprayod-gui",
)

# licence texts next to sprayod-gui.exe: dist\sprayod-gui\LICENSES
import shutil

lic_dir = os.path.join(DISTPATH, "sprayod-gui", "LICENSES")
os.makedirs(lic_dir, exist_ok=True)
for name in ("LGPL-3.0.txt", "GPL-3.0.txt", "THIRD_PARTY_NOTICES.txt"):
    shutil.copy2(os.path.join(SPECPATH, "licenses", name), lic_dir)

# real spray test set next to sprayod-gui.exe: dist\sprayod-gui\examples\g2_plvf
ex_dir = os.path.join(DISTPATH, "sprayod-gui", "examples", "g2_plvf")
shutil.rmtree(ex_dir, ignore_errors=True)
shutil.copytree(os.path.join(ROOT, "examples", "g2_plvf"), ex_dir)
shutil.copy2(os.path.join(ROOT, "LICENSE"), os.path.join(lic_dir, "LICENSE.txt"))
