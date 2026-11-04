# sprayod

sprayod corrects the multiple-scattering bias in spray optical depth (OD). It maps the measured OD, the diffuser half-angle, the collection angle θc of the camera and the droplet diameter to the true OD.

## Important limits

- The correction is simulation-based. It comes from Monte Carlo simulations of uniform media.
- This package makes no claim of absolute accuracy against experiments.
- Applying the model pixel by pixel to a non-uniform spray is an approximation.
- The diffuser angle is the HALF angle. A diffuser with a 20 deg full angle needs `--half-angle 10`.

## Install

```
pip install -e .
```

Python 3.10 or newer is required. The correction engine itself (LUT interpolation) uses numpy only. The package needs scipy, miepython 3.x (3.0 or newer, older than 4; tested with 3.0.2 and 3.3.0), tifffile, h5py, matplotlib, Pillow and imageio for domain lookup, Mie, file I/O and previews. It does not need pandas, LightGBM, PyTorch or scikit-learn. These are only for training and the tests: use `pip install -e .[train,dev]` to rebuild the model or run the tests (see docs/training.md).

## Quick start

```
sprayod correct --input-type raw --input frames.npz --key frames --i0 i0.npz --i0-key i0 \
    --half-angle 10 --diameter 7 --focal 135 --fnumber 2.8 --distance 1230 --out result
```

The camera is the collection half-angle θc = atan(D / (2z)) (D: entrance-pupil diameter, z: distance from the spray to the lens). Give it with `--collection-angle DEG`, or with `--focal`, `--fnumber` and `--distance` (or `--magnification`) as above; not both.

Input types: `raw` (I and I0 images), `odmap` (OD maps, you give the log base), `plvf` (projected liquid volume fraction). See [docs/usage.md](docs/usage.md) for all options, outputs and flag bits.

A real spray test set is in `examples/g2_plvf` (iso-octane ECN Spray G2 PLVF, 4 frames). Its `README.md` gives the settings and the expected result. The exe folder contains the same set.

A synthetic example is in `examples/make_synthetic_raw.py`. Its data are labeled "SYNTHETIC - not measurement data".

## GUI and Windows exe

![sprayod GUI](docs/img/gui.png)

The screenshot shows a run on the built-in self-test PLVF stack (SYNTHETIC - not measurement data).

- GUI with Python: `pip install -e .[gui]`, then `sprayod-gui`.
- Without Python: unzip `sprayod-gui-<version>-win64.zip` and run `sprayod-gui.exe`. No installation is necessary. The lab gives out the zip file (there is no public release yet). You can also build the exe folder yourself with `packaging\build_exe.ps1` (see docs/usage.md).
- Fill in four groups (Input, Spray, Collection angle, Output), push Run, look at the results, then push Export.
- The diffuser half-angle is HALF of the full diffuser angle. You must select the OD base (odmap) or the PLVF unit (plvf). The GUI has no default for them.
- The gray shaded parts of the correction curve are outside the supported range. There, the corrected value is the table limit and is not physical (flag bit 1).
- Self-test (no window): `sprayod-gui.exe --self-test DIR` writes `DIR\selftest.json`. Exit code 0 means that the result is equal to the reference.
- The exe is not signed. Windows SmartScreen can warn: use "More info", "Run anyway" only for the zip file that you got from the lab or built yourself.
- Qt (PySide6) is LGPL v3. The licence texts are in the `LICENSES` folder of the exe. The exe is a folder build, so you can replace the Qt DLLs.

See [docs/usage.md](docs/usage.md) for the full GUI and exe instructions.

User guides for exe users (PDF, also in the exe folder): [English](docs/user_guide/sprayod_User_Guide.pdf), [Korean](docs/user_guide/sprayod_사용자_설명서.pdf).

## Validity domain

| Parameter | Range |
|---|---|
| Diffuser half-angle | 0 to 30 deg |
| Collection angle θc | 0.394–3.141° |
| Droplet diameter | 2.5 to 21.5 um |
| Wavelength / refractive index | 525 nm / 1.395 (warning if different) |

A condition outside this domain stops with an error. A pixel outside the supported measured-OD range gets flag bit 1.

## Engine

The engine is a 4-D lookup table (LUT). It is built from the hybrid machine-learning model. It is monotone in the measured OD. The interpolation uses numpy only. The measured time was 6.2 s for 1e8 pixels. This was one run on the author's desktop (16-thread CPU, Python 3.12) on 2026-10-15. Your time can differ.

V1 holdout results:

| Engine | RMSE | MAE |
|---|---|---|
| Hybrid model | 0.0871 | 0.0470 |
| LUT | 0.0879 | 0.0480 |

We chose the LUT variant and its acceptance threshold (1.025) after we saw the V1 holdout numbers. The LUT numbers are therefore not an untouched holdout estimate. See [docs/paper_notes.md](docs/paper_notes.md).

## License

MIT
