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

Python 3.10 or newer is required. The curve for each pixel uses numpy only. The single-scattering ratio R needs scipy and miepython. The package needs scipy, miepython 3.x (3.0 or newer, older than 4; tested with 3.0.2 and 3.3.0), tifffile, h5py, matplotlib, Pillow and imageio for domain lookup, Mie, file I/O and previews. It does not need pandas, LightGBM, PyTorch or scikit-learn. These are only for training and the tests: use `pip install -e .[train,dev]` to rebuild the model or run the tests (see docs/training.md).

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

## Model

The shipped correction model is `a2_mlp`: the Nunes single-scattering ratio R (computed once for each condition, about 3 s) plus a residual from a 5-member MLP ensemble (3 × 128, numpy forward pass). For each condition the tool makes a 411-point curve from measured OD to true OD and applies it to every pixel.

Validation on fresh simulation hold-out sets (1 mm ROI; the V2c pass limit is RMSE ≤ 0.132; V2d uses the frozen SOTA rule of the V2d protocol):

| Set | Model | RMSE | Result |
|---|---|---|---|
| V2c Gate 1 | S1 ExtraTrees table (earlier) | **0.154** | fail |
| V2c Gate 2 | post-AL ExtraTrees table (earlier) | **0.154** | fail |
| V2d | `a2_mlp` (shipped) | **0.160** (60 % ROI **0.134**) | lowest RMSE of the 5 methods, but **not SOTA** under the frozen paired-bootstrap rule (95 % CI [−0.078, +0.011] includes 0) |

The trusted range is measured OD ≤ 1 (flag bit 8 above it). The error increases with OD: V2d RMSE by true-OD bin 0–1 0.047, 1–2 0.059, 2–4 0.073, 4–6 0.190, 6–8 0.216. There is no experimental absolute-accuracy check. See [docs/usage.md](docs/usage.md) and [docs/results/2026-11-20-v2d-sota.md](docs/results/2026-11-20-v2d-sota.md).

## License

MIT
