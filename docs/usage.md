# sprayod usage

## What the tool does

`sprayod correct` reads a measured optical depth (OD) and writes the corrected OD. The correction removes the bias from multiple scattering.

The correction is simulation-based. It makes no claim of absolute accuracy against experiments. The model was trained on uniform media. The tool applies it pixel by pixel. This is an approximation for a real spray.

## Install

```
pip install -e .
sprayod correct --help
```

The correction engine itself (LUT interpolation) uses numpy only. The package needs scipy, miepython (3.0 or newer), tifffile, h5py, matplotlib, Pillow and imageio for domain lookup, Mie, file I/O and previews. It does not need pandas, LightGBM, PyTorch or scikit-learn. These are only for training and the tests: use `pip install -e .[train,dev]` to rebuild the model or run the tests (see docs/training.md).

## Camera and diffuser inputs

| Option | Meaning |
|---|---|
| `--half-angle` | Diffuser HALF angle in deg (0 to 30). |
| `--diameter` | Droplet diameter in um (2.5 to 21.5). |
| `--focal`, `--fnumber` | Lens focal length (mm) and F-number. |
| `--distance` or `--magnification` | Working distance (mm) or magnification. Give one. |

Warning: the half angle is not the full angle. A diffuser with a 20 deg full angle needs `--half-angle 10`. Check the definition in your diffuser data sheet. The G2 example below uses 10 deg as a working assumption. We did not verify this definition.

The tool computes the equivalent F-stop N_eq from focal length, F-number and distance. The values `--focal 135 --fnumber 2.8 --distance 1230` reproduce the simulation camera (N_eq = 2.8). For a real experiment, use the real focal length and the real working distance. The published paper gives only f/2.8 and 0.191 mm/px. The focal length and working distance of the real experiment are unknown to us.

## Validity domain and flags

| Parameter | Range |
|---|---|
| Diffuser half-angle | 0 to 30 deg |
| N_eq | 1 to 8 |
| Droplet diameter | 2.5 to 21.5 um |

A condition outside the domain gives an error. A wavelength other than 525 nm, or a refractive index other than 1.395, gives a warning in `metadata.json`.

Each output pixel has a flag value. The bits add up.

| Bit | Meaning |
|---|---|
| 1 | Measured OD is outside the supported range for this condition: above the upper bound, or more than 0.25 below the lower bound. Small negative OD from background noise (down to -0.25 for the current table) is not flagged. Its corrected value is about 0. |
| 2 | Measured OD is NaN (for example, I is zero or negative). |
| 4 | I0 pixel is saturated (raw input with `--saturation`). |

`flag_fraction` in `metadata.json` is the fraction of pixels with any flag. Do not use flagged pixels for quantitative work.

## The three input types

### raw (I and I0 images)

```
sprayod correct --input-type raw --input frames.npz --key frames --i0 i0.npz --i0-key i0 \
    [--dark dark.npz --dark-key dark] [--roi y0:y1,x0:x1] [--saturation LEVEL] \
    --half-angle 10 --diameter 7 --focal 135 --fnumber 2.8 --distance 1230 --out result
```

- OD = -ln((I - dark) / (I0 - dark)). The log is natural.
- With `--roi`, the tool gives one OD per frame from the ROI means.
- `--saturation LEVEL` flags pixels where I0 is at or above LEVEL (bit 4).
- I0 (and dark) can be one image or a stack. A stack with the same frame count as I is used frame by frame. A stack with a different frame count is averaged to one image, and `metadata.json` records `i0_frames_averaged` (or `dark_frames_averaged`). With `--saturation`, a pixel is flagged if it is saturated in any I0 frame.

### odmap (OD maps)

```
sprayod correct --input-type odmap --input od.npz --key od --od-base e ...
```

- You must give `--od-base e` or `--od-base 10`. A wrong base gives a 2.3 times error.

### plvf (projected liquid volume fraction)

```
sprayod correct --input-type plvf --input plvf.npz --key plvf --plvf-unit mm --q-ext auto ...
```

- You must give `--plvf-unit mm` or `um`.
- The tool converts PLVF to OD with the droplet diameter and the extinction efficiency Q_ext. `--q-ext auto` computes Q_ext with Mie theory (525 nm, n = 1.395). You can give a number instead.
- Give the same Q_ext that was used to make the PLVF file. Otherwise the OD is wrong by the ratio of the two values. `auto` is the Mie value for 525 nm and n = 1.395 (the default `--wavelength` and `--n-particle`).
- The output also has the corrected PLVF (`plvf_true`).
- PLVF is processed data. Re-deriving OD from PLVF uses the Mie and fixed-diameter assumption (7 um in the paper). Treat the result as a relative demonstration. It is not a validation.

## Input files

`--wavelength` and `--n-particle` must be finite numbers above 0. A numeric `--q-ext` must also be a finite number above 0.

Supported: `.npz` (use `--key` if the file has more than one array), `.mat` (v5 and v7.3), `.tif`, and a folder of PNG files. Arrays must have shape (frames, H, W) or (H, W). A 2-D array is one frame. Other shapes give an error.

PNG folder: the tool reads the `.png` files in natural name order (`f_2.png` before `f_10.png`). It records the order in `metadata.json` (`input_files`: count, first, last, and all names up to 50 files). The PNG files must be grayscale. The tool refuses palette (indexed-color) PNG files, because their values are color-table indices, not intensities.

## Outputs

The tool writes these files to `--out`. `--format` selects `npz`, `tif` or `mat` for the arrays.

| File | Content |
|---|---|
| `tau_true` | Corrected OD (natural log). |
| `plvf_true` | Corrected PLVF (plvf input only). |
| `flags` | Flag bits per pixel. |
| `metadata.json` | Arguments, camera, Q_ext, warnings, `flag_fraction`, hashes of the table (`model_sha256`) and of the model card (`card_sha256`), PNG file order, time. |
| `preview.png`, `preview.gif` | Display only. Use the arrays for quantitative work. |

If `--out` already has results from an earlier run, the tool replaces them. It also deletes the earlier output files that this run does not write (for example `plvf_true.*`, `preview.gif`, or arrays in a different `--format`). It does not touch other files in the folder.

## Engine

The engine is a 4-D lookup table. It is built from the hybrid machine-learning model. It is monotone in the measured OD. The interpolation uses numpy only. The measured time was 6.2 s for 1e8 pixels. This was one run on the author's desktop (16-thread CPU, Python 3.12) on 2026-10-15. Your time can differ.

The table covers true OD from 0 to 8 (the training range). A measured OD above the supported range for the condition gets flag bit 1. Its corrected value is the table edge (up to 8). This value is not physical.

V1 holdout: hybrid model RMSE 0.0871, MAE 0.0470. LUT RMSE 0.0879, MAE 0.0480. We chose the LUT variant and its 1.025 threshold after we saw the holdout numbers. See [paper_notes.md](paper_notes.md).

## Example: iso-octane ECN Spray G2 PLVF (400 frames)

```
sprayod correct --input-type plvf --input iso_octane_G2_primary_PLVF_all_400_frames.npz \
    --key plvf --plvf-unit mm --q-ext auto --half-angle 10 --diameter 7 \
    --focal 135 --fnumber 2.8 --distance 1230 --out examples/private/g2_run
```

- The input file is not in this repository. Its redistribution rights are not confirmed.
- Outputs go to `examples/private`. Git ignores this folder.
- The input file is private and not in this repository. You cannot reproduce this run from the repository alone.
- The run took about 32 s for 400 frames of 512 x 512 pixels. This was one run on the author's desktop (16-thread CPU, Python 3.12) on 2026-10-15.
- `flag_fraction` was 0.0020. This is the fraction of ALL pixels (most pixels are background).
- The PLVF unit is mm (= mm3/mm2). The droplet diameter (7 um) and the diffuser half angle (10 deg) are assumptions.
- Early frames (36 and 53) have 11 to 19 percent of the spray pixels flagged (measured OD above the supported range). The corrected OD is at the table edge (up to 8) there. These pixels are not quantitative.

## Synthetic example

```
python examples/make_synthetic_raw.py examples/private/synthetic
```

The script writes labeled data: "SYNTHETIC - not measurement data". Use it to test the raw input type.
