# sprayod usage

## What the tool does

`sprayod correct` reads a measured optical depth (OD) and writes the corrected OD. The correction removes the bias from multiple scattering.

The correction is simulation-based. It makes no claim of absolute accuracy against experiments. The model was trained on uniform media. The tool applies it pixel by pixel. This is an approximation for a real spray.

## Install

```
pip install -e .
sprayod correct --help
```

The curve for each pixel uses numpy only. The single-scattering ratio R needs scipy and miepython. The package needs scipy, miepython 3.x (3.0 or newer, older than 4; tested with 3.0.2 and 3.3.0), tifffile, h5py, matplotlib, Pillow and imageio for domain lookup, Mie, file I/O and previews. It does not need pandas, LightGBM, PyTorch or scikit-learn. These are only for training and the tests: use `pip install -e .[train,dev]` to rebuild the model or run the tests (see docs/training.md).

## Graphical user interface (GUI)

![sprayod GUI](img/gui.png)

The screenshot shows a run on the built-in self-test PLVF stack (SYNTHETIC - not measurement data).

### Launch

- From Python: `pip install -e .[gui]`, then run `sprayod-gui` (or `python -m sprayod.gui`).
- Without Python: use the Windows exe. See "Windows exe" below.

### The four steps

Fill in the four groups on the left from top to bottom. Then push **Run**.

1. **Input.** Select the input type (`raw`, `odmap` or `plvf`) and the input file (also a Phantom `.cine` video) or image folder. The form shows only the fields for that input type. "Frames (start:stop[:step])" selects input frames (see "Frame ranges" below); empty means all frames.
   - `odmap`: you must select the OD logarithm base (`e` or `10`). The GUI has no default. A wrong base gives a 2.3 times error.
   - `plvf`: you must select the PLVF unit (`mm` or `um`). The GUI has no default.
   - `raw`: give the I0 image, or "I0 frames" (then I0 is the mean of these frames; with the I0 file empty, they come from the input file). The dark image, "Dark frames", ROI and saturation level are optional.
2. **Spray.** Give the diffuser half-angle and the droplet diameter. Keep the wavelength (525 nm) and the refractive index (1.395) unless you know that they are different.
   - Warning: the half-angle is HALF of the full diffuser angle. A diffuser with a 20 deg full angle needs 10.
3. **Collection angle.** Give the collection half-angle θc directly (tick "Enter the collection angle directly"), or give the focal length, the F-number and the working distance (or the magnification). The GUI shows θc below the fields. Check it before you push Run.
4. **Output.** Select the output folder and the format (`npz`, `tif` or `mat`). You can also select the folder when you push Export.

The calculation runs in the background. The progress bar shows the stage. If a field is not correct, the status line under the buttons tells you which field to change. If the condition is outside the validity domain, the GUI shows an error and does not run.

### Results

The right side shows the result of the run:

- The measured OD and the corrected OD for one frame. Use the frame slider to see other frames. The images are for display only (color scale 0 to 8).
- The histogram of the measured OD and the corrected OD.
- The correction curve (measured OD to corrected OD) for this condition. The gray shaded parts are "outside supported range". There, the corrected value is the curve edge. It is not physical. Pixels in these parts get flag bit 1.
- The flagged fraction (pixels with any flag) and the warnings. See "Validity domain and flags" below for the flag bits.

If you change an input after a run, the GUI removes the result and disables Export. Push Run again. A change of the output folder, the format or the image settings does not remove the result.

### Export

Push **Export…** to write the result. The GUI writes the same files as `sprayod correct` (see "Outputs" below): `tau_true`, `flags`, `plvf_true` (plvf input only), `metadata.json` and the previews. If the folder has results from an earlier run, the GUI replaces them.

## Windows exe

Students and colleagues without Python can use the Windows exe.

1. Get the zip file (`sprayod-gui-<version>-win64.zip`) from the lab. There is no public release yet. Or build the exe folder yourself with `packaging\build_exe.ps1` (see the build instructions below); then you can skip step 2.
2. Unzip it to a folder. Keep all files in the folder together.
3. Run `sprayod-gui.exe` in the `sprayod-gui` folder.

No installation and no Python are necessary. The first start can take some seconds, because Windows scans the files.

The exe folder contains a real spray test set: `examples\g2_plvf` (iso-octane ECN Spray G2 PLVF, 4 frames). Its `README.md` gives the settings to type in the GUI and the expected result. Use it to check that the exe works on your PC.

The exe has no code signature. Windows SmartScreen can show "Windows protected your PC". Click "More info", then "Run anyway". Do this only for the zip file that you got from the lab or built yourself. Do not do this for an exe from an unknown source.

Self-test: this command does a headless check of the exe. It opens no window.

```
sprayod-gui.exe --self-test C:\temp\sprayod-selftest
```

The exe has no console, so the result goes to `selftest.json` in the folder you give. This file has:

- `tau_true_sha256`: the SHA-256 hash of the corrected OD, and `reference_tau_sha256`: the hash that this version of sprayod must give.
- `reference_values`: some corrected OD values with their reference values and the difference (`drift`). `max_abs_drift` is the largest difference. The tolerance is 1e-6.
- `ok`: true if the hash is equal to the reference and all values are in the tolerance.
- `collection_half_angle_deg` (1.122814) and the list of written files.

| Exit code | Meaning |
|---|---|
| 0 | The result is equal to the reference. |
| 1 | Error. The folder has `selftest_error.txt`. |
| 2 | The folder is missing in the command. |
| 3 | The result is different from the reference. See `max_abs_drift` for the size of the difference. |

With Python, `python -m sprayod.gui --self-test DIR` must give the same result.

The self-test input is a built-in synthetic PLVF stack (4 x 32 x 32). It is SYNTHETIC - not measurement data. The self-test checks that the program runs and gives the same numbers as the reference build. It does not check accuracy against experiments.

`BUILD_VERSIONS.txt` (next to `sprayod-gui.exe`) lists the Python version and the exact package versions in the exe.

License note: the GUI uses Qt through PySide6. Qt and PySide6 are licensed under the LGPL v3. The licence texts are in the `LICENSES` folder next to `sprayod-gui.exe`: `LGPL-3.0.txt`, `GPL-3.0.txt` (the LGPL v3 refers to it), `THIRD_PARTY_NOTICES.txt` and `LICENSE.txt` (sprayod, MIT). The package metadata of PySide6 and shiboken6 is in `_internal\*.dist-info`. The exe is a folder ("onedir") build, not one file. The Qt DLLs (`Qt6*.dll` in the `_internal` folder) and the PySide6 modules are separate files. You can replace them with your own build of the same Qt version.

To build the exe yourself, run `powershell -File packaging\build_exe.ps1`. The script makes a clean virtual environment in `build\venv` (or brings an existing one to the pinned versions), installs `sprayod[gui,build]` with the versions in `packaging\constraints.txt`, builds the exe, writes `BUILD_VERSIONS.txt` (git commit, clean or dirty work tree, package versions) and runs the self-test. The build fails if the self-test hash is different from the reference. The result is `dist\sprayod-gui\sprayod-gui.exe`. Do not build from a large Python installation with `-NoVenv`: the bundle can then get other packages (for example CUDA or OpenCV) and become very large.

## Collection angle and diffuser inputs

| Option | Meaning |
|---|---|
| `--half-angle` | Diffuser HALF angle in deg (0 to 30). |
| `--diameter` | Droplet diameter in um (2.5 to 21.5). |
| `--collection-angle` | Collection half-angle θc in deg (0.394–3.141°). Use it instead of the lens options. |
| `--focal`, `--fnumber` | Lens focal length (mm) and F-number. |
| `--distance` or `--magnification` | Working distance (mm) or magnification. Give one. |

Give the camera in one of two ways: `--collection-angle`, or `--focal`, `--fnumber` and `--distance` (or `--magnification`). Both together, or neither, is an error.

Warning: the half angle is not the full angle. A diffuser with a 20 deg full angle needs `--half-angle 10`. Check the definition in your diffuser data sheet. The G2 example below uses 10 deg as a working assumption. We did not verify this definition.

### Collection angle θc

The collection angle θc is the half-angle of the cone of light that the lens collects:

θc = atan(D / (2z)),  with D = f / N for a lens: tan θc = f / (2 N z).

D is the entrance-pupil diameter, f the focal length, N the F-number and z the distance from the spray plane to the lens (mm). With `--magnification m`, z = f (1 + m) / m. This is an on-axis approximation: it ignores the change of the collection cone for off-axis points.

The simulations used F 1–8 of a 135 mm lens at 1230 mm, that is θc 0.394–3.141°. The values `--focal 135 --fnumber 2.8 --distance 1230` reproduce the simulation camera (θc = 1.122813596°, the same as `--collection-angle 1.122813596`). Internally the tool converts θc back to the F-number of that 135 mm lens (`internal_ref_fstop` in `metadata.json`), because the model uses it as an input. For a real experiment, use the real focal length and the real working distance. The published paper gives only f/2.8 and 0.191 mm/px. The focal length and working distance of the real experiment are unknown to us.

## Validity domain and flags

| Parameter | Range |
|---|---|
| Diffuser half-angle | 0 to 30 deg |
| Collection angle θc | 0.394–3.141° |
| Droplet diameter | 2.5 to 21.5 um |

A condition outside the domain gives an error. A wavelength other than 525 nm, or a refractive index other than 1.395, gives a warning in `metadata.json`.

Each output pixel has a flag value. The bits add up.

| Bit | Meaning |
|---|---|
| 1 | Measured OD is outside the supported range for this condition: above the upper bound, or more than 0.25 below the lower bound. Small negative OD from background noise (down to -0.25 for the current model) is not flagged. Its corrected value is about 0. |
| 2 | Measured OD is NaN (for example, I is zero or negative). |
| 4 | I0 pixel is saturated (raw input with `--saturation`). |
| 8 | Measured OD is above the trusted range of the model (`trusted_tau_meas_max` in the model card). The flag uses measured OD. The shipped card sets the limit to 1.0 from the V2d test of the shipped `a2_mlp` model (1 mm ROI) with the V2c rule: the highest measured-OD bin from 0 with RMSE ≤ 0.132 is 0–1. For reference, the V2d RMSE by **true**-OD bin (not measured-OD bin) is 0.047 (0–1), 0.059 (1–2), 0.073 (2–4), 0.190 (4–6), 0.216 (6–8). The earlier models gave the same ceiling (V2c test of S1, V2b test of A1). The corrected value is still computed; use it with a larger expected error. |

`flag_fraction` in `metadata.json` is the fraction of pixels with any flag. Do not use pixels with bit 1, 2 or 4 for quantitative work. Bit 8 alone means a larger expected error, not an invalid value.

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
- You must give `--i0` or `--i0-frames`.

I0 and dark from frames of the same video:

```
sprayod correct --input-type raw --input "MeOH_Norm_Ta333_Tf293_Pa100_DEG00_(1).cine" --frames 4:70 --i0-frames 0:4 \
    [--dark-frames START:STOP] --half-angle 10 --diameter 10 --focal 135 --fnumber 2.8 --distance 1230 --out result
```

- `--i0-frames` without `--i0`: the tool reads these frames from the INPUT file and averages them to one I0 image. Use frames without spray (before the injection).
- `--i0-frames` with `--i0`: the tool reads these frames from the `--i0` file and also averages them to one I0 image. (Without `--i0-frames`, the stack rule above applies.)
- `--dark-frames` works the same way with `--dark` (for example frames with the light off).
- With `--saturation`, every I0 frame is tested before the average.
- When the I0 frames come from a `.cine` file and `--saturation` is not given, the tool uses the automatic level WhiteLevel − BlackLevel from the cine header (4000 for black 64 and white 4064). `metadata.json` records it in `saturation`. A `--saturation` value for a cine file is in the same units: counts above the black level.
- If the I0 (or dark) frames of the input file overlap the `--frames`, the tool gives a warning.
- `metadata.json` records `i0_source` and `dark_source`: file, key, frames, the number of frames averaged and the frame count of the file.
- To find the frames without spray, plot the mean intensity of each frame against the frame number. Take a quiet range before the injection.
- OD needs a back-lit (extinction) image: the spray makes the image darker. A scattered-light image (bright spray on a dark background) gives no valid OD.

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

| Input | Notes |
|---|---|
| `.npy`, `.npz` | Use `--key` if the npz file has more than one array. |
| `.mat` | MATLAB v5 and v7.3, also cell arrays of frames. |
| `.tif`, `.tiff` | One multi-page stack. |
| `.cine` | Phantom high-speed camera video: uncompressed, monochrome, 16-bit storage (for example 12-bit images). The tool reads only the frames in `--frames`. |
| Image folder | One file per frame: `.png`, `.tif`/`.tiff`, `.bmp` or `.jpg`/`.jpeg`. Grayscale only. |

Arrays must have shape (frames, H, W) or (H, W). A 2-D array is one frame. Other shapes give an error.

The tool does not read AVI, MP4 or other video formats. They store compressed (lossy) 8-bit images. The compression changes the intensities, and 8 bits are too few for OD. Export the frames from the camera software as `.cine`, TIFF or PNG instead.

Give the whole stack in one file. You do not need to split it into frames. A MATLAB cell array of frames (for example `PLVF.mat`, a 1 x 400 cell of 512 x 512 frames) loads as one (400, 512, 512) stack in cell order. All cells must have the same shape.

### Frame ranges

`--frames START:STOP[:STEP]` selects the input frames. It works for all input types and all file types.

- The first frame is 0. STOP is not included: `200:400` is frames 200 to 399 (200 frames).
- STEP is optional: `0:1000:10` is every 10th frame. Negative numbers are not allowed.
- `200:` is frame 200 to the end. A STOP after the last frame is cut to the last frame (Python slice rules).
- `--i0-frames` and `--dark-frames` use the same syntax.
- `metadata.json` records `input_frames`: the range, the number of frames used and the frame count of the file.

### Phantom .cine

- The tool reads the header (frame rate, image count, first image number, bit depth). `metadata.json` records it in `input_cine`.
- Only uncompressed, monochrome cine files with 16-bit storage (for example 12-bit images) are supported. The tool refuses compressed, colour and 8-bit cine files.
- Values: raw counts − BlackLevel of the header (for example 64), as float32. There is no clipping and no rounding: dark noise below the black level gives small negative values. OD = −ln(I/I0) uses these values. `metadata.json` records `black_level`, `white_level`, `real_bpp` and the units in `input_cine` (and `i0_source` / `dark_source`).
- A file that is not a readable cine (wrong type, 0 images, truncated) gives the error "not a readable Phantom cine file".
- A stack larger than 4 GB (as float32) gives an error. Select fewer frames with `--frames` (or `--i0-frames`, `--dark-frames`; the message names the option). For example, 14,881 frames of 304 x 304 need 5.5 GB.
- Time labels: see "Images and animation". Image numbers count from the camera trigger (image 0).

### Image folders

- The tool reads the files in natural name order (`f_2.png` before `f_10.png`). With `--frames`, it reads only the selected files.
- One image type per folder (`.tif` and `.tiff` count as one type, `.jpg` and `.jpeg` too). Mixed types give an error with the list of extensions. The tool ignores other files.
- The files must be grayscale. 16-bit TIFF and PNG keep their 16-bit values. The tool refuses palette (indexed-color) and colour (RGB) images, because their values are not intensities.
- JPEG: the tool reads it, but it gives the warning "JPEG is lossy; intensities are changed; OD is biased". The warning goes to the screen (CLI) or the status line (GUI) and to `metadata.json`. Use PNG or TIFF if you can.
- `metadata.json` records the files used (`input_files`, `i0_files`, `dark_files`: count, first, last, and all names up to 50 files).

## Outputs

The tool writes these files to `--out`. `--format` selects `npz`, `tif` or `mat` for the arrays.

| File | Content |
|---|---|
| `tau_true` | Corrected OD (natural log). |
| `plvf_true` | Corrected PLVF (plvf input only). |
| `flags` | Flag bits per pixel. |
| `metadata.json` | Arguments, camera, Q_ext, warnings, `flag_fraction`, hashes of the model file (`model_sha256`) and of the model card (`card_sha256`), frames used, I0/dark source, cine header, image file order, time. |
| `preview.png`, `preview.gif` | Display only. Use the arrays for quantitative work. |
| `images/frame_0001.png` …, `images/animation.gif` | Only with `--images`. Display only. See "Images and animation". |

If `--out` already has results from an earlier run, the tool replaces them. It also deletes the earlier output files that this run does not write (for example `plvf_true.*`, `preview.gif`, or arrays in a different `--format`). It does not touch other files in the folder.

## Images and animation

Use `--images` to write viewable images to the folder `images` in `--out`. The images are for display only. Use the saved arrays for quantitative work.

| Option | Default | Effect |
|---|---|---|
| `--images png,gif` | none | `png`: one PNG per frame (`frame_0001.png`, …). `gif`: one animation (`animation.gif`). Give one or both. |
| `--image-scale {fixed,auto}` | `fixed` | `fixed`: colour scale τ 0 to 8 for all frames. `auto`: 0 to the 99th percentile of the corrected τ of all frames (minimum 0.1). The scale is the same for all frames. |
| `--frame-rate HZ` | none (`.cine`: the header) | Camera frame rate. The frame labels show the time in ms (for example `t = 1.786 ms`). |
| `--time-offset-ms MS` | 0 | Time of the first frame in ms. Use it with `--frame-rate` only. With `--times-key`, the tool stops with an error. |
| `--times-key KEY` | none | Name of a 1-D array of frame times in ms in the input npz/mat file. Do not use it with `--frame-rate`. |
| `--gif-fps FPS` | 10 | GIF playback speed (more than 0, at most 50). Most GIF viewers play faster rates slower. |
| `--gif-step N` | 1 | The GIF uses every Nth frame (frames 1, 1+N, 1+2N, …). |

Each image has two panels: measured τ and corrected τ. The two panels use the same colour scale. Pixels without a value (NaN) are magenta.

Time labels:

- With `--frame-rate`, the time of frame k is `offset + 1000 × (k − 1) / frame rate` ms.
- Without `--time-offset-ms`, the time is from the first frame. The image then shows "time from first frame". The start of injection (SOI) is not known for the G2 data, so the time is not time after SOI.
- With `--times-key`, the tool uses the times in the file. The array must have one value per frame.
- `.cine` input without `--frame-rate` and `--times-key`: the time is image number / frame rate from the cine header, in ms from the camera trigger (image 0). The image shows "time from camera trigger". `metadata.json` records `time_source: "cine header"`. `--time-offset-ms` adds a shift (recorded as `time_offset_ms`). `--frame-rate` replaces the header time (time from the first selected frame).
- Without a frame rate or a times key, the label is the frame number (`Frame 3/400`).

The GUI has the same settings in the Output box: "Frame PNGs", "GIF animation", "Colour scale", "Frame rate (Hz)", "Time of first frame (ms)", "GIF fps" and "GIF: every Nth frame". A change of these settings does not remove the result.

GIF size: the GIF frames are 1000 × 480 pixels. For 400 frames, use `--gif-step 4` or more. With `--gif-step 4`, the 400-frame G2 set gave a 3.1 MB GIF (100 frames) and 21 MB of PNGs. The image export took about 19 s more than the export without images. This was one run on the author's desktop (16-thread CPU, Python 3.12) on 2026-10-16. Your time can differ.

ROI mode (`--roi`) gives one value per frame. It has no images: the tool writes the other outputs and gives a warning.

A new export with images first writes the new images. Then it deletes the earlier `frame_*.png` and `animation.gif` in `images` that it did not write. If the image export fails, the earlier images stay. An export without `--images` deletes the earlier `frame_*.png` and `animation.gif`. It removes the folder `images` only when the folder is then empty. The tool does not touch other files.

## Model

The shipped correction model is `a2_mlp` (engine name in the model card). It has two parts:

- **Single-scattering part.** The Nunes single-scattering ratio R(HA, collection angle, d) gives τ_true ≈ τ_meas / R. The tool computes R once for each condition. It takes about 3 s and the tool keeps the result for the next call in the same process.
- **Residual part.** A 5-member MLP ensemble (3 hidden layers × 128, SiLU) gives a residual r, so that τ_true = τ_meas / R + r. It is trained on 16 192 rows from 960 simulated conditions (the 840-condition training grid, the V2 and V2b sets, and 144 active-learning runs). V2c, V2d and the G spray data are not used for training. The tool evaluates the ensemble on 411 measured-OD points (−0.2 to 8, step 0.02), shifts the curve to zero at τ = 0 and makes it monotone (`a1.assemble_curve`).

The result for one condition is a curve from measured OD to true OD. The tool applies the curve to every pixel. Pixel work uses numpy only. The first call for a new condition takes about 3 s more (cold start, measured 2.8 s for `Corrector().correct(np.zeros(1), Condition(10, 2.8, 7))` on the author's desktop, Python 3.12, 2026-11-06; your time can differ). The model file is `src/sprayod/models/mlp.npz` (weights of the ensemble, numpy forward pass on 411 measured-OD points per condition, about 10 ms). Its card is `model_card.json` (`"engine": "a2_mlp"`). The earlier A1 table (`"engine": "a1_resid_nunes"`, `lut.npz`) is kept in `tests/data/a1_model` and still loads with `Corrector(model_dir=...)`.

The curve covers true OD from 0 to 8 (the training range). **Limit at small τ:** the training points start at true OD 0.5. Below that point the curve is a straight line from 0 (origin rule in the model card), not a trained value. Example: HA 30°, F 2.8, d 7 µm, measured τ 0.03 / 0.05 / 0.10 give 0.148 / 0.247 / 0.496. A measured OD above the supported range for the condition gets flag bit 1. Its corrected value is the curve edge (up to 8). This value is not physical.

Validation status (fresh web simulations, 1 mm ROI; details in [docs/results/2026-11-20-v2d-sota.md](results/2026-11-20-v2d-sota.md)):

| Set | Model | RMSE | Result |
|---|---|---|---|
| V2 (384 points, selection set) | A1 (earlier) | about **0.19** (old v1 LUT about **0.36**) | not independent: used to select A1 |
| V2c Gate 1 (48 runs) | S1 ExtraTrees table (earlier) | **0.154** | fail (limit 0.132) |
| V2c Gate 2 (same 48 runs) | post-AL ExtraTrees table (earlier) | **0.154** | fail (limit 0.132) |
| V2d (48 runs, 384 points, scored once) | `a2_mlp` (shipped) | **0.160** (60 % ROI **0.134**) | lowest of the 5 compared methods; **not SOTA** under the frozen rule |

- V2d compares 5 methods: `a2_mlp` 0.160, post-AL ExtraTrees table 0.195, S1 table 0.208, v1 model 0.393, physics only (τ/R) 0.670. No correction gives 3.06.
- The SOTA rule (frozen before the runs) needs the lowest RMSE AND a paired condition-bootstrap 95 % CI of RMSE(a2_mlp) − RMSE(best other) below 0. The CI is [−0.078, +0.011]. It includes 0, so the verdict is "not SOTA".
- V2d RMSE of `a2_mlp` by true-OD bin: 0.047 (0–1), 0.059 (1–2), 0.073 (2–4), 0.190 (4–6), 0.216 (6–8). The trusted range by the V2c measured-OD bin rule is τ_meas ≤ 1 (flag bit 8).
- No experimental absolute-accuracy check exists.
- The old v1 model (4-D lookup table, V1 holdout RMSE 0.0879) is kept for rollback tests in `tests/data/v1_model`. See [paper_notes.md](paper_notes.md).

## Real spray test set: iso-octane ECN Spray G2 PLVF (4 frames)

The repository and the exe folder contain `examples/g2_plvf`: 4 frames (MATLAB cells 36, 53, 86 and 120) of the G2 PLVF, float32, unit mm.
The folder `README.md` gives the settings and the expected result. `expected_summary.json` gives the exact values and the SHA-256 of `tau_true`. The test `tests/test_example_g2.py` checks that the package reproduces them.

```
sprayod correct --input-type plvf --input examples/g2_plvf/iso_octane_G2_PLVF_4frames.npz --key plvf --plvf-unit mm --q-ext auto --half-angle 10 --diameter 7 --focal 135 --fnumber 2.8 --distance 1230 --out g2_out
```

This set shows that the tool runs on real data. It does not validate the correction (there is no independent true OD).

To also write images with the time in ms, add `--images png,gif --times-key time_from_first_cell_ms` (see "Images and animation").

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
- Early frames (36 and 53) have 11 to 19 percent of the spray pixels flagged (measured OD above the supported range). The corrected OD is at the curve edge (up to 8) there. These pixels are not quantitative.

## Synthetic example

```
python examples/make_synthetic_raw.py examples/private/synthetic
```

The script writes labeled data: "SYNTHETIC - not measurement data". Use it to test the raw input type.
