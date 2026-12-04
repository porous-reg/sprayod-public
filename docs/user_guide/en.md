<div class="cover" markdown="1">

# sprayod User Guide

**Multiple-scattering correction of spray optical depth (measured OD → true OD)**

sprayod 0.1.0 · Windows program `sprayod-gui.exe` · KAIST CNP² lab

</div>

<div class="toc-title">Contents</div>

[TOC]

<div class="pagebreak"></div>

## 1. What the tool does and why

In a line-of-sight extinction measurement, a light source shines through the spray and a camera records the transmitted intensity. The optical depth (OD, τ) of the spray follows from the intensity ratio.

Droplets scatter light. Some scattered light still reaches the camera. The camera then records too much light, and **the measured OD is lower than the true OD**. This is the multiple-scattering bias. The bias increases with the OD. In a dense spray, the measured OD can be less than half of the true OD.

sprayod removes this bias. For each pixel, it maps the measured OD to the true OD. The map depends on three conditions of your experiment:

- the diffuser half-angle (how wide the light source spreads its light),
- the collection angle θc (how much light the camera lens collects),
- the droplet diameter d.

The map comes from Monte Carlo simulations of light transport in uniform droplet media (Section 7).

![Measured vs true OD](img/00_measured_vs_true.png){: .fig-md}

<p class="caption">Figure 1. Measured OD as a function of the true OD for diffuser half-angles 0–30° (simulation data, f/5.0, d = 8.549 µm). The dashed line is "no bias". A wider diffuser gives a larger bias. sprayod reverses these curves.</p>

## 2. Physical quantities

### 2.1 Optical depth τ

<div class="formula">τ = −ln(I/I0)</div>

- I is the intensity with the spray. I0 is the intensity without the spray (reference image).
- sprayod always uses the **natural logarithm**. For raw images with a dark image: τ = −ln((I − dark)/(I0 − dark)).
- Some software gives the decadic "absorbance" A = −log10(I/I0). Then **τ = A × ln 10 = 2.303 A**. Select the correct base in the GUI (Section 4.2).

### 2.2 Multiple scattering

- Light that a droplet scatters away from the beam is lost to the camera in the ideal case. Then τ is the true extinction.
- In a real setup, some scattered light still reaches the camera. This light raises I, so **the measured τ is lower than the true τ**.
- The effect increases with τ (more scattering events), with the diffuser angle (more light arrives from oblique directions) and with the collection angle of the lens (the lens accepts more scattered light).

### 2.3 Diffuser half-angle

- The diffuser spreads the light of the source. sprayod uses the **half-angle**: half of the full diffuser angle.
- Example: a diffuser with a 20° full angle → enter **10**.
- Check the definition in the data sheet of your diffuser. A full angle entered as a half-angle gives a large error.
- Validated range: **0–30°**.

### 2.4 Collection angle θc

The lens collects light inside a cone. The half-angle of this cone is the collection angle θc. It is the camera input of sprayod:

<div class="formula">θc = atan(D / (2z))</div>

- D = entrance-pupil diameter (mm), z = working distance from the spray plane to the lens (mm).
- **Direct input:** give θc in degrees. GUI: tick "Enter the collection angle directly". CLI: `--collection-angle`.
- **Lens input:** give the focal length f (mm), the F-number N and z. Then D = f / N, and sprayod computes tan θc = f / (2 N z). If you give the magnification m instead of z, sprayod uses the thin-lens relation z = f (1 + m) / m.
- The formula is an on-axis approximation. It ignores the change of the collection cone for points off the optical axis.

| Example | f | N | z | θc |
|---|---|---|---|---|
| Your camera | 85 mm | 2.8 | 500 mm | **1.739°** |
| Simulation camera | 135 mm | 2.8 | 1230 mm | **1.123°** |

- A large θc means that the lens accepts more scattered light, so the bias is larger.
- Validated range: **θc 0.394–3.141°**. The simulations used F 1–8 of a 135 mm lens at 1230 mm. The GUI shows θc live and turns the line red outside this range.
- The model uses the F-number of that 135 mm lens as an input. sprayod converts θc to it internally (`internal_ref_fstop` in `metadata.json`). It is not an input.

### 2.5 Droplet diameter and Q_ext

- d is a representative droplet diameter in µm (for example the Sauter mean diameter). Validated range: **2.5–21.5 µm**.
- The simulations used monodisperse spheres (one diameter).
- Q_ext is the Mie extinction efficiency of one droplet. It is needed only for the PLVF input.
- `auto` computes Q_ext with Mie theory for 525 nm and n = 1.395 in air. Example: **Q_ext(7 µm) ≈ 1.985**.

### 2.6 PLVF (projected liquid volume)

PLVF is the liquid volume per projected area along the line of sight (mm³/mm² = mm). For monodisperse droplets:

<div class="formula">τ = 3 · Q_ext / (2d) · PLVF</div>

- d and PLVF must have the same length unit. sprayod converts the units for you: d is always in µm, and you select the PLVF unit (mm or um).
- Example: PLVF = 0.001 mm = 1 µm, d = 7 µm, Q_ext = 1.985 → τ = 3 × 1.985 / 14 × 1 = 0.425.

### 2.7 Validated domain

| Quantity | Range | Outside the range |
|---|---|---|
| Diffuser half-angle | 0–30° | error, no run |
| Collection angle θc | 0.394–3.141° | error, no run |
| Droplet diameter d | 2.5–21.5 µm | error, no run |
| True OD (training range) | 0–8 | pixel gets flag bit 1, value at the curve edge |
| Wavelength / refractive index | 525 nm / 1.395 | warning (more than 5 nm or 0.02 different) |

### 2.8 Model

- The shipped model is called **a2_mlp**. It has two parts: the Nunes single-scattering ratio **R** and a residual r from a 5-member MLP ensemble (3 × 128), trained on 16 192 simulated points (960 conditions). τ_true = τ_meas / R + r.
- The tool computes R one time for each condition. This takes about **3 s**. The first run after you start the program is slower for this reason.
- The model gives a curve from measured τ to true τ. The tool applies the curve to each pixel.
- Independent check on fresh simulations (V2d, 48 runs, 1 mm ROI, scored once): RMSE **0.160** (60 % ROI **0.134**). This is the lowest of the 5 compared methods (earlier ExtraTrees table 0.195, v1 table 0.393). But the frozen SOTA rule needs a 95 % bootstrap CI below 0 for the difference to the best other method; the CI is [−0.078, +0.011], so the verdict is **"not SOTA"**.
- The earlier ExtraTrees tables failed the V2c check (RMSE **0.154** at Gate 1 and Gate 2, limit 0.132).
- The error increases with τ: V2d RMSE by true-τ bin 0.047 (0–1), 0.059 (1–2), 0.073 (2–4), 0.190 (4–6), 0.216 (6–8). Trusted range: measured τ ≤ 1 (flag bit 8 above it).
- There is no check against an experiment with known true OD. Details: `docs/results/2026-11-20-v2d-sota.md`.

## 3. Install and start

1. Get the zip file `sprayod-gui-<version>-win64.zip` from the lab. Unzip it to a folder. Keep all files in the folder together.
2. Double-click `sprayod-gui.exe`. No installation and no Python are necessary. The first start can take some seconds.
3. The exe has no code signature. Windows SmartScreen can show "Windows protected your PC". Click **More info**, then **Run anyway**. Do this only for the zip file that you got from the lab.

The folder contains:

| Item | Content |
|---|---|
| `sprayod-gui.exe` | The program. |
| `README_EN.txt`, `README_KO.txt` | Short instructions. |
| `sprayod_User_Guide.pdf`, `sprayod_사용자_설명서.pdf` | This guide (English, Korean). |
| `examples\g2_plvf` | Real spray test set (Section 6). |
| `LICENSES` | Licence texts. |
| `BUILD_VERSIONS.txt` | Python and package versions in the exe. |
| `_internal` | Program files. Do not change them. |

**Self-test.** This command checks the exe without a window. Open a Command Prompt in the exe folder and type:

```
sprayod-gui.exe --self-test C:\temp\sprayod-selftest
```

The result goes to `selftest.json` in the folder that you give. `"ok": true` means that the result is equal to the reference of this version. Exit code 0 = equal, 1 = error (see `selftest_error.txt`), 2 = folder missing in the command, 3 = result different from the reference. The self-test uses a built-in SYNTHETIC stack. It checks that the program runs correctly. It does not check accuracy against experiments.

## 4. Step-by-step use of the GUI

![Empty window](img/01_empty_window.png){: .fig-res}

<p class="caption">Figure 2. Window after start. Left: the form with four groups (Input, Spray, Collection angle, Output), the Run and Export buttons, the progress bar and the status line. Right: the results area (empty before a run).</p>

Fill in the four groups from top to bottom. Then click **Run**. Hold the mouse on a field label to see a tooltip. On Korean Windows, the backslash (`\`) in paths shows as ₩ (as in the screenshots).

### 4.1 Input

![Input group](img/02_input.png){: .fig-sm}

Select the **Input type**. The form shows only the fields for this type.

| Input type | Data | Use it when | Extra fields |
|---|---|---|---|
| `raw` | camera images I and I0 | you have the original images | Reference image I0 or I0 frames (required), Dark image, Dark frames, ROI, Saturation level |
| `odmap` | OD maps | your software already computed the OD | OD logarithm base (required) |
| `plvf` | PLVF maps | you only have processed PLVF data | PLVF unit (required), Q_ext |

- **Input file**: a file or a folder of images (use **Folder…**). Give the whole stack (frames, height, width) in one file.

| Input | Notes |
|---|---|
| `.npy`, `.npz`, `.mat` (v5, v7.3), `.tif` | One array or stack. MATLAB cell arrays of frames are also read. |
| `.cine` | Phantom high-speed video: only 16-bit uncompressed monochrome (for example 12-bit images; 8-bit, compressed and colour files are refused). Values = raw counts − black level. Only the selected frames are read. |
| Image folder | One grayscale image per frame: `.png`, `.tif`/`.tiff`, `.bmp` or `.jpg`/`.jpeg`. One type per folder. Natural name order (f_2 before f_10). 16-bit TIFF/PNG keep their values. |

- **JPEG** is lossy: it changes the intensities, so the OD is biased. sprayod reads it but gives the warning "JPEG is lossy; intensities are changed; OD is biased". Use PNG or TIFF if you can.
- **AVI and MP4 are not supported.** They store compressed 8-bit images: the compression changes the intensities and 8 bits are too few for OD. Export `.cine`, TIFF or PNG from the camera software.
- Colour (RGB) and palette images are refused: their values are not intensities.
- **Frames (start:stop[:step])**: the input frames to use. The first frame is 0, and stop is not included: `200:400` = frames 200 to 399. Optional step: `0:1000:10` = every 10th frame. Empty = all frames. A `.cine` file larger than 4 GB (as float32) needs a frame range.
- **Dataset key**: the variable name in the file, for example `plvf` or `PLVF`. A file with one variable needs no key.
- **OD logarithm base** (`odmap`) and **PLVF unit** (`plvf`) have no default. You must select them:
    - a wrong OD base gives an error of **2.3 times** (ln 10);
    - a wrong PLVF unit (mm vs um) gives an error of **1000 times**.
- **Extinction efficiency Q_ext** (`plvf`): `auto`, or a number. Use the same Q_ext that was used to make the PLVF file.
- `raw` only: **ROI** `y0:y1,x0:x1` gives one OD per frame from the ROI means. **Saturation level** flags pixels where I0 is at or above this level.
- `raw` only: **I0 frames** (same syntax as Frames). I0 = the mean of these frames. With **Reference image I0** empty, the frames come from the input file (for example the frames before the injection in the same video). With an I0 file, they come from that file (also averaged). For a cine I0 without a Saturation level, the level is WhiteLevel − BlackLevel from the header. **Dark frames** work the same way. A warning tells you when the I0 frames overlap the input frames.

### 4.2 Spray

![Spray group](img/03_spray.png){: .fig-sm}

- **Diffuser half-angle (°)**: HALF of the full diffuser angle. A 20° diffuser → 10.
- **Droplet diameter (µm)**: representative diameter (Sauter mean).
- **Wavelength (nm)** and **Particle refractive index**: keep 525 and 1.395. The simulations used these values. Other values give a warning.

### 4.3 Collection angle

![Collection angle group](img/04_camera.png){: .fig-sm}

- Direct input: tick "Enter the collection angle directly" and give **Collection angle θc (°)**. The lens fields are then hidden and not used.
- Lens input (default): give **Focal length (mm)**, **F-number** and **Working distance (mm)**. Or tick "Use magnification instead of working distance" and give the **Magnification**.
- The line below the fields shows θc, for example "θc = 1.739°". Check it before you click Run.
- When θc is outside 0.394–3.141°, the line is red and shows "(outside 0.394–3.141°)". A run then stops with a domain error.

![Collection angle outside range](img/04b_camera_outside.png){: .fig-sm}

<p class="caption">Figure 3. F-number 16 at 1230 mm (f = 135 mm) gives θc = 0.196517°: outside 0.394–3.141° (red line).</p>

### 4.4 Output

![Output group](img/05_output.png){: .fig-sm}

| Field | Default | Meaning |
|---|---|---|
| Output folder | empty | Folder for the results. If it is empty, Export asks for a folder. |
| Output format | `npz` | `npz`, `tif` or `mat` for the arrays. |
| Frame PNGs | off | One PNG per frame (measured \| corrected τ) in the folder `images`. |
| GIF animation | off | One `animation.gif` in the folder `images`. |
| Colour scale | fixed 0–8 | `fixed 0–8`: τ 0 to 8 for all frames. `auto`: 0 to the 99th percentile of the corrected τ (minimum 0.1). |
| Frame rate (Hz) | empty | Camera frame rate. The labels then show the time in ms. Empty: the label is the frame number (`.cine`: the time from the camera trigger, from the file header). |
| Time of first frame (ms) | 0 | 0: time from the first frame (the start of injection is not known). |
| GIF fps | 10 | Playback speed, more than 0 and at most 50. |
| GIF: every Nth frame | 1 | The GIF uses frames 1, 1+N, 1+2N, … |

- **Frame rate for the ECN Spray G2 data: 67200 Hz.** Use it only for a stack of consecutive camera frames (for example all 400 G2 frames). The time of frame k is 1000 × (k − 1) / 67200 ms.
- The 4-frame test set (Section 6) is NOT consecutive (cells 36, 53, 86, 120). A frame rate gives wrong time labels there. Leave the frame rate empty.
- For 400 frames, use "GIF: every Nth frame" = 4 or more. Each GIF frame is 1000 × 480 pixels, so a GIF of all frames is large and slow to write.
- A change in the Output group does not remove the result. You can change it after the run.

### 4.5 High-speed video (.cine) with I0 from the same video

Example: a diffused back-illumination (DBI) extinction recording of a methanol spray, `MeOH_Norm_Ta333_Tf293_Pa100_DEG00_(1).cine` (Phantom, 512 × 512 pixels, 12-bit, 17000 frames/s, 201 frames, black level 64).

1. Find the frames without spray. Plot the mean intensity of each frame against the frame number. Frames 0 to 3 are before the injection (the lab's MATLAB analysis also uses frames 1:4 for Io, which is `0:4` here). The image gets darker from frame 5; the darkest frame is about 45.
2. Input type `raw`, Input file: the cine file, **Frames** `4:70` (66 frames).
3. **Reference image I0** empty, **I0 frames** `0:4`. I0 is then the mean of the 4 frames before the injection.
4. Spray: diameter 10 µm (the lab's assumption for this data). Half-angle 10 and camera 135 mm, f/2.8, 1230 mm are placeholders: use your real values.
5. Output: tick Frame PNGs. Leave the Frame rate empty: the labels then show the time from the camera trigger (image number / 17000 Hz; frame 45 = 2.647 ms).

Result (one run on the author's PC, 2026-10-16): about 10 s for 66 frames with images, flagged pixels 1.1 %, measured τ up to 4.8. The measured τ is equal (difference below 1e-6) to −ln((D − 64)/(Io − 64)) computed directly from the raw counts. Without the black-level subtraction (raw counts, as in the lab macro), τ in the spray is about 18 % lower on average.

The values are camera counts above the black level (raw − 64), not clipped. The I0 saturation flag uses WhiteLevel − BlackLevel = 4000 automatically.

The whole file must fit in 4 GB as float32; for a longer movie, select a frame range.

### 4.6 Run

Click **Run**. The calculation runs in the background. The progress bar and the status line show the stage (Loading, Converting, Correcting, Finishing).

- If a field is missing or wrong, a message "Fix these fields: …" names the fields. Nothing runs.
- If the condition is outside the validated domain, a "Run failed" message gives the ranges.
- At the end, the status line shows for example "Done: 4 frames, θc = 1.123°, flagged pixels 0.9%. Press Export to save."
- If you change an input, spray or collection-angle field after the run, the result is removed and Export is disabled. Click Run again.

### 4.7 Results panel

![Results](img/07_results_panel.png){: .fig-res}

<p class="caption">Figure 4. Results for the test set, frame 2/4 (cell 53).</p>

- **Flagged: x %** (top): fraction of ALL pixels with any flag, and the warnings.
- **Frame slider**: selects the frame. The panel starts at the frame with the largest mean measured τ.
- **Measured τ / Corrected τ**: the images of the selected frame. Colour scale 0–8. Display only. NaN pixels are magenta.
- **Histogram**: distribution of measured (blue) and corrected (red) τ of all frames.
- **Correction curve**: the map measured τ → corrected τ for your condition (red). The dotted line is the identity (no correction).
- The **grey region** is "outside supported range (table limit, not physical)". There, the table gives its limit value (the flat part at 8). Pixels in this region get flag bit 1.

### 4.8 Export

Click **Export…**. The status line then shows for example "Saved 6 files to … and 5 images to …\images".

![Export done](img/08_export_done.png){: .fig-md}

<p class="caption">Figure 5. Window after the export (status line at the bottom left).</p>

| File | Content |
|---|---|
| `tau_true.npz` (`.tif`, `.mat`) | Corrected OD (natural log). |
| `flags.npz` | Flag bits per pixel (Section 5). |
| `plvf_true.npz` | Corrected PLVF (only for the plvf input, same unit as the input). |
| `metadata.json` | All settings and checks (Section 5). |
| `preview.png`, `preview.gif` | Quick look. Display only. |
| `images\frame_0001.png` …, `images\animation.gif` | Only with Frame PNGs / GIF animation. Display only. |

- If the folder has results from an earlier run, sprayod replaces them and deletes the old result files that this run does not write. It does not touch other files.
- If an old file cannot be deleted (for example it is open in another program), a message "Old files kept" lists it.

## 5. Reading the results

### 5.1 Flag bits

Each pixel in `flags` has a value. The bits add up (for example 3 = 1 + 2).

| Bit | Meaning |
|---|---|
| 1 | Measured τ is outside the supported range for this condition: above the upper bound, or more than 0.25 below the lower bound. Small negative τ from background noise (down to −0.25) is not flagged; its corrected value is about 0. |
| 2 | Measured τ is NaN (for example I is zero or negative). |
| 4 | I0 pixel is saturated (raw input with a saturation level). |
| 8 | Measured τ is above the trusted range of the model (`trusted_tau_meas_max` in the model card). The flag uses measured τ. The shipped card sets the limit to 1.0 from the V2d test of the shipped a2_mlp model (1 mm ROI) with the V2c rule: the highest measured-τ bin from 0 with RMSE ≤ 0.132 is 0–1. For reference, the V2d RMSE by **true**-τ bin (not measured-τ bin) is 0.047 (0–1), 0.059 (1–2), 0.073 (2–4), 0.190 (4–6), 0.216 (6–8). The earlier models gave the same ceiling (V2c test of S1, V2b test of A1). The corrected value is still computed; use it with a larger expected error. |

- `flag_fraction` (in `metadata.json`, and "Flagged" in the GUI) is the fraction of ALL pixels with any flag. Most pixels are often background, so check the fraction inside the spray also.
- **Do not use pixels with bit 1, 2 or 4 for quantitative work.** Bit 8 alone means a larger expected error, not an invalid value.

### 5.2 Values above the supported range are a model limit

- The model covers true τ from 0 to 8 (the simulation range).
- At small τ the training points start at true OD 0.5. Below that point the curve is a straight line from 0 (origin rule in the model card), not a trained value. Example: HA 30°, F 2.8, d 7 µm, measured τ 0.03 / 0.05 / 0.10 give 0.148 / 0.247 / 0.496.
- A measured τ above the supported range gets the curve edge value (up to 8). The curve there rises toward 8 and these pixels are flagged; they do not always look like a flat area at 8. **This value is not physical.** It only says "the true τ is high, and the model cannot tell how high".

### 5.3 metadata.json

`metadata.json` records:

- all arguments (input file, key, type, unit or base, half-angle, diameter, camera, Q_ext, output format),
- the camera result (`collection_half_angle_deg`, `camera_input`: `angle` or `lens`, `internal_ref_fstop`, `working_distance_mm`) and the Q_ext value used,
- warnings and `flag_fraction`,
- the sprayod version and the SHA-256 hashes of the model file (`model_sha256`) and of the model card (`card_sha256`),
- the frames used (`input_frames`), the I0 and dark source (`i0_source`, `dark_source`: file, frames, number averaged), the cine header (`input_cine`) and the image file order (folder input),
- the image settings (if images were written) and the time (UTC).

Keep `metadata.json` together with the result. It is the record of how the numbers were made. Without it, nobody can repeat or check the result.

### 5.4 Images are display only

`preview.*` and the files in `images` are colour pictures. Their values are rounded and clipped to the colour scale. Use `tau_true`, `plvf_true` and `flags` for all quantitative work.

## 6. Worked example: examples\g2_plvf

The exe folder contains a real spray test set: `examples\g2_plvf\iso_octane_G2_PLVF_4frames.npz`. It has 4 frames (cells 36, 53, 86 and 120 of 400) of the iso-octane ECN Spray G2 PLVF, unit mm. Use it to check the exe on your PC.

| Step | Field | Value |
|---|---|---|
| 1 Input | Input type | `plvf` |
| | Input file | `examples\g2_plvf\iso_octane_G2_PLVF_4frames.npz` |
| | Dataset key | `plvf` |
| | PLVF unit | `mm` |
| | Extinction efficiency Q_ext | `auto` (→ 1.985) |
| 2 Spray | Diffuser half-angle (°) | `10` (20° diffuser; working assumption) |
| | Droplet diameter (µm) | `7` |
| | Wavelength / refractive index | `525` / `1.395` (defaults) |
| 3 Collection angle | Focal length / F-number / Working distance | `135` / `2.8` / `1230` → θc = 1.123° |
| | or Collection angle θc (°), direct | `1.122813596` |
| 4 Output | Output folder, format | any folder, `npz` |
| | Frame rate (Hz) | empty (the 4 frames are not consecutive) |

Expected result (spray region = measured τ > 0.05):

| Frame (cell) | Mean measured τ | Mean corrected τ | Flagged spray pixels |
|---|---:|---:|---:|
| 1 (36) | 1.710 | **3.593** | 18.8 % |
| 2 (53) | 1.316 | **2.779** | 10.7 % |
| 3 (86) | 0.550 | **1.139** | 0 % |
| 4 (120) | 0.238 | **0.528** | 0 % |

- The GUI shows "Flagged: 0.87%". This is the fraction of ALL pixels of the 4 frames. The table above gives the fraction of the spray pixels only.
- Frames 36 and 53 are early in the injection. The dense core near the nozzle has a measured τ above the supported range. 18.8 % and 10.7 % of the spray pixels there have flag bit 1. Their corrected value is the curve edge (up to 8). Do not use these pixels for quantitative work.
- Frames 86 and 120 are fully inside the supported range.
- For this condition, the correction increases the mean τ by a factor of about 2.2 to 2.4.
- This set shows that the program runs on real data. It does not validate the correction: there is no independent true OD for this spray. The half-angle and the camera are working assumptions.
- The exact values and the SHA-256 of `tau_true` are in `examples\g2_plvf\expected_summary.json`.
- The data are from the KAIST CNP² lab. Ask the lab before you share them outside the lab.

## 7. Limits and good practice

- **Simulation-based.** The model comes from Monte Carlo simulations with the Multi-Scattering web software (Jönsson & Berrocal, *Opt. Express* 28, 37612 (2020)), used to train the a2_mlp model: the Nunes single-scattering ratio R (computed once per condition) plus an MLP ensemble residual. On the V2d simulation hold-out it has the lowest RMSE of the compared methods (0.160), but the verdict is "not SOTA" under the frozen rule.
- **No experimental absolute-accuracy claim.** sprayod has not been compared with an experiment that has a known true OD.
- **Uniform slabs, applied per pixel.** The simulations used uniform droplet layers. A real spray is not uniform. The pixel-by-pixel correction is an approximation.
- **One wavelength and one liquid.** 525 nm and n = 1.395. Other values give a warning, and the correction can be biased.
- **Monodisperse spheres.** One diameter per run. A real spray has a size distribution.
- **PLVF is not validation.** PLVF is processed data. sprayod converts it back to τ with the same Mie and fixed-diameter assumption that made it. Treat the result as a relative demonstration.
- **Record your camera geometry.** Write down the focal length, F-number and working distance (or magnification) for each experiment. θc depends on all three.
- **Check the warnings** in the status line, in the results panel and in `metadata.json`.
- **Check the flags** before you report numbers.

## 8. Troubleshooting / FAQ

| Message or problem | Cause and action |
|---|---|
| "Fix these fields: …" | A required field is empty, or a number is wrong (for example a comma instead of a decimal point). Correct the named fields. |
| "Run failed": "… outside validated range …" | The half-angle, the collection angle θc or the diameter is outside the domain (Section 2.7). Check the half-angle (half, not full angle) and the camera values. |
| "… key 'x' not found; available keys: […]" | The Dataset key is not in the file. Use one of the listed names, for example `PLVF` for a MAT file (the names are case-sensitive). |
| "… key is required; available keys: […]" | The file has more than one variable. Enter the Dataset key. |
| "--roi … exceeds the image size …" | The ROI is outside the image. Use y0:y1,x0:x1 inside height × width. |
| "Old files kept", or "Export failed: …" with "Access is denied" or "being used by another process" | A result file is open in another program (MATLAB, an image viewer, Excel). Close it and export again. |
| "Windows protected your PC" | SmartScreen. Click More info → Run anyway (only for the zip from the lab). |
| GIF export is slow or the GIF is large | Set "GIF: every Nth frame" to 4 or more, or write only PNGs. |
| "Inputs changed. Press Run again before exporting." | You changed an input after the run. Click Run again. |
| "… frames of … need … GB as float32 …" | The selection is too large. Enter a smaller range in Frames, for example `1200:1700`. |
| "… the folder mixes image types …" | Keep one image type per folder. |
| "… colour image …" or "… palette …" | Save the frames as grayscale images. |
| "--i0 or --i0-frames is required …" | `raw` needs a Reference image I0 or I0 frames. |

## 9. Licences and contact

- sprayod: MIT licence (`LICENSES\LICENSE.txt`).
- `.cine` files are read with pycine (LGPL v3). It is a separate folder of Python files, `_internal\pycine`, which you can replace.
- The GUI uses Qt through PySide6 under the LGPL v3. The licence texts are in the `LICENSES` folder: `LGPL-3.0.txt`, `GPL-3.0.txt`, `THIRD_PARTY_NOTICES.txt`. The exe is a folder build, so you can replace the Qt DLLs in `_internal` with your own build of the same Qt version.
- Simulation reference: Jönsson & Berrocal, *Opt. Express* 28, 37612 (2020).
- Test set reference: Hwang et al., *Fuel* 280 (2020) 118359.

**Contact:** Contact the KAIST CNP² lab (sprayod maintainer).
