# Real spray test set: iso-octane ECN Spray G2 PLVF (4 frames)

This folder holds one real spray data set. Use it to test the GUI, the CLI, or the exe.

## Files

| File | Content |
|---|---|
| `iso_octane_G2_PLVF_4frames.npz` | `plvf[4, 512, 512]` float32, unit mm (projected liquid volume per area). Also `source_cell_index_0based` and `time_from_first_cell_ms`. |
| `expected_summary.json` | The expected result for the settings below. Use it to check your run. |

## Source

- Fuel: iso-octane. Condition: ECN Spray G2 (injection 200 bar, ambient 0.5 bar abs, 60 °C, tip 90 °C), primary 0° extinction view.
- Source file: `B:\Research\ML_Data\iso-octane\G2\primary\PLVF.mat`, MATLAB cells 36, 53, 86 and 120 (0-based) of 400.
- Reference: Hwang et al., *Fuel* 280 (2020) 118359. The paper converts optical depth to PLV with a 7 µm droplet and Mie extinction.
- The values are the original float64 values, stored as float32. No other change.

## Settings

| Step | Field | Value |
|---|---|---|
| 1 Input | Input type | `plvf` |
| | Input file | `iso_octane_G2_PLVF_4frames.npz` |
| | Dataset key | `plvf` |
| | PLVF unit | `mm` |
| | Q_ext | `auto` (Mie, 525 nm, n = 1.395 → 1.985) |
| 2 Spray | Diffuser half-angle | `10` (the paper gives a 20° diffuser; 10 is half of it — not verified) |
| | Droplet diameter | `7` µm |
| 3 Collection angle | Focal length / F-number / Working distance | `135` mm / `2.8` / `1230` mm (this reproduces the simulation camera, θc = 1.123°; the real lens and distance are not known) |
| | or Collection angle θc (°) | `1.122813596` (tick "Enter the collection angle directly"; CLI `--collection-angle 1.122813596`) |

CLI:

```
sprayod correct --input-type plvf --input examples/g2_plvf/iso_octane_G2_PLVF_4frames.npz --key plvf --plvf-unit mm --q-ext auto --half-angle 10 --diameter 7 --focal 135 --fnumber 2.8 --distance 1230 --out g2_out
```

### Images (optional, display only)

| Field | Value |
|---|---|
| Frame PNGs / GIF animation | on / on |
| Times | `--times-key time_from_first_cell_ms` (CLI only). The times are from the first of the 400 cells, not from SOI (SOI is not known). In the GUI, leave Frame rate empty: the labels then show `Frame k/4`. Do not type 67200 for this set: the 4 frames are cells 36, 53, 86 and 120, not consecutive frames, so a frame rate gives wrong times. |

```
sprayod correct --input-type plvf --input examples/g2_plvf/iso_octane_G2_PLVF_4frames.npz --key plvf --plvf-unit mm --q-ext auto --half-angle 10 --diameter 7 --focal 135 --fnumber 2.8 --distance 1230 --out g2_out --images png,gif --times-key time_from_first_cell_ms
```

The tool writes `g2_out/images/frame_0001.png` … `frame_0004.png` and `animation.gif`. The labels are t = 0.536, 0.789, 1.280 and 1.786 ms.

## Expected result

Spray region = measured τ > 0.05.

| Frame (cell) | Mean measured τ | Mean corrected τ | Flagged spray pixels |
|---|---:|---:|---:|
| 36 | 1.710 | 3.593 | 18.8 % |
| 53 | 1.316 | 2.779 | 10.7 % |
| 86 | 0.550 | 1.139 | 0 % |
| 120 | 0.238 | 0.528 | 0 % |

The exact values and the SHA-256 of `tau_true` are in `expected_summary.json`.

## Limits — read before you use the numbers

- This set shows that the tool runs on real data. It does not validate the correction. There is no independent true OD for this spray.
- PLVF is processed data. The tool converts PLVF back to τ with the same 7 µm / Mie assumption that made it.
- The half-angle (10°) and the camera (135 mm, f/2.8, 1230 mm) are working assumptions.
- Frames 36 and 53 have 11–19 % of spray pixels with measured τ above the supported range (flag bit 1). Do not use those pixels for quantitative work.
- Data from the KAIST CNP^2 lab. Ask the lab before you share it outside the lab.
