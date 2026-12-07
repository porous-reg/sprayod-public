# Rebuild the model (training pipeline)

You do not need this page to use sprayod. The package ships the finished `a2_mlp` model (`src/sprayod/models/mlp.npz`) and its model card (`src/sprayod/models/model_card.json`). Use this page only to rebuild them from a clean checkout. The shipped model is rebuilt with section 3.2 only.

## 1. Requirements

- Python 3.10 or newer (the shipped model was built with Python 3.12.10).
- The V1 dataset CSV. It is not in this repository. The path is fixed in `training/data.py` (`DATA_CSV`):
  `B:\FTP\DJSHS\outputs\multi_scattering_actual_20260913\actual_multi_scattering_5col.csv`
  To use another location, change `DATA_CSV` in `training/data.py`.
- Check the file before you start. Its SHA-256 must be the `data_sha256` value in `model_card.json`:
  `258de11b43802a8a016fc0418467b3030ef736f5701396c3bb61bf729c0e7f2a`
- A CUDA GPU is optional. The hybrid model trains on CUDA if PyTorch finds a GPU, else on the CPU.

## 2. Install

From the repository root:

```
pip install -e .[train,dev]
```

The `train` extra adds pandas, LightGBM, scikit-learn, PyTorch and joblib. The `dev` extra adds pytest. The runtime package does not need them.

## 3. Run the steps in this order

Run all commands from the repository root.

### 3.1 v1 reference model (steps 1-3, not shipped)

| Step | Command | Writes (in `training/results/` unless noted) | Measured time |
|---|---|---|---|
| 1 | `python -m training.benchmark` | `v1_benchmark.json`, `lightgbm_v1_model.txt` | about 26 min (1579 s) |
| 2 | `python -m training.lut_eval` | `v1_lut_eval.json`, `lut_v1_eval_table.npz` | about 2 min (109 s) |
| 3 | `python -m training.export_lut` | v1 only (reference): `training/results/v1_export/` (`lut.npz`, `model_card.json`, `golden_v1.csv`). Do not point `--out-models` at `src/sprayod/models` (it ships `a2_mlp`, section 3.2) | not recorded (it prints its time at the end) |

- The times are from one run on the author's desktop (16-thread CPU, NVIDIA GeForce RTX 5070, CUDA) in October 2026. Your times can differ. On a CPU only, steps 1 and 3 take much longer.
- Step 2 needs `lightgbm_v1_model.txt` from step 1.
- Step 3 needs `v1_benchmark.json` and `v1_lut_eval.json`. If a file is missing, step 3 stops and names the missing file and the step that makes it.
- Step 3 refits the hybrid model on all 14,272 rows (seed 20260913). It then builds the table and applies the monotone step.

### 3.2 A2 MLP rebuild (shipped model, engine `a2_mlp`)

`src/sprayod/models` ships the `a2_mlp` model: `mlp.npz` (5-member MLP residual ensemble) and `model_card.json`. The training frame is `training.a2.refit.merged(include_selection=True, csv_fixes=True)` (training CSV + V2 + V2b + 144 AL runs, 16 192 rows). `csv_fixes` replaces the 8 measured OD values of one training-CSV run (ID 470: half-angle 0°, N 5.0, d 15.81 µm, τ_true 0.5–4) that were stored at about half their true value; the replacement values are the 1 mm ROI re-extraction of the same simulation image (`training/results/check_20261204/runs.json`, record `F470`). The CSV file itself is not changed. It needs the training CSV, the cached Nunes ratios and the AL / V2 / V2b records in `training/results/` (all read-only). V2c, V2d and the G spray data are never read. Run in this order:

1. `python -m training.a2.mlp --cv` (optional) writes the grouped-CV sanity check `training/results/a2/mlp_cv.json`. The export puts this file into the card (`cv_sanity`), so delete an old file or rerun it before step 2.
2. `python -m training.a2.mlp --csv-fixes --out training/results/a2/mlp_fix470_export` fits on all rows and writes `mlp.npz` and `model_card.json` to that staging folder. The card starts from the A1 base card `tests/data/a1_model/model_card.json` (support, feature ranges, trusted ceiling, origin rule). With `--csv-fixes` the card also gets `csv_fixes`, `replaces_model` and the V2e trusted-range text. The shipped model (2026-12-04) has `model_sha256` fcf60738…; the one it replaces (73b91862…, git d954f90) was trained without the fix.
3. Check the staging files (card fields, `model_sha256` = SHA-256 of `mlp.npz`, size below 2 MiB).
4. Copy `mlp.npz` and `model_card.json` from the staging folder into `src/sprayod/models`. Copy the files as bytes; the card must stay LF (`.gitattributes`, `tests/training/test_model_card.py::test_hashed_cards_are_lf_blobs`).
5. `python -m training.export_a1 --golden-only --out-models src/sprayod/models` writes `tests/data/golden_a1.csv` from the shipped model (the name is historical; it holds `a2_mlp` values). `--golden-only` needs `--out-models`; it has no default, so it never reads the staging folder by accident.
6. Regenerate the fixtures that depend on τ values:
   - `src/sprayod/gui/selftest.py`: `REFERENCE_TAU_SHA256` and `REFERENCE_VALUES` from a new `sprayod-gui --self-test OUT_DIR` run (`selftest.json`).
   - `examples/g2_plvf/expected_summary.json` (`tau_true_sha256` and the frame values) from a run with its `settings`; `tests/test_example_g2.py` checks it.
7. Record the hashes: write old → new for `model_sha256`, `card_sha256`, the selftest hash and the G2 hash, and the reason, in the commit message.
8. Run the full test suite (section 4).

A card text change only (no new weights) changes `card_sha256` only; the selftest and G2 hashes stay the same.

### 3.3 Earlier table models (A1, S1, S2): not shipped

`python -m training.export_a1` (A1), `python -m training.a2.export_s1` (S1) and `python -m training.a2.export_s2` (S2) write `lut.npz` + a table card (`a1_resid_nunes`). These models are kept for tests and comparison only:

- The A1 model of git `ac565e1` is in `tests/data/a1_model` (back-compatibility tests, V2d method b). Do not change it: the `a2_mlp` card stores its `card_sha256` as `previous_card_sha256`.
- Write these exporters only to their staging folders in `training/results/` (the defaults). **Never write them into `src/sprayod/models`.** That replaces the `a2_mlp` card with a table card, and the package data (`models/*.npz` in `pyproject.toml`) of a wheel or exe built from it does not match. An editable install still works, so the error is easy to miss. The exporters stop with an error if the target folder holds an `a2_mlp` card (`training.export_a1.refuse_a2_mlp_dir`).

## 4. Check the result

```
pytest -m "not slow"
```

- `tests/test_engine.py::test_golden_v1_rows` compares the engine with `tests/data/golden_v1.csv`.
- `tests/training/test_model_card.py` checks the shipped `a2_mlp` card and weights; `tests/test_engine_a1.py` compares the engine with `tests/data/golden_a1.csv`.
- A rebuild on other hardware (in particular on a GPU) can give results that are not bit-identical. Then the SHA-256 of `mlp.npz` (`model_sha256` in each run's `metadata.json`) changes. Compare the CV numbers in the new card (`cv_sanity`) with the old ones before you use a rebuilt model. Do not re-score V2c or V2d to choose between rebuilds (sealed hold-out sets).

## 5. Files that git ignores

| Path | Content |
|---|---|
| `training/results/` | All outputs of steps 1 and 2 (benchmark, LightGBM model, LUT evaluation). |
| `*.pt` | PyTorch checkpoints. |
| `examples/private/` | Private example inputs and run outputs. |
| `docs/refs/*.pdf` | Reference papers. |

Tracked by git: the shipped model (`src/sprayod/models/mlp.npz`, `model_card.json`), the test fixtures in `tests/data/` (`v1_model`, `a1_model`, `golden_v1.csv`, `golden_a1.csv`). The staging folders in `training/results/` are not tracked.
