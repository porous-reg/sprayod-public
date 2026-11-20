# Rebuild the model (training pipeline)

You do not need this page to use sprayod. The package ships the finished model (`src/sprayod/models/mlp.npz`, built with `python -m training.a2.mlp --out DIR`) and the model card (`src/sprayod/models/model_card.json`). Use this page only to rebuild them from a clean checkout.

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

| Step | Command | Writes (in `training/results/` unless noted) | Measured time |
|---|---|---|---|
| 1 | `python -m training.benchmark` | `v1_benchmark.json`, `lightgbm_v1_model.txt` | about 26 min (1579 s) |
| 2 | `python -m training.lut_eval` | `v1_lut_eval.json`, `lut_v1_eval_table.npz` | about 2 min (109 s) |
| 3 | `python -m training.export_lut` | v1 only (reference): `training/results/v1_export/` (`lut.npz`, `model_card.json`, `golden_v1.csv`). `src/sprayod/models` ships A1 (`python -m training.export_a1`); the v1 exporter writes there only with `--out-models` | not recorded (it prints its time at the end) |

- The times are from one run on the author's desktop (16-thread CPU, NVIDIA GeForce RTX 5070, CUDA) in October 2026. Your times can differ. On a CPU only, steps 1 and 3 take much longer.
- Step 2 needs `lightgbm_v1_model.txt` from step 1.
- Step 3 needs `v1_benchmark.json` and `v1_lut_eval.json`. If a file is missing, step 3 stops and names the missing file and the step that makes it.
- Step 3 refits the hybrid model on all 14,272 rows (seed 20260913). It then builds the table and applies the monotone step.

### A1 rebuild (shipped model)

`src/sprayod/models` ships the A1 model. To rebuild it, run in this order:

1. `python -m training.export_a1` writes the residual table to the staging folder `training/results/a1/models/`.
2. Check the staging files, then copy them: `python -m training.export_a1 --out-models src/sprayod/models`.
3. `python -m training.export_a1 --golden-only --out-models src/sprayod/models` writes `tests/data/golden_a1.csv` from the shipped model. `--golden-only` needs `--out-models`; it has no default, so it never reads the staging folder by accident.
4. `python -m training.a1.evaluate` checks the shipped model.

## 4. Check the result

```
pytest -m "not slow"
```

- `tests/test_engine.py::test_golden_v1_rows` compares the engine with `tests/data/golden_v1.csv`.
- A rebuild on other hardware (in particular on a GPU) can give results that are not bit-identical. Then the SHA-256 of `lut.npz` (`model_sha256` in each run's `metadata.json`) changes. Compare the V1 metrics in the new `model_card.json` with the old ones before you use a rebuilt table.

## 5. Files that git ignores

| Path | Content |
|---|---|
| `training/results/` | All outputs of steps 1 and 2 (benchmark, LightGBM model, LUT evaluation). |
| `*.pt` | PyTorch checkpoints. |
| `examples/private/` | Private example inputs and run outputs. |
| `docs/refs/*.pdf` | Reference papers. |

The outputs of step 3 (`lut.npz`, `model_card.json`, `golden_v1.csv`) are tracked by git.
