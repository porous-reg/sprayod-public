# sprayod web app

Pyodide in a Web Worker runs the `sprayod` Python package in the browser.

## Pyodide version

- Pinned: **314.0.7** (`web/pyodide_version.txt`, `web/package.json` devDependency, exact).
- npm publish date: 2026-09-14 (npm dist-tag `latest`; more than 2 weeks before 2026-11-04).
- Python 3.14 runtime (wheel tag `cp314-pyemscripten_2026_0_wasm32`).
- Newer than the 0.29.x / 0.27.x lines (0.29.5 and 0.27.8 are maintenance releases, 2026-09-16).

## Dependency probe

Run: `cd web && npm ci && node tests/probe.mjs` (loads Pyodide from `node_modules`; the first run
downloads the Pyodide package wheels from jsDelivr; Pyodide caches them in `node_modules/pyodide`,
and a second run loads them locally with no "Didn't find package" download messages. micropip packages
(tifffile, imageio, miepython, pycine) come from PyPI on every run). The probe exits 1 if the version pin
(`pyodide_version.txt`, `package.json`, loaded runtime) drifts or any required step fails.
All four micropip packages are pinned exactly (in `worker_core.js` and `tests/probe.mjs`).

| Package | Result | Version |
|---|---|---|
| numpy | ok | 2.4.6 (Pyodide built-in) |
| scipy | ok | 1.18.0 (Pyodide built-in) |
| matplotlib | ok | 3.10.8 (Pyodide built-in) |
| Pillow | ok | 12.2.0 |
| h5py | ok | 3.13.0 |
| tifffile==2026.10.15 (micropip) | ok | 2026.10.15 |
| imageio==2.37.3 (micropip) | ok | 2.37.3 |
| miepython==3.3.1 (micropip, deps=False) | ok | 3.3.1 |
| `miepython.efficiencies(1.395, 7.0, 0.525, n_env=1.000298)` | ok | qext 1.98491539 |
| `miepython.efficiencies_mx(m, x)` | ok | same values to 1e-15 |
| `miepython.S1_S2(m, x, mu, norm="wiscombe")` | ok | 5-point mu |
| pycine==0.3.2 (micropip, deps=False), `from pycine import cine` | ok | |
| `pycine.color` (info only; sprayod does not use it) | fail: needs `opencv-python` (not installed) | |

## Equivalence test

Run: `python web/build_web.py && cd web && npm test` (needs `web/dist` built first).

- The pass rule is a tolerance, not a bit-exact hash: the `a2_mlp` engine uses matmul and tanh, and wasm can differ
  from desktop BLAS/SIMD in the last float bits. Hashes are printed as information only.
- `selftest`: the GUI self-test input; `REFERENCE_VALUES` within `TOLERANCE` (read from `src/sprayod/gui/selftest.py`).
- `g2 lens` / `g2 angle`: frame means and flag fractions vs `expected_summary.json` (abs 1e-3).
- desktop vs web: max |τ_true(Pyodide) − τ_true(CPython)| ≤ 1e-5 on G2 and the self-test input
  (`tests/desktop_compare.py`, needs `python` with the sprayod dependencies; `SKIP_DESKTOP=1` skips it).
- First correction time in Pyodide (limit 30 s): `node tests/nunes_timing.mjs`.
