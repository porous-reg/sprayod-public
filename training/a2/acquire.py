"""A2 active learning: propose the next batch of web-simulation conditions where the GP is least sure.

    python -m training.a2.acquire --gp training/results/a2/s2_gp --batch 1 --seed 1

Candidates: a scrambled Sobol set over the domain (HA 0-30 deg, equivalent F-stop 1-8, ln d uniform
over 2.5-21.5 um). Score of a candidate = mean GP posterior std over tau_meas = 1..8 (R of the
condition passed explicitly, computed once per condition), x2 for d < 6.287 um (small droplets,
where the residual is largest). Greedy pick, highest score first, keeping only candidates that are
distinct (V2b gaps: HA 1.0 deg, F 0.1 or d 4 % on at least one axis) from every existing condition
(V2, V2b, V2c, V2d, earlier AL batches) and from the picks so far, and that are off the training grid
(same gaps as V2). Writes training/a2/al_batch{batch}.csv in the V2c CSV layout (commit it before
its runs). Offline only; nothing in src/ is touched.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
from pathlib import Path

import numpy as np

from sprayod.a1 import condition_ratio  # module-level name: tests monkeypatch it
from training.a2.gp import ResidualGP, _key
from training.v2 import design as v2
from training.v2.design import D_GAP_REL, D_GRID, F_GAP, F_GRID, F_SIM, HA_GAP, HA_GRID, _far
from training.v2b import design as v2b
from training.v2b.design import _distinct_from_v2
from training.v2c import design as v2c

ROOT = Path(__file__).resolve().parents[2]
AL_DIR = Path(__file__).resolve().parent
V2D_CSV = ROOT / "training" / "v2d" / "v2d_conditions.csv"  # conditions only (no results are read)
LO = np.array([0.0, 1.0, np.log(2.5)])
HI = np.array([30.0, 8.0, np.log(21.5)])
TAU_GRID = np.linspace(1.0, 8.0, 8)
SMALL_D = 6.287  # um; candidates below this get weight 2
SMALL_D_WEIGHT = 2.0
N_POOL = 512
CHECK_SEED, CHECK_N = 20261118, 100  # conditions
CHECK_TAU = (1.0, 2.75, 4.5, 6.25, 8.0)
R_CACHE = ROOT / "training" / "results" / "a2" / "r_cache.json"
AL_STOP = ROOT / "training" / "results" / "a2" / "al_stop.json"
COLUMNS = ["cond", "half_angle_deg", "f_stop", "diameter_um", "lens_diam_mm", "name_range1", "name_range2"]


def _sobol(n: int, seed: int, dims: int) -> np.ndarray:
    import warnings

    from scipy.stats import qmc

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # n need not be a power of 2 here (check set = 500)
        return qmc.Sobol(d=dims, scramble=True, seed=seed).random(n)


def candidate_pool(seed: int, n_pool: int = N_POOL) -> np.ndarray:
    """(n, 3) rounded candidates (HA deg, F, d um) from a scrambled Sobol set over the domain."""
    u = _sobol(n_pool, seed, 3)
    x = LO + u * (HI - LO)
    return np.column_stack([np.round(x[:, 0], 1), np.round(x[:, 1], 2), np.round(np.exp(x[:, 2]), 3)])


def _rkey(k) -> str:
    return ",".join(f"{v:.6f}" for v in k)


def _load_r_cache() -> dict:
    try:
        return json.loads(Path(R_CACHE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _save_r_cache(cache: dict) -> None:
    """Atomic write (tmp file in the same folder, then replace)."""
    p = Path(R_CACHE)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(cache, sort_keys=True), encoding="utf-8")
    os.replace(tmp, p)


def _ratios(gp: ResidualGP, conds: np.ndarray) -> np.ndarray:
    """R per row of conds (n, 3): once per unique condition; gp.ratio_map, then the on-disk cache
    (R is a deterministic function of (HA, F, d)), then condition_ratio (~1.4 s)."""
    disk, dirty = None, False
    out = np.empty(len(conds))
    for i, c in enumerate(conds):
        k = _key(c)
        if k not in gp.ratio_map:
            if disk is None:
                disk = _load_r_cache()
            rk = _rkey(k)
            if rk not in disk:
                disk[rk] = float(condition_ratio(*k))
                dirty = True
            gp.ratio_map[k] = float(disk[rk])
        out[i] = gp.ratio_map[k]
    if dirty:
        _save_r_cache(disk)
    return out


def _mean_std(gp: ResidualGP, conds: np.ndarray) -> np.ndarray:
    """Mean posterior std over TAU_GRID per condition."""
    R = _ratios(gp, conds)
    X = np.column_stack([np.repeat(conds, len(TAU_GRID), axis=0), np.tile(TAU_GRID, len(conds))])
    s = gp.predict_std(X, R=np.repeat(R, len(TAU_GRID)))
    return s.reshape(len(conds), len(TAU_GRID)).mean(axis=1)


def _existing(al_dir: Path, batch: int) -> list[tuple[float, float, float]]:
    old = v2c._read(v2.OUT) + v2c._read(v2b.OUT) + v2c._read(v2c.OUT) + v2c._read(V2D_CSV)
    for p in sorted(Path(al_dir).glob("al_batch*.csv")):
        m = re.fullmatch(r"al_batch(\d+)\.csv", p.name)
        if m and int(m.group(1)) != batch:
            old += v2c._read(p)
    return old


def _on_grid_ok(h: float, f: float, d: float) -> bool:
    return _far(h, HA_GRID, HA_GAP) and _far(f, F_GRID, F_GAP) and _far(d, D_GRID, D_GAP_REL, rel=True)


def propose(gp: ResidualGP, n: int = 24, batch: int = 1, seed: int = 1, n_pool: int = N_POOL,
            out: Path | None = None, al_dir: Path = AL_DIR) -> list[dict]:
    """Greedy highest-uncertainty batch of n distinct conditions; writes the batch CSV."""
    old = _existing(al_dir, batch)
    pool = candidate_pool(seed, n_pool)
    keep = [i for i, (h, f, d) in enumerate(pool) if _on_grid_ok(h, f, d) and _distinct_from_v2(h, f, d, old)]
    cand = pool[keep]
    score = _mean_std(gp, cand) * np.where(cand[:, 2] < SMALL_D, SMALL_D_WEIGHT, 1.0)
    picks: list[tuple[float, float, float]] = []
    for i in np.argsort(-score, kind="stable"):
        h, f, d = (float(v) for v in cand[i])
        if _distinct_from_v2(h, f, d, picks):
            picks.append((h, f, d))
            if len(picks) == n:
                break
    if len(picks) < n:
        raise RuntimeError(f"only {len(picks)} distinct candidates of {n}; raise n_pool")
    rows = []
    for k, (h, f, d) in enumerate(picks, 1):
        rows.append({"cond": f"A{batch}{k:02d}", "half_angle_deg": h, "f_stop": f, "diameter_um": d,
                     "lens_diam_mm": round(F_SIM / f, 3),
                     "name_range1": f"AL{batch}_HA{h}_f{f}_D{d}um_Range1",
                     "name_range2": f"AL{batch}_HA{h}_f{f}_D{d}um_Range2"})
    out = Path(out) if out else Path(al_dir) / f"al_batch{batch}.csv"
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    return rows


def check_set(n: int = CHECK_N, seed: int = CHECK_SEED) -> np.ndarray:
    """Fixed check set: n Sobol conditions (HA, F, d log-uniform; seed 20261118) x CHECK_TAU -> (5n, 4)."""
    u = _sobol(n, seed, 3)
    c = np.column_stack([np.round(LO[0] + u[:, 0] * (HI[0] - LO[0]), 1), np.round(LO[1] + u[:, 1] * (HI[1] - LO[1]), 2),
                         np.round(np.exp(LO[2] + u[:, 2] * (HI[2] - LO[2])), 3)])
    return np.column_stack([np.repeat(c, len(CHECK_TAU), axis=0), np.tile(CHECK_TAU, n)])


def check_set_std(gp: ResidualGP, stat: str = "max") -> float:
    """Max (default) or mean posterior std of the latent residual over the check set."""
    if stat not in ("max", "mean"):
        raise ValueError("stat must be 'max' or 'mean'")
    X = check_set()
    s = gp.predict_std(X, R=_ratios(gp, X[:, :3]))
    return float(np.max(s) if stat == "max" else np.mean(s))


def stop_rule(gp: ResidualGP, baseline_path: Path = AL_STOP) -> dict:
    """Spec 6.4: stop when the max check-set std drops below half of the first batch's value.
    The first call stores its value as the baseline (al_stop.json) and never stops."""
    value = check_set_std(gp, "max")
    p = Path(baseline_path)
    if p.exists():
        baseline = float(json.loads(p.read_text(encoding="utf-8"))["baseline"])
    else:
        baseline = value
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"baseline": baseline, "stat": "max", "n_conditions": CHECK_N,
                                 "tau": list(CHECK_TAU), "seed": CHECK_SEED}, indent=1), encoding="utf-8")
    return {"value": value, "baseline": baseline, "stop": bool(value < 0.5 * baseline)}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m training.a2.acquire")
    ap.add_argument("--gp", type=Path, default=ROOT / "training" / "results" / "a2" / "s2_gp")
    ap.add_argument("--batch", type=int, required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("-n", type=int, default=24)
    a = ap.parse_args(argv)
    rows = propose(ResidualGP.load(a.gp), n=a.n, batch=a.batch, seed=a.seed)
    for r in rows:
        print(r)
    print(f"wrote {AL_DIR / f'al_batch{a.batch}.csv'}")


if __name__ == "__main__":
    main()
