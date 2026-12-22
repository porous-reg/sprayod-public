"""Compute and cache the model curves used by Fig. 5 and Fig. 6 (released sprayod model).

Run once: python fig_data_20261211.py  ->  ../data/fig56_model.npz
Each new diameter computes the Nunes ratio R (about 0.5 s), so the result is cached.
"""
from pathlib import Path

import numpy as np

from sprayod.engine import Corrector
from sprayod.domain import Condition

OUT = Path(__file__).resolve().parents[1] / "data" / "fig56_model.npz"
N_EQ = 4.8


def main() -> None:
    c = Corrector()
    tau = np.linspace(0.25, 4.0, 76)
    curves = {}
    for ha, ds in ((4.6, (7.0, 8.5, 10.0, 12.0, 16.0)), (0.0, (8.5, 12.0, 16.0))):
        for d in ds:
            curves[f"ratio_ha{ha}_d{d}"] = c.correct(tau, Condition(ha, N_EQ, d)).tau_true / tau
    d_grid = np.round(np.arange(4.0, 17.01, 0.1), 2)
    f1, inv_r = [], []
    for d in d_grid:
        cond = Condition(4.6, N_EQ, float(d))
        f1.append(float(c.correct(np.array([1.0]), cond).tau_true[0]))
        inv_r.append(1.0 / c._ratio(cond))
    np.savez(OUT, tau=tau, d_grid=d_grid, factor_tau1=np.array(f1), inv_r=np.array(inv_r),
             model_sha256=c.model_sha256, **curves)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
