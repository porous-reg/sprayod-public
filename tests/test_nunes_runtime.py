from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sprayod.nunes.ratio import THETA_MAX, nunes_ratio

REF = pd.read_csv(Path(__file__).parent / "data" / "nunes_ratio_ref.csv")


# The stored CSV and the live training code differ by 1 ulp (~1e-16) across
# processes/environments, so allow a few ulp (R is in (0, 1]).
@pytest.mark.slow
@pytest.mark.parametrize("row", list(REF.itertuples(index=False)))
def test_ratio_matches_reference(row):
    assert abs(nunes_ratio(row.HA, row.F, row.d) - row.ratio_pyramid_tan) <= 1e-15


def test_ratio_half_angle_zero():
    ref = REF[(REF.HA == 0) & (REF.F == 1.0) & (REF.d == 2.5)].ratio_pyramid_tan.iloc[0]
    assert abs(nunes_ratio(0, 1, 2.5) - ref) <= 1e-15  # same few-ulp tolerance as above (CI differs by 1 ulp)
    assert ref == pytest.approx(0.8905, abs=1e-4)


@pytest.mark.slow
def test_ratio_range():
    rng = np.random.default_rng(0)
    for _ in range(20):
        r = nunes_ratio(rng.uniform(0, 30), rng.uniform(1, 8), rng.uniform(2.5, 21.5))
        assert 0.0 < r <= 1.0


def test_theta_max_is_ha30_corner():
    assert THETA_MAX == pytest.approx(np.arctan(np.sqrt(2) * np.tan(np.radians(30))) + 1e-9)
