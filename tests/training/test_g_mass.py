import numpy as np
import pytest

from training import g3_mass as g
from training.g_mass import compare as c


def test_crossings_linear_and_nonmonotonic():
    assert c.crossings([5, 6, 7], [0.8, 0.9, 1.1]) == [pytest.approx(6.5)]
    assert c.crossings([5, 6, 7, 8], [0.9, 1.1, 0.95, 1.2]) == pytest.approx([5.5, 6 + 0.1 / 0.15, 7 + 0.05 / 0.25])
    assert c.crossings([5, 6, 7], [1.0, 1.2, 1.3]) == [5.0]
    assert c.crossings([5, 6, 7], [1.1, 1.2, 1.3]) == []


def test_c_back_paper_q_and_mie():
    assert c.c_back_mm2(7.0, "paper_q") == pytest.approx(g.C_EXT_PAPER_MM2)
    assert c.c_back_mm2(14.0, "paper_q") == pytest.approx(4 * g.C_EXT_PAPER_MM2)
    assert c.c_back_mm2(7.0, "mie") == pytest.approx(g.c_ext_mie_mm2(7.0))
    with pytest.raises(ValueError):
        c.c_back_mm2(7.0, "bogus")


def test_mass_from_tau_sum_matches_run_case_series():
    # same as run.case_series: background (cells 1-15) subtracted, PLV = tau * v / C, m = rho * A * PLV
    s = np.full(40, 3.0)
    s[20:] += 100.0
    m = c.mass_from_tau_sum(s, 7.0, g.C_EXT_PAPER_MM2, 0.69)
    assert m[5] == pytest.approx(0.0)
    assert m[30] == pytest.approx(g.mass_mg(100.0 * g.droplet_volume_mm3(7.0) / g.C_EXT_PAPER_MM2, 0.69))


def test_ratio_at_interpolates():
    t = np.array([0.0, 0.1, 0.3])
    assert c.ratio_at(t, np.array([0, 2.0, 4.0]), np.array([0, 1.0, 4.0]), 0.2) == pytest.approx(3.0 / 2.5)
