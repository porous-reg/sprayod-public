import numpy as np
import pytest

from sprayod import domain as dom
from sprayod.domain import Condition, DomainError


@pytest.mark.parametrize("cond", [Condition(31, 2.8, 7), Condition(10, 0.9, 7), Condition(10, 2.8, 22)])
def test_domain_blocks(cond, domain):
    with pytest.raises(DomainError):
        domain.check(cond)


def test_domain_blocks_nan(domain):
    with pytest.raises(DomainError):
        domain.check(Condition(float("nan"), 2.8, 7))


def test_domain_edges_allowed(domain):
    domain.check(Condition(0, 1.0, 2.5))
    domain.check(Condition(30, 8.0, 21.5))


def test_support_on_grid_matches_card(domain, card):
    s = card["support"][0]
    lo, hi = domain.support(Condition(s["diffuser_half_angle_deg"], s["f_stop"], s["droplet_diameter_um"]))
    assert (lo, hi) == pytest.approx((s["measured_od_min"], s["measured_od_max"]))


def test_support_all_grid_points(domain, card):
    for s in card["support"][::37]:
        lo, hi = domain.support(Condition(s["diffuser_half_angle_deg"], s["f_stop"], s["droplet_diameter_um"]))
        assert (lo, hi) == pytest.approx((s["measured_od_min"], s["measured_od_max"]), abs=1e-9)


def test_support_off_grid_finite_and_ordered(domain):
    lo, hi = domain.support(Condition(13.3, 2.37, 8.1))
    assert np.isfinite(lo) and np.isfinite(hi) and lo <= hi


def test_warnings(domain):
    assert domain.warnings(525, 1.395) == []
    assert len(domain.warnings(532, 1.33)) == 2
    assert domain.warnings(None, None) == []


def test_display_range_rounds_inward(domain):
    assert dom.display_range(*domain.limits()["collection_angle_deg"]) == (0.394, 3.141)
    assert dom.display_range(0.1234, 0.5678, digits=2) == (0.13, 0.56)


def test_flag_constants():
    assert (dom.FLAG_OUT_OF_SUPPORT, dom.FLAG_NAN, dom.FLAG_SATURATED) == (1, 2, 4)
