import pytest

from sprayod.mie import asymmetry_g, q_ext


def test_mie_matches_simulation():
    assert asymmetry_g(21.5) == pytest.approx(0.826, abs=0.002)   # PPT slide 4: g = 0.826
    assert q_ext(7.0) == pytest.approx(1.985, abs=0.01)
    assert isinstance(q_ext(7.0), float)
