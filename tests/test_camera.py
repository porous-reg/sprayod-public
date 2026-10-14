import pytest

from sprayod.camera import equivalent_fstop


def test_sim_camera_is_identity():
    assert equivalent_fstop(135, 2.8, working_distance_mm=1230).n_eq == pytest.approx(2.8)


def test_example_camera():
    r = equivalent_fstop(85, 2.8, working_distance_mm=500)
    assert r.theta_c_deg == pytest.approx(1.7388, abs=1e-4)
    assert r.n_eq == pytest.approx(1.8077, abs=1e-4)


def test_magnification_input():
    r = equivalent_fstop(50, 4, magnification=0.1)
    assert r.working_distance_mm == pytest.approx(550) and r.n_eq == pytest.approx(4.8293, abs=1e-4)


@pytest.mark.parametrize("kw", [{}, {"working_distance_mm": 500, "magnification": 0.1}, {"working_distance_mm": -1}])
def test_camera_bad_inputs(kw):
    with pytest.raises(ValueError):
        equivalent_fstop(85, 2.8, **kw)


@pytest.mark.parametrize("args", [(0, 2.8), (85, 0), (-85, 2.8)])
def test_camera_bad_optics(args):
    with pytest.raises(ValueError):
        equivalent_fstop(*args, working_distance_mm=500)


def test_magnification_nonpositive():
    with pytest.raises(ValueError):
        equivalent_fstop(50, 4, magnification=0)
