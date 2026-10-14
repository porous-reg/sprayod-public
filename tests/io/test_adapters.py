import numpy as np
import pytest

from sprayod.io.odmap import load_odmap
from sprayod.io.plvf import plvf_from_tau, tau_from_plvf
from sprayod.io.raw import od_from_raw


def test_raw_pixel_and_roi_differ():
    I = np.array([[[1.0, 3.0]]]); I0 = np.array([[2.0, 2.0]])
    tau, _ = od_from_raw(I, I0)
    assert tau[0, 0, 0] == pytest.approx(np.log(2)) and tau[0, 0, 1] == pytest.approx(-np.log(1.5))
    roi_tau, _ = od_from_raw(I, I0, roi=(slice(0, 1), slice(0, 2)))
    assert roi_tau[0] == pytest.approx(0.0)


def test_raw_nonpositive_gives_nan():
    tau, nan = od_from_raw(np.array([[[1.0, 5.0]]]), np.array([[2.0, 5.0]]), dark=np.array([[0.0, 5.0]]))
    assert np.isnan(tau[0, 0, 1]) and nan[0, 0, 1] and not np.isinf(tau).any()
    assert not nan[0, 0, 0]


def test_raw_nonpositive_i0_gives_nan_and_roi_nan():
    tau, nan = od_from_raw(np.array([[[1.0, 1.0]]]), np.array([[0.0, 2.0]]))
    assert nan[0, 0, 0] and not nan[0, 0, 1] and not np.isinf(tau).any()
    rt, rn = od_from_raw(np.array([[[1.0, 1.0]]]), np.array([[1.0, 1.0]]),
                         dark=np.array([[2.0, 2.0]]), roi=(slice(0, 1), slice(0, 2)))
    assert np.isnan(rt[0]) and rn[0]


def test_raw_dark_subtracted_in_roi_and_per_frame_i0():
    I = np.stack([np.full((2, 2), 3.0), np.full((2, 2), 5.0)])
    I0 = np.stack([np.full((2, 2), 3.0), np.full((2, 2), 3.0)])
    tau, nan = od_from_raw(I, I0, dark=1.0, roi=(slice(0, 2), slice(0, 2)))
    assert tau.shape == (2,) and nan.shape == (2,)
    assert tau[0] == pytest.approx(0.0) and tau[1] == pytest.approx(-np.log(2.0))


def test_negative_od_not_clipped():
    tau, _ = od_from_raw(np.array([[[2.1]]]), np.array([[2.0]]))
    assert tau[0, 0, 0] < 0


def test_odmap_base_required():
    with pytest.raises(TypeError):
        load_odmap(np.ones((1, 2, 2)))
    assert load_odmap(np.ones((1, 1, 1)), base="10")[0, 0, 0] == pytest.approx(np.log(10))
    assert load_odmap(np.ones((1, 1, 1)), base="e")[0, 0, 0] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        load_odmap(np.ones((1, 1, 1)), base="2")


def test_plvf_unit_required():
    with pytest.raises(TypeError):
        tau_from_plvf(np.ones((1, 1, 1)), 10.0, 2.0)


def test_plvf_values_and_roundtrip():
    tau = tau_from_plvf(np.full((1, 1, 1), 0.01), 10.0, 2.0, unit="mm")
    assert tau[0, 0, 0] == pytest.approx(3.0)
    assert tau_from_plvf(np.full((1, 1, 1), 10.0), 10.0, 2.0, unit="um")[0, 0, 0] == pytest.approx(3.0)
    back = plvf_from_tau(tau, 10.0, 2.0, unit="mm")
    assert back[0, 0, 0] == pytest.approx(0.01)
    with pytest.raises(ValueError):
        tau_from_plvf(np.ones(1), 10.0, 2.0, unit="m")
