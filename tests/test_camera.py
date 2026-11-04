import pytest

from sprayod.camera import (
    angle_from_ref_fstop,
    collection_angle,
    equivalent_fstop,
    from_collection_angle,
    ref_fstop,
)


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


def test_ref_fstop_round_trip():
    assert angle_from_ref_fstop(1.0) == pytest.approx(3.141130, abs=1e-6)
    assert angle_from_ref_fstop(8.0) == pytest.approx(0.393029, abs=1e-6)
    for n in (1.0, 2.8, 8.0):
        assert ref_fstop(angle_from_ref_fstop(n)) == pytest.approx(n, rel=1e-12)


def test_from_collection_angle_matches_lens():
    lens = collection_angle(85, 2.8, working_distance_mm=500)
    ang = from_collection_angle(lens.theta_c_deg)
    assert ang.n_eq == pytest.approx(lens.n_eq, rel=1e-12)
    assert (ang.camera_input, ang.working_distance_mm) == ("angle", None)


@pytest.mark.parametrize("bad", [0.0, -1.0, 90.0, float("nan"), float("inf")])
def test_from_collection_angle_rejects(bad):
    with pytest.raises(ValueError, match="collection angle"):
        from_collection_angle(bad)


def test_metadata_keys():
    m = collection_angle(135, 2.8, working_distance_mm=1230).metadata()
    assert set(m) == {"collection_half_angle_deg", "camera_input", "internal_ref_fstop", "working_distance_mm"}
    assert m["internal_ref_fstop"] == pytest.approx(2.8) and m["camera_input"] == "lens"
