"""PO1 mass validation: 417 injection-rate reader (Task 1)."""
from __future__ import annotations

import numpy as np
import pytest

from training.po1_mass import roi417


def _write_lvm(path, cols=(6,), width_us=500, t_end=0.002, header_integral=None):
    """11-column .lvm: time from -0.5 ms at 1 us; given columns hold a rectangle of height 1."""
    t = np.round(np.arange(-0.0005, t_end, 1e-6), 6)
    data = np.zeros((len(t), 11))
    data[:, 0] = t
    for c in cols:
        data[(t >= 0) & (t < width_us * 1e-6), c] = 1.0
    integral = roi417.INTEGRAL_FACTOR * np.trapezoid(data[:, cols[0]], t)
    labels = ["Start1", "Start2", "S.Speed", "A/C", "\u222bKdt(mg)"]
    values = [0.0004, 0.02, 1250.0, 2e-8, integral if header_integral is None else header_integral]
    with open(path, "w", encoding="utf-8") as f:
        for i in range(len(t)):
            lab, val = (labels[i], f"{values[i]:.9g}") if i < 5 else ("", "0.000000")
            row = [f"{x:.6f}" for x in data[i, :8]] + [lab, val, f"{data[i, 10]:.6f}"]
            f.write("\t".join(row) + "\n")
    return path


def test_roi_column_finds_rect(tmp_path):
    header, data = roi417.read_lvm(_write_lvm(tmp_path / "a.lvm"))
    assert roi417.roi_column(header, data) == 6


def test_roi_column_ambiguous_raises(tmp_path):
    header, data = roi417.read_lvm(_write_lvm(tmp_path / "a.lvm", cols=(6, 5)))
    with pytest.raises(ValueError):
        roi417.roi_column(header, data)


def test_roi_column_none_raises(tmp_path):
    header, data = roi417.read_lvm(_write_lvm(tmp_path / "a.lvm", header_integral=123.0))
    with pytest.raises(ValueError):
        roi417.roi_column(header, data)


def test_width_rect(tmp_path):
    p = _write_lvm(tmp_path / "a.lvm", width_us=500)
    q = _write_lvm(tmp_path / "b.lvm", width_us=500, t_end=0.0021)  # different length
    assert roi417.injection_width_us([p, q]) == pytest.approx(500, abs=2)


def test_width_for_100_interpolates(monkeypatch):
    widths = {750: 700.0, 800: 760.0}
    monkeypatch.setattr(roi417, "_folder_width", lambda p, d: widths[d])
    # 780 us lies 30/50 of the way from 750 to 800: 700 + 0.6 * 60 = 736
    assert roi417.width_for(100) == pytest.approx(736.0)


def test_width_for_200_300_use_folders(monkeypatch):
    monkeypatch.setattr(roi417, "_folder_width", lambda p, d: float(p + d))
    assert roi417.width_for(200) == 700.0
    assert roi417.width_for(300) == 750.0


# ---- Task 2: frame rules (amended 2026-12-02) ----
from training.po1_mass import frames as fr  # noqa: E402

NOS = np.arange(-4, 12)  # image numbers of a toy cine: frames 0-3 pre-trigger (-4..-1), frame 4 = image 0


def test_trigger_excluded():
    ex = fr.trigger_excluded(np.array([-3, -2, -1, 0, 1, 2]))
    assert ex.tolist() == [False, False, True, True, True, False]


def test_lit_mask_threshold():
    i0 = np.full((10, 10), 1000.0)
    i0[0, 0] = 299.0   # below 0.3 * P99
    i0[0, 1] = 301.0   # above
    i0[0, 2] = 0.0
    m = fr.lit_mask(i0)
    assert m.dtype == bool and not m[0, 0] and m[0, 1] and not m[0, 2] and m[5, 5]


def _gain_stack(n=20):
    rng = np.random.default_rng(0)
    i0 = (1000 + 200 * rng.random((16, 16))).astype(np.float32)
    g = np.linspace(0.96, 1.04, n)
    st = i0[None] * g[:, None, None].astype(np.float32)
    st[5:15, 4:8, 4:8] *= 0.5  # absorbing blob in half of the frames
    return st.astype(np.float32), i0, g


def test_drift_scale_recovers_global_gain():
    st, i0, g = _gain_stack()
    scale, ref = fr.drift_scale(st, i0, np.ones(i0.shape, bool), np.ones(len(st), bool))
    assert np.allclose(scale, g, atol=1e-3)
    assert not ref[4:8, 4:8].any() and ref[10:, 10:].all()


def test_drift_scale_no_ref_raises():
    rng = np.random.default_rng(1)
    i0 = np.full((16, 16), 1000.0, np.float32)
    st = (i0[None] * np.where(rng.random((20, 16, 16)) < 0.3, 0.3, 1.0)).astype(np.float32)
    with pytest.raises(ValueError, match="no reference pixels"):
        fr.drift_scale(st, i0, np.ones(i0.shape, bool), np.ones(20, bool))


def test_tau_scale_applied():
    i0 = np.full((2, 2), 100.0, np.float32)
    tau, n_nan = fr.tau_stack(np.full((1, 2, 2), 110.0, np.float32), i0, sat=1e9, scale=np.array([1.1]))
    assert n_nan == 0 and np.allclose(tau, 0.0, atol=1e-6)


def test_tau_nan_count():
    i0 = np.full((2, 2), 100.0, np.float32)
    stack = np.array([[[100.0, 0.0], [50.0, 4000.0]]], np.float32)
    tau, n_nan = fr.tau_stack(stack, i0, sat=3000.0)
    assert tau.dtype == np.float32 and n_nan == 2
    assert tau[0, 0, 0] == pytest.approx(0.0)
    assert tau[0, 1, 0] == pytest.approx(np.log(2.0), rel=1e-6)
    assert np.isnan(tau[0, 0, 1]) and np.isnan(tau[0, 1, 1])


def test_tau_unlit_nan_not_counted():
    lit = np.array([[True, False], [True, True]])
    tau, n_nan = fr.tau_stack(np.full((1, 2, 2), 10.0, np.float32), np.full((2, 2), 10.0, np.float32), 1e9, lit=lit)
    assert n_nan == 0 and np.isnan(tau[0, 0, 1]) and tau[0, 0, 0] == pytest.approx(0.0)


def _totals(spike=None, rise_at=8, rise=10.0):
    t = np.zeros(len(NOS))
    t[1], t[2] = 0.01, -0.01
    t[rise_at:] = rise
    if spike is not None:
        t[spike[0]] = spike[1]
    return t


def test_soi_step():
    assert fr.soi_frame(_totals(), NOS) == 8


def test_soi_skips_trigger_frames():
    # frame 4 is image no 0: the spike there (and at frames 3, 5) is ignored
    assert fr.soi_frame(_totals(spike=(4, 100.0)), NOS) == 8


def test_soi_floor():
    t = _totals(rise_at=10, rise=10.0)
    t[6:10] = 0.1  # 1 % of the max: below the 2 % floor, ignored
    assert fr.soi_frame(t, NOS) == 10


def test_soi_none_raises():
    with pytest.raises(ValueError, match="no SOI"):
        fr.soi_frame(np.zeros(len(NOS)), NOS)


def test_soi_needs_pretrigger_base():
    with pytest.raises(ValueError, match="no pre-trigger base"):
        fr.soi_frame(_totals(), np.arange(-2, 14))


def test_i0_skips_excluded():
    stack = np.stack([np.full((2, 2), float(i), np.float32) for i in range(10)])
    ex = np.zeros(10, bool)
    ex[2] = True
    assert np.allclose(fr.i0_image(stack, 8, ex), np.mean([0, 1, 3, 4, 5]))  # frames 0..5 minus 2


def test_i0_needs_three():
    stack = np.stack([np.full((2, 2), float(i), np.float32) for i in range(8)])
    ex = np.zeros(8, bool)
    with pytest.raises(ValueError, match="fewer than 3 I0 frames"):
        fr.i0_image(stack, 4, ex)
    assert np.allclose(fr.i0_image(stack, 5, ex), 1.0)  # frames 0-2
    ex[1] = True
    with pytest.raises(ValueError, match="fewer than 3 I0 frames"):
        fr.i0_image(stack, 5, ex)


def test_eoi():
    assert fr.eoi_frame(10, 500) == 19


def test_band_mask_inside_lit_and_excludes_top():
    lit = np.zeros((200, 100), bool)
    lit[10:190, 10:90] = True
    b = fr.band_mask(lit)
    assert b.dtype == bool and not (b & ~lit).any()
    assert not b[:64].any()
    assert b[100, 10] and b[100, 89] and b[189, 50]  # edge pixels of the lit region
    assert not b[100, 50]  # interior


def test_exit_band():
    totals = np.array([0.0, 10, 10, 10, 10, 10])
    band = np.array([0.0, 0.0, 0.0, 0.1, 0.0, 0.0])  # ratio 0.01 at frame 3
    assert fr.exit_frame(band, totals, soi=1) == 3
    assert fr.exit_frame(band, totals, soi=4) == 6
    assert fr.exit_frame(band, totals, soi=1, thr=0.02) == 6


def test_exit_mass_floor_after_peak():
    totals = np.array([0.0, 5, 10, 8, 6, 0.1, 0.1])  # floor 0.2
    assert fr.exit_frame(np.zeros(7), totals, soi=0) == 5  # frame 0 is below the floor but before the peak


def test_exit_none_reached():
    assert fr.exit_frame(np.zeros(4), np.full(4, 10.0), soi=0) == 4


# ---- Task 3: per-cine pass ----
from training.po1_mass import PIXEL_AREA_MM2  # noqa: E402
from training.po1_mass import cine_pass as cp  # noqa: E402

SAT = 4095.0 - 64.0


def _toy(n=30, blob_from=10, flat=False):
    """30 frames 32x32, I0 = 1000; from blob_from an 8x8 blob with transmission 0.5."""
    stack = np.full((n, 32, 32), 1000.0, np.float32)
    if not flat:
        stack[blob_from:, 10:18, 10:18] = 500.0
    return stack, np.arange(-5, n - 5), SAT


def _loader(**kw):
    return lambda path: _toy(**kw)


@pytest.fixture(scope="module")
def corr():
    from sprayod.engine import Corrector
    return Corrector()


def test_process_none_mass(corr):
    r = cp.process_cine("x", 12.0, corr, loader=_loader())
    assert r["status"] == "ok" and r["soi"] == 10
    m = r["M_all"]["none"]
    assert m.shape == (30,)
    np.testing.assert_allclose(m[10:], 64 * np.log(2) * PIXEL_AREA_MM2, rtol=1e-5)
    np.testing.assert_allclose(m[:10], 0.0, atol=1e-9)
    np.testing.assert_allclose(r["M_le1"]["none"][10:], 64 * np.log(2) * PIXEL_AREA_MM2, rtol=1e-5)
    np.testing.assert_allclose(r["tau_sum"][10:], 64 * np.log(2), rtol=1e-5)
    assert r["band_sum"].shape == (30,) and r["nan_count"].sum() == 0
    assert r["n_i0"] == 5 and r["excluded"].sum() == 3 and r["image_nos"][0] == -5


def test_process_nunes_scales(corr):
    from sprayod.nunes.ratio import nunes_ratio
    r = cp.process_cine("x", 12.0, corr, loader=_loader())
    R = nunes_ratio(2.3, 4.8, 12.0)
    np.testing.assert_allclose(r["M_all"]["nunes:base"], r["M_all"]["none"] / R, rtol=1e-6)
    R2 = nunes_ratio(2.3, 4.8, 12.0 * 1.2)
    np.testing.assert_allclose(r["M_all"]["nunes:d1.2"], r["M_all"]["none"] / R2, rtol=1e-6)


def test_process_a2_matches_corrector(corr):
    from sprayod.domain import Condition
    r = cp.process_cine("x", 12.0, corr, loader=_loader())
    tau = np.zeros((30, 32, 32), np.float32)
    tau[10:, 10:18, 10:18] = np.log(2)
    for name, cond in cp.variants(12.0, corr).items():
        if cond is None:
            assert f"a2:{name}" not in r["M_all"]
            continue
        want = np.nansum(corr.correct(tau, cond, chunk_frames=16).tau_true, axis=(1, 2)) * PIXEL_AREA_MM2
        np.testing.assert_allclose(r["M_all"][f"a2:{name}"], want, rtol=1e-4, atol=1e-9)
    assert r["M_all"]["a2:base"][15] > 0
    assert r["M_gt1_share_a2_base"].shape == (30,) and r["nozzle_share_a2_base"].shape == (30,)
    assert r["flag_count_a2_base"].shape == (30,)


def test_process_excludes_no_soi(corr):
    r = cp.process_cine("x", 12.0, corr, loader=_loader(flat=True))
    assert r["status"] == "no SOI"


def test_process_excludes_no_pretrigger_base(corr):
    ld = lambda p: (_toy()[0], np.arange(0, 30), SAT)  # noqa: E731
    assert cp.process_cine("x", 12.0, corr, loader=ld)["status"] == "no pre-trigger base"


def test_process_excludes_few_i0(corr):
    ld = lambda p: (_toy(blob_from=4)[0], np.r_[-5, -4, -3, np.arange(1, 28)], SAT)  # noqa: E731
    assert cp.process_cine("x", 12.0, corr, loader=ld)["status"] == "fewer than 3 I0 frames"


def test_process_no_reference_pixels(corr):
    stack = _toy()[0] * np.random.default_rng(0).uniform(0.2, 1.8, (30, 32, 32)).astype(np.float32)  # no clear pixel
    ld = lambda p: (stack, np.arange(-5, 25), SAT)  # noqa: E731
    assert cp.process_cine("x", 12.0, corr, loader=ld)["status"] == "no reference pixels"


def test_variants_ha_minus_out_of_domain(corr):
    v = cp.variants(12.0, corr)
    assert set(v) == {"base", "d0.8", "d1.2", "ha-2.5", "ha+2.5", "neq0.8", "neq1.25"}
    assert v["ha-2.5"] is None  # 2.3 - 2.5 < 0
    assert v["base"].half_angle_deg == 2.3 and v["base"].n_eq == 4.8 and v["base"].diameter_um == 12.0
    assert v["ha+2.5"].half_angle_deg == pytest.approx(4.8)
    assert v["neq0.8"].n_eq == pytest.approx(3.84) and v["neq1.25"].n_eq == pytest.approx(6.0)
    assert v["d1.2"].diameter_um == pytest.approx(14.4)


def test_saturation_in_black_subtracted_units(monkeypatch):
    seen = {}
    info = {"white_level": 4095, "black_level": 64, "image_count": 30, "first_image_no": -5}
    monkeypatch.setattr("sprayod.io.cine.cine_info", lambda p: info)
    monkeypatch.setattr(cp, "cine_info", lambda p: info)

    def fake_load(p, frames=None):
        seen["frames"] = frames
        return np.zeros((30, 4, 4), np.float32), 30

    monkeypatch.setattr(cp, "load_cine", fake_load)
    monkeypatch.setattr(cp, "image_numbers", lambda p, frames: np.arange(-5, 25))
    stack, nos, sat = cp._load_real("x")
    assert sat == 4095 - 64  # load_cine returns raw - BlackLevel, so is sat
    assert (seen["frames"].start, seen["frames"].stop, seen["frames"].step) == (0, 30, 1)
    assert nos[0] == -5 and stack.shape == (30, 4, 4)


def test_save_load_pass_roundtrip(corr, tmp_path):
    r = cp.process_cine("x", 12.0, corr, loader=_loader())
    cp.save_pass(tmp_path / "a.npz", r)
    b = cp.load_pass(tmp_path / "a.npz")
    assert b["status"] == "ok" and b["soi"] == r["soi"]
    np.testing.assert_array_equal(b["M_all"]["a2:base"], r["M_all"]["a2:base"])
    np.testing.assert_array_equal(b["excluded"], r["excluded"])
    cp.save_pass(tmp_path / "b.npz", cp.process_cine("x", 12.0, corr, loader=_loader(flat=True)))
    assert cp.load_pass(tmp_path / "b.npz")["status"] == "no SOI"


def test_share_flags_and_le1_use_tau_meas(corr):
    """Tall toy (100 rows): blob straddles the nozzle boundary (row 64); M_le1 is defined on tau_meas."""
    from sprayod.domain import Condition
    taus = {(62, 10): 0.9, (64, 10): 0.9, (63, 10): 1.5, (65, 10): 1.5, (70, 10): 0.5}
    stack = np.full((30, 100, 32), 1000.0, np.float32)
    for (r_, c_), t in taus.items():
        stack[10:, r_, c_] = 1000.0 * np.exp(-t)
    res = cp.process_cine("x", 12.0, corr, loader=lambda p: (stack, np.arange(-5, 25), SAT))
    assert res["status"] == "ok" and res["soi"] == 10
    cond = Condition(2.3, 4.8, 12.0)
    tt = lambda t: float(corr.correct(np.array([[[t]]], np.float32), cond).tau_true.ravel()[0])  # noqa: E731
    a09, a15, a05 = tt(0.9), tt(1.5), tt(0.5)
    assert a09 > 1.0 > 0.9  # tau_true > 1 while tau_meas <= 1: the two definitions of M_le1 differ
    area = PIXEL_AREA_MM2
    m_all = (2 * a09 + 2 * a15 + a05) * area
    m_le1 = (2 * a09 + a05) * area  # tau_meas <= 1 only; a tau_true-based M_le1 would be just a05*area
    m_noz = (a09 + a15) * area  # rows 62, 63
    k = 15
    np.testing.assert_allclose(res["M_all"]["a2:base"][k], m_all, rtol=1e-4)
    np.testing.assert_allclose(res["M_le1"]["a2:base"][k], m_le1, rtol=1e-4)
    assert res["M_le1"]["a2:base"][k] < res["M_all"]["a2:base"][k]
    np.testing.assert_allclose(res["nozzle_share_a2_base"][k], m_noz / m_all, rtol=1e-4)
    assert 0 < res["nozzle_share_a2_base"][k] < 1
    np.testing.assert_allclose(res["M_gt1_share_a2_base"][k], 2 * a15 / (2 * a09 + 2 * a15 + a05), rtol=1e-4)
    assert res["M_gt1_share_a2_base"][k] > 0
    # none model: tau_meas sums; le1 excludes the two tau=1.5 pixels
    np.testing.assert_allclose(res["M_le1"]["none"][k], (0.9 * 2 + 0.5) * area, rtol=1e-4)
    # flags: the two tau_meas = 1.5 pixels exceed the trusted ceiling (1.0); none before SOI
    assert res["flag_count_a2_base"][k] == 2 and res["flag_count_a2_base"][0] == 0
