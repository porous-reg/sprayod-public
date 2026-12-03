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


# ---------------------------------------------------------------- Task 4: metrics
from training.po1_mass import metrics as mt  # noqa: E402,F401

_N, _SOI, _W_US = 60, 10, 200.0  # EOI_rel = ceil(200/58.8235) = 4; X = 50 (no exit); W1 [3,49]; W2 [5,49]


def _z(n=10):
    z = np.arange(n) - (n - 1) / 2
    return z / z.std(ddof=1)  # mean 0, std(ddof=1) 1


def _cine(sig, soi=_SOI, n=_N, models=("none", "nunes:base", "a2:base", "a2:ha-2.5"), excluded=None):
    """sig(t_aligned) -> signal; pre-SOI offset 3 is removed by the background subtraction."""
    m = np.full(n, 3.0)
    m[soi:] += np.array([sig(t - soi) for t in range(soi, n)])
    return {"status": "ok", "soi": soi, "n_i0": 5, "tau_sum": np.ones(n), "band_sum": np.zeros(n),
            "excluded": np.zeros(n, bool) if excluded is None else excluded,
            "M_all": {k: m.copy() for k in models}}


def _cond(amp_by_model, n_views=10, n_rep=5, sig=lambda t: 100.0, soi=_SOI):
    """cond_data whose views scale the model signal by 1 + a_model * z_v."""
    z = _z(n_views)
    data = {}
    for v in range(n_views):
        cs = []
        for _ in range(n_rep):
            c = _cine(sig, soi)
            for k in c["M_all"]:
                a = amp_by_model.get(k.split(":")[0], 0.0)
                c["M_all"][k] = 3.0 + (c["M_all"][k] - 3.0) * (1 + a * z[v])
            cs.append(c)
        data[v] = cs
    return data


def test_background_skips_excluded():
    M = np.array([1.0, 1.0, 99.0, 1.0, 5.0, 5.0])
    ex = np.array([0, 0, 1, 0, 0, 0], bool)
    out = mt.background_subtract(M, 4, ex)
    assert out[4] == pytest.approx(4.0) and out[0] == pytest.approx(0.0)
    assert mt.background_subtract(M, 4)[0] == pytest.approx(1.0 - 25.5)


def test_align_shifts_and_pads_nan():
    a = mt.align([np.arange(6.0), np.arange(8.0)], [2, 3])
    assert a.shape == (2, 5)
    assert list(a[0, :4]) == [2, 3, 4, 5] and np.isnan(a[0, 4])
    assert list(a[1]) == [3, 4, 5, 6, 7]


def test_p1_identical_views_cv_zero_indeterminate():
    d = _cond({})
    n, a = mt.p1(d, "none"), mt.p1(d, "a2")
    assert n["S1"] == pytest.approx(0.0, abs=1e-12)
    j = mt.judge_p1(n, a)
    assert not j["determinate"] and j["pass"] is None and "S1_none" in j["reason"]


def test_p1_pass():
    d = _cond({"none": 0.10, "a2": 0.05})
    n, a = mt.p1(d, "none"), mt.p1(d, "a2_mlp")
    assert n["S1"] == pytest.approx(0.10, abs=1e-9) and a["S1"] == pytest.approx(0.05, abs=1e-9)
    assert n["W1"] == (3, 49) and n["X"] == 50 and n["n_views"] == 10 and n["n_shots"] == 50
    assert mt.judge_p1(n, a) == {"determinate": True, "pass": True, "reason": ""}


def test_p1_fail():
    d = _cond({"none": 0.10, "a2": 0.09})
    j = mt.judge_p1(mt.p1(d, "none"), mt.p1(d, "a2"))
    assert j["determinate"] and j["pass"] is False


def test_p1_noise_floor_makes_indeterminate():
    rng = np.random.default_rng(1)
    d = _cond({"none": 0.03})
    for cs in d.values():  # large shot-to-shot noise: N1 = CV_rep / sqrt(5) >> 0.5 * S1
        for c in cs:
            for k in c["M_all"]:
                c["M_all"][k] = 3.0 + (c["M_all"][k] - 3.0) * (1 + 0.5 * rng.standard_normal())
    n, a = mt.p1(d, "none"), mt.p1(d, "a2")
    assert n["N1"] > 0.1 and n["n_rep"] == 5
    j = mt.judge_p1(n, a)
    assert not j["determinate"] and "2*N1" in j["reason"]


def _rise(t):  # 10 % rise after EOI_rel = 4
    return 100.0 * (1 + 0.10 * min(1.0, max(0.0, (t - 4) / 5)))


def test_p2_gain_detected():
    d_n = _cond({}, sig=_rise)
    d_a = _cond({}, sig=lambda t: 100.0)
    n = mt.p2(d_n, "none", width_us=_W_US)
    a = mt.p2(d_a, "a2", width_us=_W_US)
    assert n["W2"] == (5, 49) and n["eoi_rel"] == 4
    assert n["G"] == pytest.approx(1.10 / 1.02 - 1.0, abs=1e-9)  # t0 = frame 5 is already 2 % up
    assert a["G"] == pytest.approx(0.0, abs=1e-12)
    assert mt.judge_p2(n, a) == {"determinate": True, "pass": True, "reason": ""}


def test_p2_short_window_indeterminate():
    d = _cond({}, sig=_rise)
    for cs in d.values():  # shorten every cine so that X = 7 and W2 = [5, 6]
        for c in cs:
            for k in ("tau_sum", "band_sum", "excluded"):
                c[k] = c[k][: _SOI + 7]
            c["M_all"] = {k: v[: _SOI + 7] for k, v in c["M_all"].items()}
    n = mt.p2(d, "none", width_us=_W_US)
    assert n["status"] == "indeterminate" and n["reason"] == "W2 < 3 frames" and n["W2"] == (5, 6)
    j = mt.judge_p2(n, mt.p2(d, "a2", width_us=_W_US))
    assert not j["determinate"] and j["reason"] == "W2 < 3 frames"


def _noisy(seed=5):
    rng = np.random.default_rng(seed)
    d = _cond({}, sig=_rise)
    for cs in d.values():
        for c in cs:
            eps = 1 + 0.05 * rng.standard_normal(_N)  # same noise for every model
            for k in c["M_all"]:
                c["M_all"][k] = c["M_all"][k] * eps
    return d


def test_p2_bootstrap_seed_reproducible():
    d = _noisy()
    a = mt.p2(d, "none", width_us=_W_US, seed=0)
    b = mt.p2(d, "none", width_us=_W_US, seed=0)
    c = mt.p2(d, "none", width_us=_W_US, seed=1)
    assert a["n2"] == b["n2"] and a["G"] == b["G"]
    assert a["n2"] > 0 and a["n2"] != c["n2"]


def test_p2_uses_same_resamples_for_models():
    d = _noisy()
    assert mt.p2(d, "none", width_us=_W_US)["n2"] == pytest.approx(
        mt.p2(d, "a2", width_us=_W_US)["n2"], rel=1e-12)


def test_missing_views_indeterminate():
    d = _cond({"none": 0.1}, n_views=9)
    r = mt.p1(d, "none")
    assert r["status"] == "indeterminate" and r["reason"] == "fewer than 10 views" and r["n_views"] == 9
    r2 = mt.p2(d, "none", width_us=_W_US)
    assert r2["reason"] == "fewer than 10 views"
    assert not mt.judge_p1(r, mt.p1(d, "a2"))["determinate"]


def test_excluded_cines_counted():
    d = _cond({"none": 0.1})
    d[0][0] = {"status": "no SOI", "soi": -1, "n_i0": 0}
    d[1][0] = {"status": "no SOI", "soi": -1, "n_i0": 0}
    d[2][0] = {"status": "fewer than 3 I0 frames", "soi": 12, "n_i0": 1}
    r = mt.p1(d, "none")
    assert r["n_excluded"] == 3 and r["n_shots"] == 47 and r["n_views"] == 10
    assert r["excluded_reasons"] == {"no SOI": 2, "fewer than 3 I0 frames": 1}
    # a view with only failed cines drops out of the view count
    d[3] = [{"status": "no SOI", "soi": -1, "n_i0": 0}]
    assert mt.p1(d, "none")["n_views"] == 9


def test_soi_shift_moves_window():
    d = _cond({"none": 0.1})
    r0, r1 = mt.p1(d, "none"), mt.p1(d, "none", soi_shift=1)
    assert r0["X"] == r1["X"] == 50  # X is relative to the unshifted SOI
    assert r0["W1"] == (3, 49) and r1["W1"] == (3, 48)
    p0 = mt.p2(d, "none", width_us=_W_US)
    p1_ = mt.p2(d, "none", width_us=_W_US, soi_shift=-1)
    assert p0["W2"] == (5, 49) and p1_["W2"] == (5, 50)


def test_out_of_domain_variant():
    d = _cond({"none": 0.1})
    r = mt.p1(d, "a2", variant="ha-2.5")  # present: control
    assert r["status"] == "ok"
    for cs in d.values():
        for c in cs:
            del c["M_all"]["a2:ha-2.5"]
    r = mt.p1(d, "a2", variant="ha-2.5")
    assert r["status"] == "out of domain"
    assert mt.p2(d, "a2", variant="ha-2.5", width_us=_W_US)["status"] == "out of domain"
    assert mt.p1(d, "none", variant="ha-2.5")["status"] == "ok"  # none has no variant
    assert not mt.judge_p1(mt.p1(d, "none"), r)["determinate"]


def _res(s1n, s1a, gn, ga, n2=0.0, s1nu=None, gnu=None, n1=0.0):
    ok = {"status": "ok", "reason": ""}
    return {"p1": {"none": {"S1": s1n, "N1": n1, **ok}, "a2": {"S1": s1a, "N1": n1, **ok},
                   "nunes": {"S1": s1nu if s1nu is not None else s1n, "N1": n1, **ok}},
            "p2": {"none": {"G": gn, "n2": n2, **ok}, "a2": {"G": ga, "n2": n2, **ok},
                   "nunes": {"G": gnu if gnu is not None else gn, "n2": n2, **ok}}}


def _passing(): return _res(0.10, 0.05, 0.10, 0.0)


def test_decide_needs_two_each():
    r = {(2, 100): _passing(), (2, 200): _passing(), (2, 300): _res(0.10, 0.05, 0.01, 0.0)}
    assert mt.decide(r)["verdict"] == "pass"  # P2 determinate in two of three
    r[(2, 200)] = _res(0.10, 0.05, 0.01, 0.0)  # now only one determinate P2
    d = mt.decide(r)
    assert d["verdict"] == "indeterminate" and d["n_det_p1"] == 3 and d["n_det_p2"] == 1
    assert mt.decide({(2, 100): _passing()})["verdict"] == "indeterminate"


def test_decide_any_fail_fails():
    r = {(2, 100): _passing(), (2, 200): _passing(), (2, 300): _res(0.10, 0.09, 0.10, 0.0)}
    d = mt.decide(r)
    assert d["verdict"] == "fail" and d["p1"][(2, 300)]["pass"] is False
    r = {(2, 100): _passing(), (2, 200): _passing(), (2, 300): _res(0.10, 0.05, 0.10, 0.5)}
    assert mt.decide(r)["verdict"] == "fail"
    # a failing condition fails even when fewer than two are determinate overall
    assert mt.decide({(2, 100): _res(0.10, 0.09, 0.0, 0.0)})["verdict"] == "fail"


def test_p2_pass_limit_uses_noise():
    assert mt.judge_p2(*[_res(0, 0, 0.10, 0.03, n2=0.02)["p2"][k] for k in ("none", "a2")])["pass"]
    assert not mt.judge_p2(*[_res(0, 0, 0.10, 0.03, n2=0.005)["p2"][k] for k in ("none", "a2")])["pass"]
    j = mt.judge_p2(*[_res(0, 0, 0.10, 0.0, n2=0.04)["p2"][k] for k in ("none", "a2")])
    assert not j["determinate"] and "3*n2" in j["reason"]


def test_a2_vs_nunes_counts_and_majority():
    r = {(2, 100): _res(0.10, 0.05, 0.10, 0.0, s1nu=0.09, gnu=0.08),
         (2, 200): _res(0.10, 0.05, 0.10, 0.0, s1nu=0.09, gnu=0.08),
         (2, 300): _res(0.10, 0.05, 0.10, 0.0, s1nu=0.01, gnu=0.08)}
    o = mt.a2_vs_nunes(r)
    assert (o["s1_smaller"], o["g_smaller"], o["n_det_p1"], o["n_det_p2"]) == (2, 3, 3, 3)
    assert o["majority"] is True
    r[(2, 200)] = _res(0.10, 0.05, 0.10, 0.0, s1nu=0.01, gnu=0.08)
    assert mt.a2_vs_nunes(r)["majority"] is False


# ---------------------------------------------------------------- Task 4 fix round 1
def test_unknown_model_raises():
    d = _cond({"none": 0.1})
    for bad in ("Nunes", "typo", "a2mlp"):
        with pytest.raises(ValueError):
            mt.p1(d, bad)
        with pytest.raises(ValueError):
            mt.p2(d, bad, width_us=_W_US)


def test_missing_variant_counts_n_missing():
    d = _cond({"none": 0.1})
    for cs in d.values():
        for c in cs:
            del c["M_all"]["a2:ha-2.5"]
    r = mt.p1(d, "a2", variant="ha-2.5")
    assert r["status"] == "out of domain" and r["n_missing"] == 50


def test_model_with_no_variants_raises():
    d = _cond({"none": 0.1})
    for cs in d.values():
        for c in cs:
            for k in [k for k in c["M_all"] if k.startswith("nunes")]:
                del c["M_all"][k]
    with pytest.raises(ValueError):
        mt.p1(d, "nunes")


def test_p1_n1_not_computable_is_indeterminate():
    d = _cond({"none": 0.10, "a2": 0.05}, n_rep=1)
    n, a = mt.p1(d, "none"), mt.p1(d, "a2")
    assert np.isnan(n["N1"]) and n["S1"] == pytest.approx(0.10, abs=1e-9)
    assert mt.judge_p1(n, a) == {"determinate": False, "pass": None, "reason": "N1 not computable"}


def test_w1_empty_indeterminate():
    d = _cond({"none": 0.1})
    for cs in d.values():
        for c in cs:  # band fraction 1 from the SOI frame on: exit at SOI, X = 0
            c["band_sum"] = np.ones(_N)
    r = mt.p1(d, "none")
    assert r["X"] <= 3 and r["status"] == "indeterminate" and r["reason"] == "W1 empty"
    assert not mt.judge_p1(r, mt.p1(d, "a2"))["determinate"]


def test_m_t0_nonpositive_indeterminate():
    d = _cond({}, sig=lambda t: 0.0 if t == 5 else 100.0)  # M(t0) = 0 after background
    r = mt.p2(d, "none", width_us=_W_US)
    assert r["status"] == "indeterminate" and r["reason"] == "M(t0) <= 0"


def _p1r(s1, n1=0.0): return {"status": "ok", "S1": s1, "N1": n1, "reason": ""}
def _p2r(g, n2=0.0): return {"status": "ok", "G": g, "n2": n2, "reason": ""}


def test_p1_threshold_boundaries_inclusive():
    # S1_none = 0.02 exactly (binary-exact scale used below for the other bounds)
    assert mt.judge_p1(_p1r(0.02), _p1r(0.0))["determinate"]
    assert not mt.judge_p1(_p1r(0.0199), _p1r(0.0))["determinate"]
    # S1_none = 2*N1 exactly
    assert mt.judge_p1(_p1r(0.5, 0.25), _p1r(0.0))["determinate"]
    assert not mt.judge_p1(_p1r(0.5, 0.2501), _p1r(0.0))["determinate"]
    # S1_a2 = 0.8 * S1_none: 0.8 * 0.5 = 0.4 exactly in the product used by the code
    assert mt.judge_p1(_p1r(0.5), _p1r(0.8 * 0.5))["pass"] is True
    assert mt.judge_p1(_p1r(0.5), _p1r(0.4001))["pass"] is False


def test_p2_threshold_boundaries_inclusive():
    assert mt.judge_p2(_p2r(0.05), _p2r(0.0))["determinate"]
    assert not mt.judge_p2(_p2r(0.0499), _p2r(0.0))["determinate"]
    assert mt.judge_p2(_p2r(0.75, 0.25), _p2r(0.0))["determinate"]  # G = 3*n2
    assert not mt.judge_p2(_p2r(0.75, 0.2501), _p2r(0.0))["determinate"]
    assert mt.judge_p2(_p2r(0.75, 0.25), _p2r(0.5))["pass"] is True  # G_a2 = 2*n2 = 0.5
    assert mt.judge_p2(_p2r(0.75, 0.25), _p2r(0.5001))["pass"] is False
    assert mt.judge_p2(_p2r(0.5, 0.0), _p2r(0.02))["pass"] is True  # floor 0.02
    assert mt.judge_p2(_p2r(0.5, 0.0), _p2r(0.0201))["pass"] is False


# ---------------------------------------------------------------- Task 5: roi cumulative helper
def test_cumulative_roi_rect(tmp_path):
    p = _write_lvm(tmp_path / "a.lvm", width_us=500)
    t, cum = roi417.cumulative_roi([p])
    f = lambda us: float(np.interp(us * 1e-6, t, cum, left=0.0, right=1.0))  # noqa: E731
    assert f(-50) == 0.0
    assert f(250) == pytest.approx(0.5, abs=0.01)
    assert f(900) == pytest.approx(1.0, abs=1e-6)


def test_cumulative_at_100_interpolates(monkeypatch):
    t = np.array([0.0, 1e-3])
    curves = {750: (t, np.array([0.0, 1.0])), 800: (t, np.array([0.0, 0.5]))}
    monkeypatch.setattr(roi417, "_folder_cumulative", lambda p, d: curves[d])
    # 780 us is 0.6 of the way from 750 to 800: 0.4 * 1.0 + 0.6 * 0.5 = 0.7 at t = 1 ms
    assert roi417.cumulative_at(100, np.array([1e-3]))[0] == pytest.approx(0.7)


def test_cumulative_at_200_uses_folder(monkeypatch):
    t = np.array([0.0, 1e-3])
    monkeypatch.setattr(roi417, "_folder_cumulative", lambda p, d: (t, np.array([0.0, float(d)])))
    assert roi417.cumulative_at(200, np.array([1e-3]))[0] == pytest.approx(500.0)
    assert roi417.cumulative_at(200, np.array([-1.0]))[0] == 0.0


# ---------------------------------------------------------------- Task 5: run module
import json  # noqa: E402
import re  # noqa: E402

from training.po1_mass import run  # noqa: E402

_PRIMARY_KEYS = {(2, 100), (2, 200), (2, 300)}


def _tree(root, spec):
    """spec: {(case, pressure): (n_views, n_reps)} -> empty .cine files with the real names."""
    for (case, p), (nv, nr) in spec.items():
        d = root / f"case{case}" / f"{p}bar"
        d.mkdir(parents=True, exist_ok=True)
        for v in range(nv):
            for r in range(1, nr + 1):
                (d / f"case{case}_{p}bar_DEG{v * 10:03d}({r}).cine").write_bytes(b"")


@pytest.fixture
def fake(monkeypatch):
    calls = []

    def loader(path):
        calls.append(str(path))
        return _toy()

    monkeypatch.setattr(run, "LOADER", loader)
    monkeypatch.setattr(run.roi417, "width_for", lambda p: 300.0)
    monkeypatch.setattr(run.roi417, "cumulative_at", lambda p, t: np.clip(np.asarray(t) / 3e-4, 0.0, 1.0))
    monkeypatch.setattr(run, "free_gb", lambda: 64.0)
    monkeypatch.setattr(run, "HEADER", lambda p: dict(_HDR))
    monkeypatch.setattr(run, "check_clean_tree", lambda: None)
    return calls


_HDR = {"image_count": 30, "first_image_no": -5, "black_level": 64, "white_level": 4095}


def test_discovery_pattern_underscore(tmp_path):
    _tree(tmp_path, {(2, 200): (2, 2), (3, 100): (1, 1)})
    (tmp_path / "case2" / "200bar" / "case2_200barDEG000(1).cine").write_bytes(b"")  # old name: ignored
    (tmp_path / "case2" / "200bar" / "notes.txt").write_text("x")
    refs = run.discover(tmp_path)
    assert len(refs) == 5
    r = [x for x in refs if (x.case, x.pressure, x.view, x.rep) == (2, 200, 10, 2)]
    assert len(r) == 1 and r[0].path.name == "case2_200bar_DEG010(2).cine"
    assert [x.case for x in run.discover(tmp_path, cases=[3])] == [3]
    assert run.npz_path(tmp_path / "res", r[0]).name == "case2_200bar_DEG010_2.npz"


def test_resume_skips_existing(tmp_path, fake, corr):
    _tree(tmp_path / "in", {(2, 200): (2, 2)})
    refs = run.discover(tmp_path / "in")
    res = tmp_path / "res"
    (res / "cines").mkdir(parents=True)
    np.savez(run.npz_path(res, refs[0]), status=np.array("no SOI"), provenance=np.array(run.provenance(corr)))
    done, skipped = run.process_missing(refs, res, corr)
    assert (done, skipped) == (3, 1)
    assert len(fake) == 3 and str(refs[0].path) not in fake
    assert all(run.npz_path(res, r).exists() for r in refs)


def test_free_ram_guard_aborts(tmp_path, fake, corr, monkeypatch):
    _tree(tmp_path / "in", {(2, 100): (1, 1), (2, 200): (1, 2), (2, 300): (1, 1)})
    monkeypatch.setattr(run, "free_gb", lambda: 5.0)
    with pytest.raises(run.LowMemory, match="12"):
        run.process_missing(run.discover(tmp_path / "in"), tmp_path / "res", corr)
    assert fake == []
    assert not list((tmp_path / "res").glob("cines/*.npz"))
    with pytest.raises(run.LowMemory):
        run.run_full(None, tmp_path / "in", tmp_path / "res", corr=corr)
    assert not (tmp_path / "res" / "po1_result.json").exists()


_FULL = {(2, 100): (2, 2), (2, 200): (2, 2), (2, 300): (2, 2), (3, 200): (2, 1)}


def test_run_full_on_fake_tree(tmp_path, fake, corr):
    _tree(tmp_path / "in", _FULL)
    res = tmp_path / "res"
    out = run.run_full(None, tmp_path / "in", res, corr=corr, plv_path=tmp_path / "missing.mat")
    j = json.loads(out.read_text())
    assert out == res / "po1_result.json"
    assert {"decision", "sensitivity", "report_only", "hashes"} <= set(j)
    h = j["hashes"]
    assert h["spec_commit"] == "b8db9e4" and h["spec_change_commit"] == "6f1a136"
    assert h["model_sha256"] == corr.model_sha256 and h["card_sha256"] == corr.card_sha256
    if h["sprayod_head"].startswith("unavailable"):
        pytest.skip("not inside a git work tree: the run cannot record its commit")
    assert len(h["sprayod_head"]) == 40
    assert j["decision"]["verdict"] == "indeterminate"  # 2 views only
    assert set(j["decision"]["conditions"]) == {"case2_100bar", "case2_200bar", "case2_300bar"}
    assert "case3_200bar" in j["report_only"]["conditions"]
    assert "case3_200bar" not in j["decision"]["conditions"]
    ro = j["report_only"]
    assert ro["s3_absolute"] == "no input (fuel unknown)"
    assert {"s1_pressure_ratio", "s2_shape", "tau_gt1_share", "nozzle_share", "avg_plv_check"} <= set(ro)
    assert ro["avg_plv_check"]["status"].startswith("not determinable")
    assert j["n_cines"]["ok"] == 14 and j["excluded"] == []
    assert "a2_vs_nunes" in j["decision"]
    assert "n2_a2" in j["decision"]["conditions"]["case2_200bar"]["p2"]["a2"]
    sens = j["sensitivity"]
    names = {s["name"] for s in sens["scenarios"]}
    assert {"d0.8", "d1.2", "ha+2.5", "neq0.8", "neq1.25", "soi_shift-1", "soi_shift+1",
            "exit_thr0.0025", "exit_thr0.01"} <= names
    assert sens["out_of_domain"] == ["ha-2.5"]
    assert all("conclusion_flips" in s and "conditions" in s for s in sens["scenarios"])
    figs = res / "figures"
    for c in ("case2_100bar", "case2_200bar", "case2_300bar"):
        for stem in ("p1_cv_vs_time", "p2_mass_vs_time", "views_mass"):
            assert (figs / f"{stem}_{c}.png").stat().st_size > 0
    assert len(list((res / "cines").glob("*.npz"))) == 14


def test_run_full_records_excluded_cines(tmp_path, fake, corr, monkeypatch):
    _tree(tmp_path / "in", {(2, 100): (1, 1), (2, 200): (1, 1), (2, 300): (1, 1)})
    flat = lambda path: _toy(flat=True)  # noqa: E731
    monkeypatch.setattr(run, "LOADER", flat)
    j = json.loads(run.run_full(None, tmp_path / "in", tmp_path / "res", corr=corr,
                                plv_path=tmp_path / "x.mat").read_text())
    assert len(j["excluded"]) == 3 and j["excluded"][0]["status"] == "no SOI"
    assert j["n_cines"] == {"ok": 0, "excluded": 3, "total": 3}


def test_decide_gets_primary_only(tmp_path, fake, corr, monkeypatch):
    _tree(tmp_path / "in", _FULL)
    seen = {}
    orig_d, orig_v = run.mt.decide, run.mt.a2_vs_nunes
    monkeypatch.setattr(run.mt, "decide", lambda r: seen.setdefault("decide", set(r)) and orig_d(r))
    monkeypatch.setattr(run.mt, "a2_vs_nunes", lambda r: seen.setdefault("vs", set(r)) and orig_v(r))
    run.run_full(None, tmp_path / "in", tmp_path / "res", corr=corr, plv_path=tmp_path / "x.mat")
    assert seen["decide"] == _PRIMARY_KEYS and seen["vs"] == _PRIMARY_KEYS


def test_full_refuses_limit(tmp_path, fake, corr):
    with pytest.raises(ValueError, match="limit"):
        run.run_full([2], tmp_path / "in", tmp_path / "res", corr=corr, limit=2)


def test_dev_stage_never_writes_decision(tmp_path, fake, capsys):
    _tree(tmp_path / "in", {(3, 100): (2, 2), (3, 200): (2, 2), (2, 200): (2, 2)})
    res = tmp_path / "res"
    lines = run.run_dev(tmp_path / "in", res, limit=3)
    text = capsys.readouterr().out + "\n".join(lines)
    assert not (res / "po1_result.json").exists()
    assert not (res / "cines").exists() and not list(res.glob("**/*.npz"))
    assert len(fake) == 3 and all("case3" in c for c in fake)  # case 3 only, limit applied
    assert "nunes" not in text.lower() and "a2" not in text.lower()
    assert "soi" in text and "EOI" in text and "nan" in text.lower()


def test_dev_none_pass_matches_process_cine(corr):
    a = run.none_pass("x", loader=_loader())
    b = cp.process_cine("x", 12.0, corr, loader=_loader())
    assert a["status"] == "ok" and a["soi"] == b["soi"]
    np.testing.assert_allclose(a["M_all"]["none"], b["M_all"]["none"])
    np.testing.assert_allclose(a["tau_sum"], b["tau_sum"])
    assert set(a["M_all"]) == {"none"}
    assert run.none_pass("x", loader=_loader(flat=True))["status"] == "no SOI"


def test_dev_rejects_other_cases(tmp_path, fake):
    _tree(tmp_path / "in", {(2, 200): (1, 1)})
    run.run_dev(tmp_path / "in", tmp_path / "res", limit=None)
    assert fake == []  # case 2 is never read in dev


def test_pressure_ratio_normalised():
    data = {(2, 100): _cond({}, sig=lambda t: 1.0), (2, 200): _cond({}, sig=lambda t: 2.0),
            (2, 300): _cond({}, sig=lambda t: 3.0)}
    r = run.pressure_ratio(data, {100: _W_US, 200: _W_US, 300: _W_US})
    assert r["m_a2_t0"] == pytest.approx([1.0, 2.0, 3.0])
    assert r["m_a2_normalised"] == pytest.approx([0.5, 1.0, 1.5])
    assert r["roi_normalised"] == pytest.approx(np.array([5.51, 5.41, 5.46]) / 5.46, rel=1e-9)
    assert r["ratio"] == pytest.approx(np.array(r["m_a2_normalised"]) / np.array(r["roi_normalised"]))
    assert run.pressure_ratio({(2, 200): data[(2, 200)]}, {200: _W_US})["status"].startswith("not computable")


def test_shape_corr_perfect_and_shifts():
    cum = lambda p, t: np.clip(np.asarray(t) / 4e-4, 0.0, 1.0)  # noqa: E731
    data = _cond({}, sig=lambda t: min(max(t, 0), 4) / 4.0 * 10.0 + 1e-9)
    r = run.shape_corr(data, 200, _W_US, cum)  # eoi_rel = 4
    assert set(r["corr"]) == {"-1", "0", "1"} and r["corr"]["0"] == pytest.approx(1.0, abs=1e-6)
    assert "tau > 1" in r["note"]


def test_json_clean_handles_numpy_nan():
    out = run.json_clean({"a": np.float32(1.5), "b": np.nan, (2, 100): np.arange(2), "c": (1, 2),
                          "d": np.bool_(True)})
    assert json.loads(json.dumps(out)) == {"a": 1.5, "b": None, "(2, 100)": [0, 1], "c": [1, 2], "d": True}


def test_avg_plv_check(tmp_path, fake, corr):
    import scipy.io as sio
    # lab file: 70 frames, inj_start = 8 (1-based) -> SOI at index 7; toy SOI is frame 10, W1 starts at k = 3
    lab = np.zeros((1, 70), dtype=object)
    for j in range(70):
        lab[0, j] = np.zeros((32, 32), np.float32)
    mat = tmp_path / "000Avg.mat"
    sio.savemat(mat, {"avg_plv": lab, "inj_start": 8.0, "fps": 17000.0, "scale": 0.18787879, "analysis_range": 70.0})
    _tree(tmp_path / "in", {(2, 200): (1, 2)})
    refs = run.discover(tmp_path / "in")
    res = tmp_path / "res"
    run.process_missing(refs, res, corr)
    cond_data, _ = run.load_conditions(refs, res)
    # blob lab map at the matching index: k = 4 -> index 7 + 4 = 11
    blob = np.zeros((32, 32), np.float32)
    blob[10:18, 10:18] = 0.007
    lab[0, 11] = blob
    sio.savemat(mat, {"avg_plv": lab, "inj_start": 8.0, "fps": 17000.0, "scale": 0.18787879, "analysis_range": 70.0})
    out = run.avg_plv_check(cond_data[(2, 200)][0], k_frame=4, mat_path=mat)
    assert out["status"] == "ok" and out["lab_frame_index"] == 11
    assert out["pearson_r"] == pytest.approx(1.0, abs=1e-6)
    assert out["ratio_of_sums"] == pytest.approx(64 * np.log(2.0) / (64 * 0.007), rel=1e-3)
    assert "not determinable" in out["ratio_note"]
    bad = run.avg_plv_check(cond_data[(2, 200)][0], k_frame=200, mat_path=mat)
    assert bad["status"].startswith("not determinable")


# ---------------------------------------------------------------- Task 5 fix round 1
def test_matching_provenance_skipped_mismatch_reprocessed(tmp_path, fake, corr):
    _tree(tmp_path / "in", {(2, 200): (1, 2)})
    refs = run.discover(tmp_path / "in")
    res = tmp_path / "res"
    assert run.process_missing(refs, res, corr) == (2, 0)
    assert run.process_missing(refs, res, corr) == (0, 2)  # same code and model: skipped
    with np.load(run.npz_path(res, refs[0])) as old:  # close the file: Windows cannot replace an open one
        data = {k: old[k] for k in old.files}
    data["provenance"] = np.array(run.provenance(corr).replace("model_sha256", "model_sha256_x"))
    np.savez(run.npz_path(res, refs[0]), **data)  # stale: other code/model
    logs = []
    assert run.process_missing(refs, res, corr, log=logs.append) == (1, 1)
    assert any("reprocessing" in x for x in logs)
    np.savez(run.npz_path(res, refs[1]), status=np.array("ok"))  # no provenance at all
    assert run.process_missing(refs, res, corr, log=lambda *_: None) == (1, 1)


def test_load_conditions_refuses_stale(tmp_path, fake, corr):
    _tree(tmp_path / "in", {(2, 200): (1, 1)})
    refs = run.discover(tmp_path / "in")
    run.process_missing(refs, tmp_path / "res", corr)
    run.load_conditions(refs, tmp_path / "res", prov=run.provenance(corr))
    with pytest.raises(run.StaleCache):
        run.load_conditions(refs, tmp_path / "res", prov="other")


def test_provenance_tracks_code_and_model(corr, monkeypatch):
    p = json.loads(run.provenance(corr))
    assert set(p) == {"spec_change_commit", "model_sha256", "card_sha256", "code_sha256"}
    assert p["spec_change_commit"] == "6f1a136" and p["model_sha256"] == corr.model_sha256
    monkeypatch.setattr(run, "_CODE_FILES", ("frames.py", "__init__.py"))
    assert json.loads(run.provenance(corr))["code_sha256"] != p["code_sha256"]


def test_full_refuses_without_case2_or_primary_conditions(tmp_path, fake, corr):
    _tree(tmp_path / "in", {(3, 200): (1, 1), (2, 100): (1, 1), (2, 200): (1, 1)})
    res = tmp_path / "res"
    with pytest.raises(ValueError, match="all cases"):
        run.run_full([3], tmp_path / "in", res, corr=corr)
    with pytest.raises(ValueError, match="primary"):  # case 2 has no 300 bar cines
        run.run_full(None, tmp_path / "in", res, corr=corr)
    assert not (res / "po1_result.json").exists() and fake == []


def test_full_refuses_existing_result_unless_overwrite(tmp_path, fake, corr):
    _tree(tmp_path / "in", {(2, 100): (1, 1), (2, 200): (1, 1), (2, 300): (1, 1)})
    res = tmp_path / "res"
    out = run.run_full(None, tmp_path / "in", res, corr=corr, plv_path=tmp_path / "x.mat")
    out.write_text("{\"marker\": 1}")
    with pytest.raises(FileExistsError, match="overwrite"):
        run.run_full(None, tmp_path / "in", res, corr=corr, plv_path=tmp_path / "x.mat")
    assert json.loads(out.read_text()) == {"marker": 1}
    run.run_full(None, tmp_path / "in", res, corr=corr, plv_path=tmp_path / "x.mat", overwrite=True)
    assert "decision" in json.loads(out.read_text())
    # I4: the old result is moved aside under a UTC timestamp, never deleted
    moved = [p for p in res.glob("po1_result.*.json")]
    assert len(moved) == 1 and json.loads(moved[0].read_text()) == {"marker": 1}
    assert re.fullmatch(r"po1_result\.\d{8}T\d{6}Z(-\d+)?\.json", moved[0].name)
    assert not list(res.glob("*.tmp"))  # M3: no temporary file left behind


def test_report_only_errors_do_not_block_decision(tmp_path, fake, corr, monkeypatch):
    _tree(tmp_path / "in", {(2, 100): (1, 1), (2, 200): (1, 1), (2, 300): (1, 1)})

    def boom(*a, **k):
        raise RuntimeError("boom")

    monkeypatch.setattr(run, "pressure_ratio", boom)
    monkeypatch.setattr(run, "make_figures", boom)
    j = json.loads(run.run_full(None, tmp_path / "in", tmp_path / "res", corr=corr,
                                plv_path=tmp_path / "x.mat").read_text())
    assert j["decision"]["verdict"] == "indeterminate" and "hashes" in j
    assert j["report_only"]["s1_pressure_ratio"] == {"error": "RuntimeError: boom"}
    assert j["figures"] == {"error": "RuntimeError: boom"}
    assert j["report_only"]["tau_gt1_share"]  # other items still computed


# ---------------------------------------------------------------- final-review fix wave
# I1: negative-tau diagnostic in the per-cine pass
def test_neg_sum_counts_negative_tau_of_lit_pixels(corr):
    stack, nos, sat = _toy()
    stack[12:, 0, 0] = 1100.0  # brighter than I0: tau = -ln(1.1) < 0
    stack[12:, 0, 1] = 0.0  # I <= 0: NaN, not counted
    r = cp.process_cine("x", 12.0, corr, loader=lambda p: (stack, nos, sat))
    assert r["status"] == "ok" and r["neg_sum"].shape == (30,)
    np.testing.assert_allclose(r["neg_sum"][15], np.log(1.1), rtol=1e-4)  # raw tau units, before any model
    np.testing.assert_allclose(r["neg_sum"][:10], 0.0, atol=1e-9)
    assert (r["neg_sum"] >= 0).all()


def _cond_neg(neg, n_views=10, n_rep=5):
    d = _cond({"none": 0.10, "a2": 0.05})
    for cs in d.values():
        for c in cs:
            c["neg_sum"] = np.where(np.arange(_N) >= _SOI, neg, 0.0)
            c["M_le1"] = {k: v * 0.5 for k, v in c["M_all"].items()}
    return d


def test_clamp_bias_fraction_and_a2_sym():
    from sprayod.nunes.ratio import nunes_ratio
    d = _cond_neg(neg=20.0)
    out = run.clamp_bias({(2, 200): d}, {200: _W_US})
    c = out["case2_200bar"]
    assert "report-only" in c["label"] and "not part of the decision" in c["label"]
    R = nunes_ratio(2.3, 4.8, 11.35)
    assert c["R_base"] == pytest.approx(R)
    frac = 20.0 * PIXEL_AREA_MM2 / 100.0  # none mass after background = 100
    assert c["neg_frac"]["raw"]["W1"] == pytest.approx(frac, rel=1e-6)
    assert c["neg_frac"]["raw"]["W2"] == pytest.approx(frac, rel=1e-6)
    assert c["neg_frac"]["bg_subtracted"]["W1"] == pytest.approx(frac, rel=1e-6)  # neg is 0 before SOI
    # a2_sym = a2 - neg / R: a constant offset shrinks the mean, so the view CV of a2_sym grows
    a2, sym = c["models"]["a2"], c["models"]["a2_sym"]
    off = 20.0 * PIXEL_AREA_MM2 / R
    assert sym["p1"]["S1"] == pytest.approx(0.05 * 100.0 / (100.0 - off), rel=1e-6)
    assert a2["p1"]["S1"] == pytest.approx(0.05, rel=1e-6)
    assert {"determinate", "pass", "reason"} <= set(sym["judge_p1"]) and "judge_p2" in sym
    assert "G" in sym["p2"] and "S1" in c["models"]["none"]["p1"]


def test_clamp_bias_does_not_touch_the_unknown_model_guard():
    d = _cond_neg(neg=1.0)
    with pytest.raises(ValueError):
        mt.p1(d, "a2_sym")
    run.clamp_bias({(2, 200): d}, {200: _W_US})  # works without metrics knowing "a2_sym"
    assert all("a2_sym" not in c["M_all"] for cs in d.values() for c in cs)  # input not modified


def test_le1_report_only_uses_m_le1():
    d = _cond_neg(neg=0.0)
    out = run.le1_items({(2, 200): d}, {200: _W_US})
    c = out["case2_200bar"]
    assert "report-only" in c["label"]
    assert set(c["p1"]) == {"none", "nunes", "a2"} and set(c["p2"]) == {"none", "nunes", "a2"}
    # M_le1 = M_all / 2 here and the background is subtracted per cine: same CVs as M_all
    assert c["p1"]["none"]["S1"] == pytest.approx(0.10, rel=1e-6)
    assert c["judge_p1"] == {"determinate": True, "pass": True, "reason": ""}
    for cs in d.values():
        for c_ in cs:
            c_["M_le1"]["none"] = c_["M_all"]["none"] * 0.0 + 3.0  # le1 none mass flat: S1 = nan or 0
    assert run.le1_items({(2, 200): d}, {200: _W_US})["case2_200bar"]["p1"]["none"]["S1"] != pytest.approx(0.10)


# I2: unreadable cines and header preflight
def test_unreadable_cine_saved_with_status(tmp_path, fake, corr, monkeypatch):
    _tree(tmp_path / "in", {(2, 200): (1, 3)})
    refs = run.discover(tmp_path / "in")
    bad = {refs[0].path.name: OSError("disk read error"),
           refs[1].path.name: ValueError("x.cine: not a readable Phantom cine file (truncated file?)")}

    def loader(path):
        if path.name in bad:
            raise bad[path.name]
        return _toy()

    monkeypatch.setattr(run, "LOADER", loader)
    res = tmp_path / "res"
    assert run.process_missing(refs, res, corr, log=lambda *_: None) == (3, 0)
    s0 = cp.load_pass(run.npz_path(res, refs[0]))["status"]
    s1 = cp.load_pass(run.npz_path(res, refs[1]))["status"]
    assert s0.startswith("unreadable: ") and "disk read error" in s0
    assert s1.startswith("unreadable: ") and "truncated" in s1
    assert cp.load_pass(run.npz_path(res, refs[2]))["status"] == "ok"
    logs = []
    assert run.process_missing(refs, res, corr, log=logs.append) == (2, 1)  # unreadable ones retried on resume
    assert sum("trying again" in x for x in logs) == 2
    data, excl = run.load_conditions(refs, res, prov=run.provenance(corr))
    assert len(excl) == 2 and all(e["status"].startswith("unreadable") for e in excl)
    monkeypatch.setattr(run, "LOADER", lambda p: _toy())  # the read error was transient
    assert run.process_missing(refs, res, corr, log=lambda *_: None) == (2, 1)
    assert run.load_conditions(refs, res)[1] == []


def test_other_loader_errors_still_raise(tmp_path, fake, corr, monkeypatch):
    _tree(tmp_path / "in", {(2, 200): (1, 1)})

    def loader(path):
        raise RuntimeError("bug")

    monkeypatch.setattr(run, "LOADER", loader)
    with pytest.raises(RuntimeError, match="bug"):
        run.process_missing(run.discover(tmp_path / "in"), tmp_path / "res", corr)


def test_preflight_records_anomalies(tmp_path, monkeypatch):
    _tree(tmp_path, {(2, 200): (1, 4)})
    refs = run.discover(tmp_path)
    hdr = {r.path.name: dict(_HDR) for r in refs}
    hdr[refs[1].path.name]["first_image_no"] = -3
    hdr[refs[2].path.name]["image_count"] = 25

    def header(p):
        if p.name == refs[3].path.name:
            raise ValueError("x: not a readable Phantom cine file (no cine file header)")
        return hdr[p.name]

    monkeypatch.setattr(run, "HEADER", header)
    pf = run.preflight(refs)
    issues = {a["cine"]: a["issue"] for a in pf["anomalies"]}
    assert set(issues) == {refs[1].path.name, refs[2].path.name, refs[3].path.name}
    assert "first_image_no" in issues[refs[1].path.name]
    assert "image_count" in issues[refs[2].path.name]
    assert "header unreadable" in issues[refs[3].path.name]
    assert pf["n_cines"] == 4 and pf["n_read"] == 3
    assert pf["distinct"]["image_count"] == {"30": 2, "25": 1}

    def boom(p):
        raise RuntimeError("bug")

    monkeypatch.setattr(run, "HEADER", boom)
    with pytest.raises(RuntimeError):
        run.preflight(refs)


def test_run_full_writes_preflight_and_does_not_abort(tmp_path, fake, corr, monkeypatch):
    _tree(tmp_path / "in", {(2, 100): (1, 1), (2, 200): (1, 1), (2, 300): (1, 1)})
    monkeypatch.setattr(run, "HEADER", lambda p: {**_HDR, "first_image_no": -2})
    j = json.loads(run.run_full(None, tmp_path / "in", tmp_path / "res", corr=corr,
                                plv_path=tmp_path / "x.mat").read_text())
    assert len(j["preflight"]["anomalies"]) == 3 and "decision" in j


# I3: traceability
def test_check_clean_tree(monkeypatch):
    import subprocess

    def fake_run(out):
        return lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")

    seen = {}

    def spy(cmd, **kw):
        seen["cmd"] = cmd
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(run.subprocess, "run", spy)
    run.check_clean_tree()
    assert seen["cmd"][:3] == ["git", "status", "--porcelain"]
    assert "training/po1_mass" in seen["cmd"] and "src/sprayod" in seen["cmd"]
    monkeypatch.setattr(run.subprocess, "run", fake_run(" M training/po1_mass/run.py\n"))
    with pytest.raises(ValueError, match="uncommitted"):
        run.check_clean_tree()

    def no_git(cmd, **kw):
        raise FileNotFoundError("git")

    monkeypatch.setattr(run.subprocess, "run", no_git)
    with pytest.raises(ValueError, match="git"):
        run.check_clean_tree()


def test_run_full_refuses_dirty_tree_before_any_work(tmp_path, fake, corr, monkeypatch):
    _tree(tmp_path / "in", {(2, 100): (1, 1), (2, 200): (1, 1), (2, 300): (1, 1)})

    def dirty():
        raise ValueError("uncommitted changes")

    monkeypatch.setattr(run, "check_clean_tree", dirty)
    with pytest.raises(ValueError, match="uncommitted"):
        run.run_full(None, tmp_path / "in", tmp_path / "res", corr=corr)
    assert fake == [] and not (tmp_path / "res" / "po1_result.json").exists()


def test_run_full_refuses_when_sources_change_during_the_run(tmp_path, fake, corr, monkeypatch):
    _tree(tmp_path / "in", {(2, 100): (1, 1), (2, 200): (1, 1), (2, 300): (1, 1)})
    calls = {"n": 0}
    orig = run.get_hashes

    def drifting(c):
        calls["n"] += 1
        h = orig(c)
        return {**h, "sprayod_head": h["sprayod_head"] + ("x" if calls["n"] > 1 else "")}

    monkeypatch.setattr(run, "get_hashes", drifting)
    with pytest.raises(ValueError, match="changed during the run"):
        run.run_full(None, tmp_path / "in", tmp_path / "res", corr=corr, plv_path=tmp_path / "x.mat")
    assert not (tmp_path / "res" / "po1_result.json").exists()


def test_hashes_record_sources_and_model_files(corr):
    import hashlib
    from pathlib import Path
    h = run.get_hashes(corr)
    files = h["files"]
    pkg = Path(run.__file__).resolve().parent
    for f in pkg.glob("*.py"):
        assert f"training/po1_mass/{f.name}" in files
    assert any(k.endswith("sprayod/engine.py") for k in files)
    assert any(k.endswith("sprayod/nunes/ratio.py") for k in files)
    card = [k for k in files if k.endswith("model_card.json")]
    assert len(card) == 1 and files[card[0]] == corr.card_sha256  # model files: raw bytes
    assert any(k.endswith(".npz") and v == corr.model_sha256 for k, v in files.items())
    want = hashlib.sha256((pkg / "run.py").read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    assert files["training/po1_mass/run.py"] == want
    assert "CRLF" in h["normalisation"]


def test_text_hash_normalises_crlf():
    assert run.text_sha256(b"a\r\nb\r\n") == run.text_sha256(b"a\nb\n")
    assert run.text_sha256(b"a\nb") != run.text_sha256(b"a\nc")


def test_code_sha256_uses_lf_bytes(tmp_path):
    for sub, eol in (("lf", b"\n"), ("crlf", b"\r\n")):
        (tmp_path / sub).mkdir()
        for f in run._CODE_FILES:
            (tmp_path / sub / f).write_bytes(eol.join([b"x = 1", f.encode(), b""]))
    assert run.code_sha256(tmp_path / "lf") == run.code_sha256(tmp_path / "crlf")
    (tmp_path / "lf" / run._CODE_FILES[0]).write_bytes(b"x = 2\n")
    assert run.code_sha256(tmp_path / "lf") != run.code_sha256(tmp_path / "crlf")


# I4: full needs all cases
def test_full_refuses_partial_cases(tmp_path, fake, corr):
    _tree(tmp_path / "in", {(2, 100): (1, 1), (2, 200): (1, 1), (2, 300): (1, 1)})
    for cases in ([2], [1, 2, 3, 4], [2, 3]):
        with pytest.raises(ValueError, match="all cases"):
            run.run_full(cases, tmp_path / "in", tmp_path / "res", corr=corr)
    assert fake == []
    run.run_full([5, 4, 3, 2, 1], tmp_path / "in", tmp_path / "res", corr=corr, plv_path=tmp_path / "x.mat")
    assert run.main(["--stage", "full", "--cases", "2"]) == 2  # refused before any discovery or git check


# M1: widths before any cine
def test_widths_checked_before_processing(tmp_path, fake, corr, monkeypatch):
    _tree(tmp_path / "in", {(2, 100): (1, 1), (2, 200): (1, 1), (2, 300): (1, 1)})

    def no_e(p):
        raise FileNotFoundError("E: missing")

    monkeypatch.setattr(run.roi417, "width_for", no_e)
    with pytest.raises(FileNotFoundError):
        run.run_full(None, tmp_path / "in", tmp_path / "res", corr=corr)
    assert fake == []


# M2: non-finite a2 / nunes
def test_judge_nonfinite_a2_is_indeterminate():
    for bad in (np.nan, np.inf):
        assert mt.judge_p1(_p1r(0.5), _p1r(bad)) == {"determinate": False, "pass": None,
                                                    "reason": "a2 value not finite"}
        assert mt.judge_p2(_p2r(0.5), _p2r(bad)) == {"determinate": False, "pass": None,
                                                    "reason": "a2 value not finite"}


def test_a2_vs_nunes_skips_nonfinite_nunes():
    r = {(2, 100): _res(0.10, 0.05, 0.10, 0.0, s1nu=0.09, gnu=0.08),
         (2, 200): _res(0.10, 0.05, 0.10, 0.0, s1nu=np.nan, gnu=np.nan),
         (2, 300): _res(0.10, 0.05, 0.10, 0.0, s1nu=0.09, gnu=0.08)}
    o = mt.a2_vs_nunes(r)
    assert o["n_det_p1"] == 3 and o["n_comparable_p1"] == 2 and o["s1_smaller"] == 2
    assert o["n_comparable_p2"] == 2 and o["g_smaller"] == 2 and o["majority"] is True
    assert o["nunes_not_finite"] == {"p1": 1, "p2": 1}


# M3: atomic JSON write
def test_write_json_atomic(tmp_path, monkeypatch):
    out = tmp_path / "po1_result.json"
    out.write_text("{\"old\": 1}")
    run.write_json_atomic(out, {"a": np.float32(1.5)})
    assert json.loads(out.read_text()) == {"a": 1.5} and not list(tmp_path.glob("*.tmp"))

    def bad_replace(a, b):
        raise OSError("replace failed")

    monkeypatch.setattr(run.os, "replace", bad_replace)
    with pytest.raises(OSError):
        run.write_json_atomic(out, {"a": 2})
    assert json.loads(out.read_text()) == {"a": 1.5}  # the old file is intact


# end-to-end: 10 views x 5 repeats, determinate verdict
def _e2e_loader(path):
    """View-dependent blob width (P1 signal), darker blob after EOI (P2 rise), 1 % pixel noise."""
    m = run._NAME.match(path.name)
    case, p, deg, rep = (int(x) for x in m.groups())
    rng = np.random.default_rng(1000 * p + 10 * deg + rep)
    n = 30
    stack = np.full((n, 32, 32), 1000.0, np.float32)
    w = 6 + deg // 10  # 6..15 columns
    stack[10:, 10:18, 8: 8 + w] = 500.0
    stack[20:, 10:18, 8: 8 + w] = 420.0  # EOI_rel = 6 (300 us), W2 = [7, 19]: the mass rises inside W2
    stack *= (1.0 + 0.01 * rng.standard_normal(stack.shape)).astype(np.float32)
    return stack, np.arange(-5, n - 5), SAT


@pytest.mark.slow
def test_e2e_ten_views_five_repeats(tmp_path, fake, corr, monkeypatch):
    monkeypatch.setattr(run, "LOADER", _e2e_loader)
    _tree(tmp_path / "in", {(2, 100): (10, 5), (2, 200): (10, 5), (2, 300): (10, 5)})
    out = run.run_full(None, tmp_path / "in", tmp_path / "res", corr=corr, plv_path=tmp_path / "x.mat",
                       log=lambda *_: None)
    j = json.loads(out.read_text())
    d = j["decision"]
    assert d["verdict"] in ("pass", "fail"), d
    assert d["n_det_p1"] >= 2 and d["n_det_p2"] >= 2
    assert {"decision", "sensitivity", "preflight", "hashes"} <= set(j)
    ro = j["report_only"]
    assert {"clamp_bias", "le1"} <= set(ro)
    for c in ("case2_100bar", "case2_200bar", "case2_300bar"):
        cb = ro["clamp_bias"][c]
        assert "error" not in cb and cb["neg_frac"]["raw"]["W1"] > 0
        assert {"none", "a2", "a2_sym"} == set(cb["models"])
        assert "judge_p1" in ro["le1"][c]
    print("E2E", d["verdict"], d["n_det_p1"], d["n_det_p2"],
          {c: (v["judge_p1"], v["judge_p2"]) for c, v in d["conditions"].items()})
