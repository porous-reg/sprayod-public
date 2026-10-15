import subprocess
import sys
from pathlib import Path

import pytest

from sprayod.gui.form import LABELS, TOOLTIPS, FormState, camera_summary, clean_path
from sprayod.pipeline import InputError


def test_required_fields_by_type():
    assert "i0" in FormState(input_type="raw").required_fields()
    assert "od_base" in FormState(input_type="odmap").required_fields()
    assert "plvf_unit" in FormState(input_type="plvf").required_fields()


def test_required_fields_distance_or_magnification():
    assert "distance" in FormState().required_fields()
    assert "magnification" not in FormState().required_fields()
    r = FormState(use_magnification=True).required_fields()
    assert "magnification" in r and "distance" not in r


def test_to_params_lists_all_missing():
    with pytest.raises(InputError) as e:
        FormState(input_type="plvf").to_params()
    msg = str(e.value)
    assert LABELS["half_angle"] in msg and LABELS["plvf_unit"] in msg


def test_to_params_parses_numbers():
    p = FormState(input_type="plvf", input="x.npz", plvf_unit="mm", half_angle="10", diameter="7",
                  focal="85", fnumber="2.8", distance="500").to_params()
    assert p.half_angle == 10.0 and p.distance == 500.0 and p.magnification is None
    assert p.q_ext == "auto" and p.wavelength == 525.0


def test_to_params_magnification_mode():
    p = FormState(input_type="plvf", input="x.npz", plvf_unit="um", half_angle="10", diameter="7",
                  focal="85", fnumber="2.8", magnification="0.1", distance="500",
                  use_magnification=True).to_params()
    assert p.magnification == 0.1 and p.distance is None


def test_comma_decimal_rejected_naming_field():
    with pytest.raises(InputError) as e:
        FormState(input_type="plvf", input="x.npz", plvf_unit="mm", half_angle="10", diameter="7",
                  focal="85", fnumber="2,8", distance="500").to_params()
    assert LABELS["fnumber"] in str(e.value) and "," in str(e.value)


def test_invalid_and_nonpositive_values():
    with pytest.raises(InputError) as e:
        FormState(input_type="plvf", input="x.npz", plvf_unit="mm", half_angle="abc", diameter="-1",
                  focal="85", fnumber="2.8", distance="500").to_params()
    msg = str(e.value)
    assert LABELS["half_angle"] in msg and LABELS["diameter"] in msg


def test_q_ext_number_and_raw_type():
    p = FormState(input_type="raw", input="a.tif", i0="b.tif", half_angle="10", diameter="7",
                  focal="85", fnumber="2.8", distance="500", q_ext="2.1").to_params()
    assert p.q_ext == 2.1 and str(p.i0) == "b.tif"


def test_camera_summary_example(limits):
    s, ok = camera_summary(FormState(focal="85", fnumber="2.8", distance="500"), limits)
    assert ok and "1.81" in s and "1.739" in s


def test_camera_summary_out_of_range(limits):
    s, ok = camera_summary(FormState(focal="10", fnumber="22", distance="5000"), limits)
    assert not ok and "1–8" in s


def test_camera_summary_incomplete(limits):
    s, ok = camera_summary(FormState(focal="85"), limits)
    assert not ok and s


def test_angle_label_and_tooltip():
    assert LABELS["half_angle"] == "Diffuser half-angle (°)" and "20° diffuser → 10" in TOOLTIPS["half_angle"]


def test_form_does_not_import_qt():
    code = "import sys, sprayod.gui.form; assert not any(m.startswith('PySide6') for m in sys.modules)"
    subprocess.run([sys.executable, "-c", code], check=True)


_BASE = dict(input_type="plvf", input="x.npz", plvf_unit="mm", diameter="7",
             focal="85", fnumber="2.8", distance="500")


def test_half_angle_zero_allowed():
    assert FormState(half_angle="0", **_BASE).to_params().half_angle == 0.0


def test_half_angle_negative_rejected():
    with pytest.raises(InputError) as e:
        FormState(half_angle="-1", **_BASE).to_params()
    assert LABELS["half_angle"] in str(e.value)


def test_saturation_negative_rejected_zero_ok():
    with pytest.raises(InputError) as e:
        FormState(half_angle="10", saturation="-5", **_BASE).to_params()
    assert LABELS["saturation"] in str(e.value)
    assert FormState(half_angle="10", saturation="0", **_BASE).to_params().saturation == 0.0


def test_blank_unneeded_od_base_ignored():
    p = FormState(half_angle="10", od_base="", **_BASE).to_params()
    assert p.od_base is None
    p = FormState(input_type="raw", input="a", i0="b", half_angle="10", diameter="7", focal="85",
                  fnumber="2.8", distance="500", od_base="", plvf_unit="").to_params()
    assert p.od_base is None and p.plvf_unit is None


def test_quoted_pasted_paths_are_cleaned():
    # Windows "Copy as path" adds double quotes around the path
    p = FormState(input_type="raw", input=r' "B:\data\spray.npz" ', i0=r'"B:\data\i0.npz"',
                  dark=r' "B:\data\dark.npz"', half_angle="10", diameter="7",
                  focal="85", fnumber="2.8", distance="500").to_params()
    assert p.input == Path(r"B:\data\spray.npz")
    assert p.i0 == Path(r"B:\data\i0.npz")
    assert p.dark == Path(r"B:\data\dark.npz")


def test_quotes_only_path_counts_as_missing():
    with pytest.raises(InputError) as e:
        FormState(input_type="plvf", input='""', plvf_unit="mm", half_angle="10", diameter="7",
                  focal="85", fnumber="2.8", distance="500").to_params()
    assert LABELS["input"] in str(e.value)


def test_clean_path():
    assert clean_path(r' "C:\a b\x.npz" ') == r"C:\a b\x.npz"
    assert clean_path(r"  C:\x  ") == r"C:\x"
    assert clean_path(None) == ""
