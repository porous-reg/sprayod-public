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
    assert ok and s == "θc = 1.739°" and "N_eq" not in s


def test_camera_summary_out_of_range(limits):
    s, ok = camera_summary(FormState(focal="10", fnumber="22", distance="5000"), limits)
    assert not ok and "0.394–3.141°" in s and "N_eq" not in s


_ANGLE = dict(input_type="plvf", input="x.npz", plvf_unit="mm", half_angle="10", diameter="7")


def test_angle_mode_ignores_lens_fields():
    s = FormState(**_ANGLE, use_angle=True, collection_angle="1.5", focal="", fnumber="abc")
    p = s.to_params()
    assert (p.collection_angle, p.focal, p.fnumber, p.distance) == (1.5, None, None, None)


def test_lens_mode_ignores_stale_angle():
    s = FormState(**_ANGLE, use_angle=False, collection_angle="99", focal="135", fnumber="2.8", distance="1230")
    p = s.to_params()
    assert p.collection_angle is None and (p.focal, p.fnumber, p.distance) == (135.0, 2.8, 1230.0)


def test_required_fields_angle_mode():
    r = FormState(use_angle=True).required_fields()
    assert "collection_angle" in r and not {"focal", "fnumber", "distance", "magnification"} & set(r)
    assert "collection_angle" not in FormState().required_fields()


@pytest.mark.parametrize("v", ["0", "-1", "90", "1,5", "abc"])
def test_angle_mode_bad_value_names_field(v):
    with pytest.raises(InputError) as e:
        FormState(**_ANGLE, use_angle=True, collection_angle=v).to_params()
    assert LABELS["collection_angle"] in str(e.value)


@pytest.mark.parametrize("v,ok", [("0.394", True), ("3.141", True), ("3.1412", False), ("0", False), ("1,5", False)])
def test_camera_summary_angle(v, ok, limits):
    text, good = camera_summary(FormState(use_angle=True, collection_angle=v), limits)
    assert good is ok and ("0.394–3.141" in text or ok or v in ("0", "1,5"))
    if ok:
        assert text == f"θc = {float(v):.3f}°"


def test_camera_summary_angle_missing(limits):
    text, good = camera_summary(FormState(use_angle=True, focal="85", fnumber="2.8", distance="500"), limits)
    assert not good and LABELS["collection_angle"] in text


def test_collection_angle_labels():
    assert LABELS["collection_angle"] == "Collection angle θc (°)"
    assert LABELS["use_angle"] == "Enter the collection angle directly"
    assert "0.394–3.141" in TOOLTIPS["collection_angle"]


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


# ---------- image options ----------
def test_image_options_none_when_unchecked():
    assert FormState().to_image_options() is None


def test_image_options_from_checkboxes():
    o = FormState(images_png=True, images_gif=False, image_scale="auto", frame_rate="67200",
                  time_offset_ms="0.5", gif_fps="5", gif_step="4").to_image_options()
    assert o.png and not o.gif and o.scale == "auto"
    assert o.frame_rate_hz == 67200.0 and o.time_offset_ms == 0.5 and o.gif_fps == 5.0 and o.gif_step == 4
    d = FormState(images_gif=True).to_image_options()
    assert d.gif and not d.png and d.scale == "fixed" and d.frame_rate_hz is None and d.gif_step == 1


@pytest.mark.parametrize("field,value,label", [
    ("frame_rate", "-1", "frame_rate"), ("frame_rate", "abc", "frame_rate"), ("gif_fps", "0", "gif_fps"),
    ("gif_step", "1.5", "gif_step"), ("gif_step", "0", "gif_step"), ("time_offset_ms", "1,5", "time_offset_ms"),
])
def test_image_options_validation(field, value, label):
    with pytest.raises(InputError) as e:
        FormState(images_png=True, **{field: value}).to_image_options()
    assert LABELS[label] in str(e.value)


def test_image_labels():
    assert LABELS["images_png"] == "Frame PNGs" and LABELS["images_gif"] == "GIF animation"
    assert LABELS["image_scale"] == "Colour scale" and LABELS["frame_rate"] == "Frame rate (Hz)"
    assert LABELS["time_offset_ms"] == "Time of first frame (ms)"
    assert LABELS["gif_fps"] == "GIF fps" and LABELS["gif_step"] == "GIF: every Nth frame"


def test_image_options_gif_fps_above_50():
    with pytest.raises(InputError) as e:
        FormState(images_gif=True, gif_fps="60").to_image_options()
    assert LABELS["gif_fps"] in str(e.value) and "50" in str(e.value)


# ---------- frame ranges ----------
RAW = dict(input_type="raw", input="v.cine", half_angle="10", diameter="7", focal="135", fnumber="2.8",
           distance="1230")


def test_frame_labels_and_tooltips():
    assert LABELS["frames"] == "Frames (start:stop[:step])"
    assert LABELS["i0_frames"] == "I0 frames" and LABELS["dark_frames"] == "Dark frames"
    assert "0-based" in TOOLTIPS["frames"] and "stop" in TOOLTIPS["frames"]
    assert "input file" in TOOLTIPS["i0_frames"]


def test_i0_frames_replace_the_i0_file():
    assert "i0" not in FormState(**RAW, i0_frames="0:100").required_fields()
    p = FormState(**RAW, frames=" 200:400 ", i0_frames="0:100", dark_frames="").to_params()
    assert p.i0 is None and p.i0_frames == "0:100" and p.frames == "200:400" and p.dark_frames is None


def test_i0_file_or_frames_required_message():
    with pytest.raises(InputError) as e:
        FormState(**RAW).to_params()
    assert LABELS["i0"] in str(e.value) and LABELS["i0_frames"] in str(e.value)


@pytest.mark.parametrize("field", ["frames", "i0_frames", "dark_frames"])
def test_bad_frame_text_names_the_field(field):
    with pytest.raises(InputError) as e:
        FormState(**{**RAW, "i0_frames": "0:10", field: "5:2"}).to_params()
    assert LABELS[field] in str(e.value)
