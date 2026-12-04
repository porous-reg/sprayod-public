import json

import numpy as np
import pytest

from sprayod.nunes.ratio import THETA_MAX
from training.export_a1 import main

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def out_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("a1_models")
    try:
        main(["--out-models", str(d)])
    except FileNotFoundError as e:
        if "inputs missing" in str(e):
            pytest.skip(f"git-ignored export inputs are missing: {e}")
        raise
    return d


def test_resid_table_shape_and_finite(out_dir):
    with np.load(out_dir / "lut.npz") as z:
        r = z["resid_od"]
        assert r.shape == (13, 29, 15, 821) and r.dtype == np.float32
        assert np.all(np.isfinite(r))
        assert len(z.files) == 5


def test_card_engine(out_dir):
    card = json.loads((out_dir / "model_card.json").read_text(encoding="utf-8"))
    assert card["engine"] == "a1_resid_nunes" and card["r_method"] == "nunes_pyramid_tan"
    assert card["theta_max_rad"] == THETA_MAX
    assert card["et"] == {"spec": "C_add", "n_estimators": 350, "seed": card["training"]["seed"]}
    assert card["origin_rule"].startswith("if c(0) > 0:") and "m_c = first tau > 0" in card["origin_rule"]
    assert card["previous_model"]["engine"] == "lut" and "v1_metrics" not in card
    assert len(card["support"]) == 840


def test_golden_only(out_dir, tmp_path):
    import pandas as pd

    from training.data import FEATURES, TARGET

    out = tmp_path / "golden_a1.csv"
    main(["--golden-only", "--out-models", str(out_dir), "--out-golden", str(out)])
    g = pd.read_csv(out)
    assert list(g.columns) == FEATURES + [TARGET, "R", "pred"] and len(g) == 20
    assert sorted(g["diffuser_half_angle_deg"].unique()) == [0, 5, 10, 15, 20, 25, 30]
    assert np.all((g["pred"] >= 0) & (g["pred"] <= 8)) and np.all((g["R"] > 0) & (g["R"] <= 1))


def test_golden_only_requires_out_models(tmp_path, capsys):
    with pytest.raises(SystemExit) as e:
        main(["--golden-only", "--out-golden", str(tmp_path / "g.csv")])
    assert e.value.code == 2
    assert "--out-models" in capsys.readouterr().err
    assert not (tmp_path / "g.csv").exists()
