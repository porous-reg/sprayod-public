import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sprayod.nunes.ratio import THETA_MAX
from training.data import FEATURES

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "src" / "sprayod" / "models"
V1 = ROOT / "tests" / "data" / "v1_model"


def test_model_card_and_lut():
    """Shipped card and table: A1 (Nunes R + ExtraTrees residual) on the S1 axes (A2 Task 4)."""
    card = json.loads((MODELS / "model_card.json").read_text(encoding="utf-8"))
    assert card["engine"] == "a1_resid_nunes" and card["features"] == FEATURES
    assert card["r_method"] == "nunes_pyramid_tan" and card["theta_max_rad"] == THETA_MAX
    assert card["origin_rule"].startswith("if c(0) > 0:") and "m_c = first tau > 0" in card["origin_rule"]
    assert card["feature_ranges"]["diffuser_half_angle_deg"] == [0, 30]
    assert len(card["support"]) == 840 and card["simulation"]["z_sim_mm"] == 1230
    assert card["table"] == "S1" and card["table_axes_shape"] == [25, 15, 37, 411] and card["tau_step"] == 0.02
    assert card["previous_model"]["engine"] == "lut" and "v1_metrics" not in card
    with np.load(MODELS / "lut.npz") as z:
        assert "true_od" not in z.files
        assert z["resid_od"].shape == (25, 15, 37, 411) and z["resid_od"].dtype == np.float32
        assert np.all(np.isfinite(z["resid_od"]))
    assert sorted(p.name for p in MODELS.iterdir() if p.suffix != ".py") == ["lut.npz", "model_card.json"]
    assert (MODELS / "lut.npz").stat().st_size <= 20 * 1024**2


def test_v1_card_metadata_and_golden():
    """v1 card and table kept in tests/data/v1_model for rollback tests (in-sample regression fixture)."""
    card = json.loads((V1 / "model_card.json").read_text(encoding="utf-8"))
    assert card["engine"] == "lut" and card["features"] == FEATURES
    assert card["monotone_method"] == "support_isotonic" and card["tau_step"] == 0.01
    assert card["lut_accept_ratio"] == 1.025 and "paper_note" in card
    assert card["table_axes_shape"] == [13, 29, 15, 821]
    assert len(card["support"]) == 840 and card["simulation"]["z_sim_mm"] == 1230
    from training.lut import TABLE_AXES, table_predict

    g = pd.read_csv(ROOT / "tests" / "data" / "golden_v1.csv")
    assert len(g) == 20 and list(g.columns) == FEATURES + ["true_od", "pred"]
    with np.load(V1 / "lut.npz") as z:
        assert z["true_od"].shape == (13, 29, 15, 821) and z["true_od"].dtype == np.float32
        assert np.all(np.diff(z["true_od"], axis=-1) >= 0)
        pred = table_predict(z["true_od"], TABLE_AXES, g[FEATURES].to_numpy(float))
    assert np.allclose(pred, g["pred"], atol=1e-5)


def test_export_fails_early_without_inputs(tmp_path, monkeypatch):
    from training import export_lut

    out = tmp_path / "models"
    monkeypatch.setattr(export_lut, "RESULTS", tmp_path / "empty")
    monkeypatch.setattr(export_lut, "DATA_CSV", tmp_path / "missing.csv")
    monkeypatch.setattr(export_lut, "MODELS", out)
    monkeypatch.setattr(export_lut, "GOLDEN", tmp_path / "data" / "golden_v1.csv")
    with pytest.raises(FileNotFoundError) as e:
        export_lut.main([])
    msg = str(e.value)
    assert "training.lut_eval" in msg and "training.benchmark" in msg and "missing.csv" in msg
    assert not out.exists() and not (tmp_path / "data").exists()


def test_export_lut_defaults_do_not_touch_shipped_files():
    """The v1 exporter writes to staging by default, never to the shipped A1 files or golden_v1.csv."""
    from training import export_lut

    shipped, golden = MODELS.resolve(), (ROOT / "tests" / "data" / "golden_v1.csv").resolve()
    assert export_lut.MODELS.resolve() != shipped and shipped not in export_lut.MODELS.resolve().parents
    assert export_lut.GOLDEN.resolve() != golden
    assert export_lut.MODELS.name == "v1_export"
    with pytest.raises(SystemExit):  # explicit flags exist (argparse), --help exits
        export_lut.main(["--help"])
