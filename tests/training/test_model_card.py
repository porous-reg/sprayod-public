import json
from pathlib import Path

import numpy as np
import pandas as pd

from training.data import FEATURES

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "src" / "sprayod" / "models"


def test_model_card_and_lut():
    card = json.loads((MODELS / "model_card.json").read_text())
    assert card["engine"] == "lut" and card["features"] == FEATURES
    assert card["feature_ranges"]["diffuser_half_angle_deg"] == [0, 30]
    assert len(card["support"]) == 840 and card["simulation"]["z_sim_mm"] == 1230
    with np.load(MODELS / "lut.npz") as z:
        assert z["true_od"].shape == (13, 29, 15, 821) and z["true_od"].dtype == np.float32
        assert np.all(np.diff(z["true_od"], axis=-1) >= 0)
    assert (MODELS / "lut.npz").stat().st_size <= 20 * 1024**2


def test_card_metadata_and_golden():
    card = json.loads((MODELS / "model_card.json").read_text())
    assert card["monotone_method"] == "support_isotonic" and card["tau_step"] == 0.01
    assert card["lut_accept_ratio"] == 1.025 and "paper_note" in card
    assert card["table_axes_shape"] == [13, 29, 15, 821]
    assert sorted(p.name for p in MODELS.iterdir() if p.suffix != ".py") == ["lut.npz", "model_card.json"]
    from training.lut import TABLE_AXES, table_predict

    g = pd.read_csv(ROOT / "tests" / "data" / "golden_v1.csv")
    assert len(g) == 20 and list(g.columns) == FEATURES + ["true_od", "pred"]
    with np.load(MODELS / "lut.npz") as z:
        pred = table_predict(z["true_od"], TABLE_AXES, g[FEATURES].to_numpy(float))
    assert np.allclose(pred, g["pred"], atol=1e-5)
