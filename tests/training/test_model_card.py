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


A1 = ROOT / "tests" / "data" / "a1_model"
A1_CARD_SHA256 = "19b9a59fbe36e421ddd813449be88576a3cd3c9f3b74cf710435ad250d41fef1"  # ac565e1 card
A1_LUT_SHA256 = "5c9181ac017a87bb3653e755230ebc8f4c78a1436945d1df19b8068f0a12b8a1"  # ac565e1 lut.npz


def _sha(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_model_card_and_mlp():
    """Shipped card and weights: a2_mlp (Nunes R + MLP residual ensemble, A2 Task 11)."""
    card = json.loads((MODELS / "model_card.json").read_text(encoding="utf-8"))
    assert card["engine"] == "a2_mlp" and card["features"] == FEATURES and card["model_file"] == "mlp.npz"
    assert card["model_sha256"] == _sha(MODELS / "mlp.npz")
    assert card["previous_card_sha256"] == A1_CARD_SHA256 == card["previous_model"]["card_sha256"]
    assert card["previous_model"]["engine"] == "a1_resid_nunes"
    assert card["r_method"] == "nunes_pyramid_tan" and card["theta_max_rad"] == THETA_MAX
    assert card["origin_rule"].startswith("if c(0) > 0:") and "m_c = first tau > 0" in card["origin_rule"]
    assert card["trusted_tau_meas_max"] == 1.0
    a1card = json.loads((A1 / "model_card.json").read_text(encoding="utf-8"))
    assert card["support"] == a1card["support"] and card["feature_ranges"] == a1card["feature_ranges"]
    assert card["simulation"] == a1card["simulation"] and len(card["support"]) == 840
    assert card["training_rows"] == card["training"]["rows"] == 16192 and card["include_selection"] is True
    assert card["tau_axis"] == {"min": -0.2, "max": 8.0, "step": 0.02, "n": 411, "source": card["tau_axis"]["source"]}
    m = card["mlp"]
    assert (m["variant"], m["width"], m["depth"], m["ensemble"], m["activation"]) == ("MLP_a", 128, 3, 5, "SiLU")
    assert len(m["best_epochs"]) == 5 and isinstance(m["seed"], int)
    assert not {"et", "table", "table_axes_shape", "table_axes"} & set(card)
    with np.load(MODELS / "mlp.npz") as z:
        assert int(z["n_layers"]) == 4
        assert z["W0"].shape == (5, 6, 128) and z["W3"].shape == (5, 128, 1) and z["b3"].shape == (5, 1, 1)
        assert np.all([np.isfinite(z[k]).all() for k in z.files])
        from training.lut import TABLE_AXES_S1
        assert np.array_equal(z["tau_axis"], TABLE_AXES_S1["tau_meas"])
    assert sorted(p.name for p in MODELS.iterdir() if p.is_file() and p.suffix != ".py") == ["mlp.npz",
                                                                                              "model_card.json"]
    src = card["trusted_range_source"]
    assert src.startswith("V2e (") and "ceiling is tau_meas <= 1 (" in src and "no claim of better" in src
    assert "Earlier, for the model it replaces: V2d (" in src and ". Earlier, for other models: V2c" in src
    assert ".." not in src
    assert card["csv_fixes"].startswith("ID 470 ") and card["replaces_model"]["engine"] == "a2_mlp"
    assert card["replaces_model"]["model_sha256"] == "73b91862fff40e5ce2240679a9d4bdb18e0e429dba3c2abbddff6170f0764823"
    assert "CSV grid only" in card["support_source"]
    assert (MODELS / "mlp.npz").stat().st_size <= 2 * 1024**2  # far below the 25 MiB limit


def test_a1_fixture_is_the_ac565e1_model():
    """A1 card and table kept in tests/data/a1_model (back-compat and V2d method b)."""
    assert _sha(A1 / "model_card.json") == A1_CARD_SHA256 and _sha(A1 / "lut.npz") == A1_LUT_SHA256
    card = json.loads((A1 / "model_card.json").read_text(encoding="utf-8"))
    assert card["engine"] == "a1_resid_nunes" and card["table"] == "S1"
    assert card["table_axes_shape"] == [25, 15, 37, 411] and card["previous_model"]["engine"] == "lut"
    with np.load(A1 / "lut.npz") as z:
        assert "true_od" not in z.files and z["resid_od"].shape == (25, 15, 37, 411)


def test_card_text_matches_mlp_writer():
    """The card text fields equal what training.a2.mlp.mlp_card writes from the A1 base card (no hand-only edit)."""
    from training.a2.mlp import REPLACES_MODEL, SUPPORT_SOURCE, trusted_range_source

    card = json.loads((MODELS / "model_card.json").read_text(encoding="utf-8"))
    a1card = json.loads((A1 / "model_card.json").read_text(encoding="utf-8"))
    assert card["trusted_range_source"] == trusted_range_source(a1card["trusted_range_source"], csv_fixes=True)
    assert card["replaces_model"] == REPLACES_MODEL
    assert card["support_source"] == SUPPORT_SOURCE


def test_table_exporters_refuse_the_a2_mlp_folder(tmp_path):
    """export_a1 / export_s1 / export_s2 must not overwrite the shipped a2_mlp card with a table card (I3)."""
    from training.a2.export_s1 import write_model
    from training.export_a1 import main as export_a1_main
    from training.export_a1 import refuse_a2_mlp_dir

    with pytest.raises(SystemExit, match="a2_mlp"):
        refuse_a2_mlp_dir(MODELS)
    with pytest.raises(SystemExit, match="a2_mlp"):
        export_a1_main(["--out-models", str(MODELS)])  # refused before any fit
    d = tmp_path / "m"
    d.mkdir()
    (d / "model_card.json").write_text(json.dumps({"engine": "a2_mlp"}), encoding="utf-8")
    with pytest.raises(SystemExit, match="a2_mlp"):
        write_model(d, np.zeros((1, 1, 1, 1), np.float32), {}, {"engine": "a1_resid_nunes"})
    assert sorted(p.name for p in d.iterdir()) == ["model_card.json"]
    refuse_a2_mlp_dir(tmp_path / "empty")  # no card: allowed
    (d / "model_card.json").write_text(json.dumps({"engine": "a1_resid_nunes"}), encoding="utf-8")
    refuse_a2_mlp_dir(d)  # table card: allowed


def test_hashed_cards_are_lf_blobs():
    """card_sha256 is over the file bytes; .gitattributes (-text) keeps them equal to the git blob on every OS."""
    for p in (MODELS / "model_card.json", A1 / "model_card.json", V1 / "model_card.json"):
        assert b"\r" not in p.read_bytes(), p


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
    """The v1 exporter writes to staging by default, never to the shipped model files or golden_v1.csv."""
    from training import export_lut

    shipped, golden = MODELS.resolve(), (ROOT / "tests" / "data" / "golden_v1.csv").resolve()
    assert export_lut.MODELS.resolve() != shipped and shipped not in export_lut.MODELS.resolve().parents
    assert export_lut.GOLDEN.resolve() != golden
    assert export_lut.MODELS.name == "v1_export"
    with pytest.raises(SystemExit):  # explicit flags exist (argparse), --help exits
        export_lut.main(["--help"])
