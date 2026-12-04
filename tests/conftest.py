import json
from importlib import resources
from pathlib import Path

import pytest

from sprayod.domain import Domain


@pytest.fixture(scope="session")
def card():
    text = resources.files("sprayod.models").joinpath("model_card.json").read_text(encoding="utf-8")
    return json.loads(text)


@pytest.fixture(scope="session")
def domain(card):
    return Domain.from_card(card)


V1_MODEL = Path(__file__).parent / "data" / "v1_model"  # v1 LUT (key true_od), kept for the Lut runtime tests


@pytest.fixture(scope="session")
def lut():
    from sprayod.lut import Lut

    return Lut.load(V1_MODEL / "lut.npz")


@pytest.fixture(scope="session")
def raw():
    import numpy as np

    with np.load(V1_MODEL / "lut.npz") as z:
        return {k: z[k] for k in z.files}


@pytest.fixture(scope="session")
def corrector():
    from sprayod.engine import Corrector

    return Corrector()
