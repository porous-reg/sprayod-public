import json
from importlib import resources

import pytest

from sprayod.domain import Domain


@pytest.fixture(scope="session")
def card():
    text = resources.files("sprayod.models").joinpath("model_card.json").read_text(encoding="utf-8")
    return json.loads(text)


@pytest.fixture(scope="session")
def domain(card):
    return Domain.from_card(card)


@pytest.fixture(scope="session")
def lut():
    from sprayod.lut import Lut

    return Lut.load(resources.files("sprayod.models").joinpath("lut.npz"))


@pytest.fixture(scope="session")
def raw():
    import numpy as np

    with resources.as_file(resources.files("sprayod.models").joinpath("lut.npz")) as p:
        with np.load(p) as z:
            return {k: z[k] for k in z.files}


@pytest.fixture(scope="session")
def corrector():
    from sprayod.engine import Corrector

    return Corrector()
