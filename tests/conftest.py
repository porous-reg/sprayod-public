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
