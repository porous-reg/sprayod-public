import pytest


@pytest.fixture(scope="session")
def limits(domain):
    return domain.limits()
