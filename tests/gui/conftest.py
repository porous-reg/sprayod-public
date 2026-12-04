import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")  # before any Qt import

import numpy as np
import pytest

# PLVF [mm] that gives tau 0.2-3 at d = 7 um (PLVF ~ tau * 2d / (3 Q), Q ~ 1.985)
_PLVF_LO, _PLVF_HI = 0.0005, 0.007


@pytest.fixture(scope="session")
def limits(domain):
    return domain.limits()


def _plvf_npz(path, shape):
    n = int(np.prod(shape))
    arr = np.linspace(_PLVF_LO, _PLVF_HI, n, dtype=np.float32).reshape(shape)
    np.savez(path, plvf=arr)
    return path


@pytest.fixture
def plvf_file(tmp_path):
    return _plvf_npz(tmp_path / "plvf.npz", (2, 8, 8))


@pytest.fixture
def plvf_40_frames(tmp_path):
    return _plvf_npz(tmp_path / "plvf40.npz", (40, 16, 16))
