"""Input adapters: turn user files into measured optical depth tau = -ln(I/I0)."""
from .formats import load_array
from .odmap import load_odmap
from .plvf import plvf_from_tau, tau_from_plvf
from .raw import od_from_raw

__all__ = ["load_array", "load_odmap", "od_from_raw", "tau_from_plvf", "plvf_from_tau"]
