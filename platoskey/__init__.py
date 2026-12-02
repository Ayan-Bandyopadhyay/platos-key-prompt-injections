"""Portable prompt-injection probes via Plato's Key (Generalized Procrustes alignment)."""

from .procrustes import ProcrustesMap, SpokeKey, fit_procrustes, fit_platonic_hub
from .hub import PlatonicHub

__all__ = [
    "ProcrustesMap",
    "SpokeKey",
    "fit_procrustes",
    "fit_platonic_hub",
    "PlatonicHub",
]
