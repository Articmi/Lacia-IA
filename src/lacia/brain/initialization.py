"""Inicializacion aleatoria de pesos (generador reproducible por semilla)."""
from __future__ import annotations

import math

import numpy as np


def xavier_normal(rng, n_in: int, n_out: int, dtype, gain: float = 1.0) -> np.ndarray:
    std = gain * math.sqrt(2.0 / (n_in + n_out))
    return (rng.standard_normal((n_in, n_out)) * std).astype(dtype)


def normal(rng, shape, std: float, dtype) -> np.ndarray:
    return (rng.standard_normal(shape) * std).astype(dtype)


def zeros(shape, dtype) -> np.ndarray:
    return np.zeros(shape, dtype=dtype)


def ones(shape, dtype) -> np.ndarray:
    return np.ones(shape, dtype=dtype)
