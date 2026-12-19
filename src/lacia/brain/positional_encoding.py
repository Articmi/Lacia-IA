"""Codificacion posicional sinusoidal fija (sin parametros entrenables)."""
from __future__ import annotations

import numpy as np


def sinusoidal_table(max_len: int, dim: int, dtype) -> np.ndarray:
    if max_len < 1:
        raise ValueError("max_len debe ser positivo")
    if dim < 1:
        raise ValueError("dim debe ser positivo")
    pos = np.arange(max_len)[:, None].astype(np.float64)
    i = np.arange(0, dim, 2)[None, :].astype(np.float64)
    angle = pos / np.power(10000.0, i / dim)
    pe = np.zeros((max_len, dim))
    pe[:, 0::2] = np.sin(angle)
    pe[:, 1::2] = np.cos(angle[:, : dim // 2])
    return pe.astype(dtype)


class PositionalEncoding:
    def __init__(self, max_len: int, dim: int, dtype):
        self.table = sinusoidal_table(max_len, dim, dtype)

    def forward(self, x: np.ndarray) -> np.ndarray:
        return x + self.table[: x.shape[1]]

    def backward(self, dy: np.ndarray) -> np.ndarray:
        return dy
