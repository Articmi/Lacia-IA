from __future__ import annotations

import numpy as np

from lacia.brain import initialization as init
from lacia.brain.module import Module


class Linear(Module):
    """y = x @ w + b, con x de forma (..., n_in)."""

    def __init__(self, rng, n_in: int, n_out: int, dtype, gain: float = 1.0, std: float | None = None):
        super().__init__()
        w = init.normal(rng, (n_in, n_out), std, dtype) if std is not None else init.xavier_normal(rng, n_in, n_out, dtype, gain)
        self.add_param("w", w)
        self.add_param("b", init.zeros(n_out, dtype))
        self._x: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._x = x
        return x @ self.params["w"] + self.params["b"]

    def backward(self, dy: np.ndarray) -> np.ndarray:
        x2 = self._x.reshape(-1, self._x.shape[-1])
        dy2 = dy.reshape(-1, dy.shape[-1])
        self.grads["w"][...] = x2.T @ dy2
        self.grads["b"][...] = dy2.sum(axis=0)
        return dy @ self.params["w"].T
