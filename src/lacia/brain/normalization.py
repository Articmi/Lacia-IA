from __future__ import annotations

import numpy as np

from lacia.brain import initialization as init
from lacia.brain.module import Module


class LayerNorm(Module):
    def __init__(self, dim: int, dtype, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.add_param("g", init.ones(dim, dtype))
        self.add_param("b", init.zeros(dim, dtype))
        self._xhat: np.ndarray | None = None
        self._inv_std: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        mu = x.mean(axis=-1, keepdims=True)
        var = x.var(axis=-1, keepdims=True)
        self._inv_std = 1.0 / np.sqrt(var + self.eps)
        self._xhat = (x - mu) * self._inv_std
        return self.params["g"] * self._xhat + self.params["b"]

    def backward(self, dy: np.ndarray) -> np.ndarray:
        xhat = self._xhat
        axes = tuple(range(dy.ndim - 1))
        self.grads["g"][...] = (dy * xhat).sum(axis=axes)
        self.grads["b"][...] = dy.sum(axis=axes)
        dxhat = dy * self.params["g"]
        return self._inv_std * (
            dxhat - dxhat.mean(axis=-1, keepdims=True) - xhat * (dxhat * xhat).mean(axis=-1, keepdims=True)
        )
