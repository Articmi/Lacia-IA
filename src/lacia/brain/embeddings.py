from __future__ import annotations

import numpy as np

from lacia.brain import initialization as init
from lacia.brain.module import Module


class Embedding(Module):
    def __init__(self, rng, vocab_size: int, dim: int, dtype, std: float = 0.02):
        super().__init__()
        self.add_param("w", init.normal(rng, (vocab_size, dim), std, dtype))
        self._ids: np.ndarray | None = None

    def forward(self, ids: np.ndarray) -> np.ndarray:
        self._ids = ids
        return self.params["w"][ids]

    def backward(self, dy: np.ndarray) -> None:
        g = self.grads["w"]
        g[...] = 0.0
        np.add.at(g, self._ids.reshape(-1), dy.reshape(-1, dy.shape[-1]))
