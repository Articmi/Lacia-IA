from __future__ import annotations

import numpy as np


class DataLoader:
    """Ventanas aleatorias (x, y desplazado un token). Determinista por (semilla, paso)."""

    def __init__(self, ids: np.ndarray, batch_size: int, seq_len: int, seed: int = 0):
        if len(ids) < seq_len + 2:
            raise ValueError(f"Corpus demasiado corto ({len(ids)} tokens) para seq_len={seq_len}")
        self.ids, self.batch_size, self.seq_len, self.seed = ids, batch_size, seq_len, seed

    def batch_for_step(self, step: int) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng([self.seed, step])
        starts = rng.integers(0, len(self.ids) - self.seq_len - 1, size=self.batch_size)
        x = np.stack([self.ids[s : s + self.seq_len] for s in starts])
        y = np.stack([self.ids[s + 1 : s + self.seq_len + 1] for s in starts])
        return x, y
