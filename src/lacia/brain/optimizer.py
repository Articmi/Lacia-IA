"""AdamW (regularizacion desacoplada) y planificador de tasa de aprendizaje."""
from __future__ import annotations

import math

import numpy as np


class AdamW:
    def __init__(self, named_params, lr: float = 3e-3, betas=(0.9, 0.999), eps: float = 1e-8, weight_decay: float = 0.01):
        self.named = list(named_params)
        self.lr, self.b1, self.b2, self.eps, self.wd = lr, betas[0], betas[1], eps, weight_decay
        self.m = {n: np.zeros_like(p) for n, p, _ in self.named}
        self.v = {n: np.zeros_like(p) for n, p, _ in self.named}
        self.t = 0

    def step(self, lr: float | None = None) -> None:
        lr = self.lr if lr is None else lr
        self.t += 1
        c1 = 1.0 - self.b1**self.t
        c2 = 1.0 - self.b2**self.t
        for name, p, g in self.named:
            m, v = self.m[name], self.v[name]
            m *= self.b1
            m += (1.0 - self.b1) * g
            v *= self.b2
            v += (1.0 - self.b2) * g * g
            if self.wd and p.ndim >= 2:  # sin decaimiento en sesgos ni LayerNorm
                p -= lr * self.wd * p
            p -= lr * (m / c1) / (np.sqrt(v / c2) + self.eps)

    def state_arrays(self) -> dict[str, np.ndarray]:
        out = {f"m/{n}": a for n, a in self.m.items()}
        out.update({f"v/{n}": a for n, a in self.v.items()})
        return out

    def load_state(self, arrays, t: int) -> None:
        for n in self.m:
            self.m[n][...] = arrays[f"m/{n}"]
            self.v[n][...] = arrays[f"v/{n}"]
        self.t = int(t)


def lr_schedule(step: int, max_lr: float, min_lr: float, warmup: int, total: int) -> float:
    """Calentamiento lineal y despues decaimiento coseno."""
    if step <= warmup:
        return max_lr * step / max(1, warmup)
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))
