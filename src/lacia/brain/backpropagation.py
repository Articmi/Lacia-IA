"""Utilidades de gradientes: recorte global y verificacion por diferencias finitas."""
from __future__ import annotations

import numpy as np

from lacia.brain.loss import cross_entropy, cross_entropy_loss


def clip_grad_norm(named_params, max_norm: float) -> float:
    named = list(named_params)
    total = float(np.sqrt(sum(float((g.astype(np.float64) ** 2).sum()) for _, _, g in named)))
    if max_norm and total > max_norm:
        scale = max_norm / (total + 1e-12)
        for _, _, g in named:
            g *= scale
    return total


def gradient_check(model, ids, targets, samples_per_tensor: int = 6, eps: float = 1e-5, seed: int = 0) -> dict:
    """Compara el gradiente analitico con diferencias finitas centrales (usar modelo float64)."""
    rng = np.random.default_rng(seed)
    loss, d = cross_entropy(model.forward(ids), targets)
    model.backward(d)
    report: dict[str, float] = {}
    for name, p, g in model.named_parameters():
        worst = 0.0
        for idx in rng.choice(p.size, size=min(samples_per_tensor, p.size), replace=False):
            analytic = float(g.flat[idx])
            orig = p.flat[idx]
            p.flat[idx] = orig + eps
            lp = cross_entropy_loss(model.forward(ids), targets)
            p.flat[idx] = orig - eps
            lm = cross_entropy_loss(model.forward(ids), targets)
            p.flat[idx] = orig
            numeric = (lp - lm) / (2 * eps)
            # piso 1e-5: el gradiente del sesgo de k es exactamente 0 (la softmax es invariante a una constante por fila)
            rel = abs(analytic - numeric) / max(abs(analytic) + abs(numeric), 1e-5)
            worst = max(worst, rel)
        report[name] = worst
    return report
