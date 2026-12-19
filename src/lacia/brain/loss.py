from __future__ import annotations

import numpy as np


def _log_softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))


def cross_entropy_loss(logits: np.ndarray, targets: np.ndarray) -> float:
    z = logits.reshape(-1, logits.shape[-1])
    t = targets.reshape(-1)
    return float(-_log_softmax(z)[np.arange(t.size), t].mean())


def cross_entropy(logits: np.ndarray, targets: np.ndarray) -> tuple[float, np.ndarray]:
    """Perdida media y gradiente respecto a los logits: (softmax - one_hot) / N."""
    shape = logits.shape
    z = logits.reshape(-1, shape[-1])
    t = targets.reshape(-1)
    n = t.size
    logp = _log_softmax(z)
    loss = float(-logp[np.arange(n), t].mean())
    d = np.exp(logp)
    d[np.arange(n), t] -= 1.0
    return loss, (d / n).reshape(shape)


def masked_cross_entropy(logits: np.ndarray, targets: np.ndarray,
                         mask: np.ndarray) -> tuple[float, np.ndarray]:
    """Cross entropy media solo donde mask es verdadero."""
    if logits.shape[:-1] != targets.shape or targets.shape != mask.shape:
        raise ValueError("logits, targets y mask tienen formas incompatibles")
    z = logits.reshape(-1, logits.shape[-1])
    t = targets.reshape(-1)
    weights = mask.reshape(-1).astype(logits.dtype, copy=False)
    count = float(weights.sum())
    if count <= 0:
        raise ValueError("mask debe seleccionar al menos un token")
    logp = _log_softmax(z)
    loss = float(-(logp[np.arange(t.size), t] * weights).sum() / count)
    d = np.exp(logp)
    d[np.arange(t.size), t] -= 1.0
    d *= weights[:, None] / count
    return loss, d.reshape(logits.shape)
