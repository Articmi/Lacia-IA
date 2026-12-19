"""Evaluacion sobre datos no usados para entrenar."""
from __future__ import annotations

import math

import numpy as np

from lacia.brain.loss import cross_entropy_loss


def evaluate(model, ids: np.ndarray, batch_size: int, seq_len: int) -> dict:
    """Ventanas consecutivas sin solapar. Devuelve perdida (nats/token), perplejidad y acierto top-1."""
    T = min(seq_len, len(ids) - 1)
    n_win = (len(ids) - 1) // T
    total = correct = count = 0
    for i in range(0, n_win, batch_size):
        starts = np.arange(i, min(i + batch_size, n_win)) * T
        x = np.stack([ids[s : s + T] for s in starts])
        y = np.stack([ids[s + 1 : s + T + 1] for s in starts])
        logits = model.forward(x)
        total += cross_entropy_loss(logits, y) * y.size
        correct += int((logits.argmax(-1) == y).sum())
        count += y.size
    loss = total / count
    return {"loss": loss, "ppl": math.exp(min(loss, 50)), "acc": correct / count, "tokens": count}


def unigram_baseline(train_ids: np.ndarray, eval_ids: np.ndarray, vocab_size: int) -> float:
    """Perdida de un modelo trivial que solo conoce frecuencias de caracteres (referencia minima)."""
    counts = np.bincount(train_ids, minlength=vocab_size).astype(np.float64) + 1.0
    logp = np.log(counts / counts.sum())
    return float(-logp[eval_ids].mean())
