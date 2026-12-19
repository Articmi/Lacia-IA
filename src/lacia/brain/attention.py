"""Multi-Head Self-Attention causal con retropropagacion manual."""
from __future__ import annotations

import math

import numpy as np

from lacia.brain.activations import softmax
from lacia.brain.linear import Linear
from lacia.brain.module import Module


def causal_mask(seq_len: int) -> np.ndarray:
    """Devuelve una mascara causal booleana (True bloquea la posicion futura)."""
    if seq_len < 1:
        raise ValueError("seq_len debe ser positivo")
    return np.triu(np.ones((seq_len, seq_len), dtype=bool), k=1)


def scaled_dot_product_attention(q: np.ndarray, k: np.ndarray, v: np.ndarray, causal: bool = True) -> np.ndarray:
    """Atencion escalada sin parametros, util para pruebas y operaciones aisladas."""
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("q, k y v deben tener forma (B, H, T, Dh)")
    if q.shape != k.shape or q.shape != v.shape:
        raise ValueError("q, k y v deben tener formas compatibles")
    scale = 1.0 / math.sqrt(q.shape[-1])
    scores = (q @ k.transpose(0, 1, 3, 2)) * scale
    if causal:
        scores = np.where(causal_mask(q.shape[2]), -1e9, scores)
    return softmax(scores, axis=-1) @ v


class MultiHeadAttention(Module):
    def __init__(self, rng, dim: int, n_heads: int, dtype, out_gain: float = 1.0):
        super().__init__()
        if dim % n_heads:
            raise ValueError("d_model debe ser divisible por n_heads")
        self.h, self.dh = n_heads, dim // n_heads
        self.scale = 1.0 / math.sqrt(self.dh)
        self.q = self.add_child("q", Linear(rng, dim, dim, dtype))
        self.k = self.add_child("k", Linear(rng, dim, dim, dtype))
        self.v = self.add_child("v", Linear(rng, dim, dim, dtype))
        self.o = self.add_child("o", Linear(rng, dim, dim, dtype, gain=out_gain))
        self._masks: dict[int, np.ndarray] = {}
        self._cache: tuple | None = None

    def _split(self, x):  # (B,T,D) -> (B,H,T,dh)
        B, T, _ = x.shape
        return x.reshape(B, T, self.h, self.dh).transpose(0, 2, 1, 3)

    @staticmethod
    def _merge(x):  # (B,H,T,dh) -> (B,T,D)
        B, H, T, dh = x.shape
        return x.transpose(0, 2, 1, 3).reshape(B, T, H * dh)

    def _mask(self, T: int) -> np.ndarray:
        if T not in self._masks:
            self._masks[T] = np.triu(np.ones((T, T), dtype=bool), k=1)
        return self._masks[T]

    def forward(self, x: np.ndarray) -> np.ndarray:
        q, k, v = (self._split(l.forward(x)) for l in (self.q, self.k, self.v))
        scores = (q @ k.transpose(0, 1, 3, 2)) * self.scale
        scores = np.where(self._mask(x.shape[1]), -1e9, scores)  # mascara causal
        p = softmax(scores, axis=-1)
        self._cache = (q, k, v, p)
        return self.o.forward(self._merge(p @ v))

    def backward(self, dout: np.ndarray) -> np.ndarray:
        q, k, v, p = self._cache
        dctx = self._split(self.o.backward(dout))
        dp = dctx @ v.transpose(0, 1, 3, 2)
        dv = p.transpose(0, 1, 3, 2) @ dctx
        ds = p * (dp - (dp * p).sum(axis=-1, keepdims=True)) * self.scale  # las posiciones enmascaradas tienen p=0
        dq = ds @ k
        dk = ds.transpose(0, 1, 3, 2) @ q
        return (
            self.q.backward(self._merge(dq))
            + self.k.backward(self._merge(dk))
            + self.v.backward(self._merge(dv))
        )
