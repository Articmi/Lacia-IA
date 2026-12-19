"""Transformer decoder-only (pre-LayerNorm) con forward y backward manuales."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

from lacia.brain.activations import gelu, gelu_grad
from lacia.brain.attention import MultiHeadAttention
from lacia.brain.embeddings import Embedding
from lacia.brain.linear import Linear
from lacia.brain.module import Module
from lacia.brain.normalization import LayerNorm
from lacia.brain.positional_encoding import PositionalEncoding


@dataclass
class ModelConfig:
    vocab_size: int
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    d_ff: int = 256
    max_seq_len: int = 64
    dtype: str = "float32"

    def to_dict(self) -> dict:
        return asdict(self)

    def __post_init__(self) -> None:
        if self.vocab_size < 1:
            raise ValueError("vocab_size debe ser positivo")
        if self.n_heads < 1:
            raise ValueError("n_heads debe ser positivo")
        if self.d_model < 1 or self.d_model % self.n_heads != 0:
            raise ValueError("d_model debe ser positivo y divisible por n_heads")
        if self.n_layers < 1:
            raise ValueError("n_layers debe ser positivo")
        if self.d_ff < 1:
            raise ValueError("d_ff debe ser positivo")
        if self.max_seq_len < 1:
            raise ValueError("max_seq_len debe ser positivo")
        np.dtype(self.dtype)


class FeedForward(Module):
    def __init__(self, rng, dim: int, d_ff: int, dtype, out_gain: float):
        super().__init__()
        self.fc1 = self.add_child("fc1", Linear(rng, dim, d_ff, dtype))
        self.fc2 = self.add_child("fc2", Linear(rng, d_ff, dim, dtype, gain=out_gain))
        self._a: np.ndarray | None = None

    def forward(self, x):
        self._a = self.fc1.forward(x)
        return self.fc2.forward(gelu(self._a))

    def backward(self, dy):
        return self.fc1.backward(self.fc2.backward(dy) * gelu_grad(self._a))


class TransformerBlock(Module):
    def __init__(self, rng, cfg: ModelConfig, dtype):
        super().__init__()
        out_gain = 1.0 / math.sqrt(2 * cfg.n_layers)  # estabiliza el residual en redes mas profundas
        self.ln1 = self.add_child("ln1", LayerNorm(cfg.d_model, dtype))
        self.attn = self.add_child("attn", MultiHeadAttention(rng, cfg.d_model, cfg.n_heads, dtype, out_gain))
        self.ln2 = self.add_child("ln2", LayerNorm(cfg.d_model, dtype))
        self.ff = self.add_child("ff", FeedForward(rng, cfg.d_model, cfg.d_ff, dtype, out_gain))

    def forward(self, x):
        x = x + self.attn.forward(self.ln1.forward(x))
        return x + self.ff.forward(self.ln2.forward(x))

    def backward(self, dx2):
        dx1 = dx2 + self.ln2.backward(self.ff.backward(dx2))
        return dx1 + self.ln1.backward(self.attn.backward(dx1))


DecoderBlock = TransformerBlock


class Transformer(Module):
    def __init__(self, rng, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        dtype = np.dtype(cfg.dtype)
        self.tok_emb = self.add_child("tok_emb", Embedding(rng, cfg.vocab_size, cfg.d_model, dtype))
        self.pos = PositionalEncoding(cfg.max_seq_len, cfg.d_model, dtype)
        self.blocks = [self.add_child(f"blocks.{i}", TransformerBlock(rng, cfg, dtype)) for i in range(cfg.n_layers)]
        self.ln_f = self.add_child("ln_f", LayerNorm(cfg.d_model, dtype))
        self.head = self.add_child("head", Linear(rng, cfg.d_model, cfg.vocab_size, dtype, std=0.02))

    def forward(self, ids: np.ndarray) -> np.ndarray:
        if ids.shape[1] > self.cfg.max_seq_len:
            raise ValueError(f"Secuencia ({ids.shape[1]}) mayor que max_seq_len ({self.cfg.max_seq_len})")
        x = self.pos.forward(self.tok_emb.forward(ids))
        for blk in self.blocks:
            x = blk.forward(x)
        return self.head.forward(self.ln_f.forward(x))

    def backward(self, dlogits: np.ndarray) -> None:
        dx = self.ln_f.backward(self.head.backward(dlogits))
        for blk in reversed(self.blocks):
            dx = blk.backward(dx)
        self.tok_emb.backward(self.pos.backward(dx))
