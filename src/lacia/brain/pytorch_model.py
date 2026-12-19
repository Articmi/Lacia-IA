"""Modelo PyTorch compatible con el checkpoint de preentrenamiento de Colab."""
from __future__ import annotations

import torch
import torch.nn as nn
from torch.nn import functional as F


class Block(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = self.ln1(x)
        x = x + self.attn(
            h, h, h, attn_mask=mask, is_causal=True, need_weights=False
        )[0]
        return x + self.ff(self.ln2(x))


class LaciaGPT(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        block_size: int = 384,
        d_model: int = 384,
        n_heads: int = 6,
        n_layers: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.block_size = block_size
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(block_size, d_model)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [Block(d_model, n_heads, dropout) for _ in range(n_layers)]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.apply(self._init_weights)
        self.head.weight = self.tok_emb.weight

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        if idx.ndim != 2 or idx.shape[1] == 0:
            raise ValueError("idx debe tener forma (batch, secuencia no vacia)")
        _, length = idx.shape
        if length > self.block_size:
            raise ValueError(f"Secuencia mayor que block_size ({self.block_size})")
        positions = torch.arange(length, device=idx.device)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(positions))
        mask = nn.Transformer.generate_square_subsequent_mask(
            length, device=idx.device
        )
        for block in self.blocks:
            x = block(x, mask)
        return self.head(self.ln_f(x))

    @torch.inference_mode()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int = 80,
        temperature: float = 0.7,
        top_k: int = 40,
        eos_token_id: int | None = None,
        forbidden_token_ids: tuple[int, ...] = (),
    ) -> torch.Tensor:
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens no puede ser negativo")
        if temperature <= 0:
            raise ValueError("temperature debe ser mayor que cero")
        if top_k < 1:
            raise ValueError("top_k debe ser positivo")
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size :]
            logits = self(idx_cond)[:, -1, :] / temperature
            for token_id in forbidden_token_ids:
                logits[:, token_id] = -float("Inf")
            values, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < values[:, [-1]]] = -float("Inf")
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_token), dim=1)
            if eos_token_id is not None and bool((next_token == eos_token_id).all()):
                break
        return idx
