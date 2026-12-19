from __future__ import annotations

import numpy as np

from lacia.brain.activations import softmax
from lacia.brain.tokenizer import BOS, EOS, PAD, UNK


def generate(model, tokenizer, prompt: str, max_new: int = 200, temperature: float = 0.8,
             top_k: int | None = 20, top_p: float | None = None, seed: int | None = None,
             add_bos: bool = False) -> str:
    if max_new < 0:
        raise ValueError("max_new no puede ser negativo")
    if temperature < 0:
        raise ValueError("temperature no puede ser negativa")
    if top_k is not None and top_k < 1:
        raise ValueError("top_k debe ser positivo")
    if top_p is not None and not 0.0 < top_p <= 1.0:
        raise ValueError("top_p debe estar en (0, 1]")
    rng = np.random.default_rng(seed)
    ids = ([BOS] if add_bos else []) + tokenizer.encode(prompt)
    if not ids:
        ids = [BOS]
    max_len = model.cfg.max_seq_len
    new: list[int] = []
    for _ in range(max_new):
        ctx = np.array([ids[-max_len:]], dtype=np.int64)
        logits = model.forward(ctx)[0, -1].astype(np.float64)
        logits[[PAD, UNK, BOS]] = -1e30
        if temperature <= 0:
            nxt = int(np.argmax(logits))
        else:
            logits = logits / temperature
            if top_k:
                cut = np.sort(logits)[-min(top_k, logits.size)]
                logits = np.where(logits < cut, -1e30, logits)
            if top_p is not None:
                probs = softmax(logits)
                order = np.argsort(probs)[::-1]
                cumulative = np.cumsum(probs[order])
                keep = cumulative <= top_p
                keep_indices = order[keep]
                if keep_indices.size == 0:
                    keep_indices = order[:1]
                logits = np.where(np.isin(np.arange(logits.size), keep_indices), logits, -1e30)
            nxt = int(rng.choice(logits.size, p=softmax(logits)))
        if nxt == EOS:
            break
        ids.append(nxt)
        new.append(nxt)
    return prompt + tokenizer.decode(new)
