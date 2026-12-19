"""LACIA NEURAL ENGINE: fachada que une tokenizador + Transformer."""
from __future__ import annotations

import numpy as np

from lacia.brain.inference import generate
from lacia.brain.tokenizer import Tokenizer
from lacia.brain.transformer import ModelConfig, Transformer

__all__ = ["ModelConfig", "NeuralEngine"]


class NeuralEngine:
    def __init__(self, config: ModelConfig, tokenizer: Tokenizer, seed: int = 0):
        if config.vocab_size != tokenizer.vocab_size:
            raise ValueError("vocab_size del modelo distinto al del tokenizador")
        self.config = config
        self.tokenizer = tokenizer
        self.model = Transformer(np.random.default_rng(seed), config)  # pesos aleatorios, sin preentrenar

    @property
    def n_parameters(self) -> int:
        return self.model.count_parameters()

    def generate(self, prompt: str, **kwargs) -> str:
        return generate(self.model, self.tokenizer, prompt, **kwargs)
