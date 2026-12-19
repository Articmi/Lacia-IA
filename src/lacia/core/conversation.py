"""Gestion de turnos y carga opcional del cerebro neuronal para conversacion."""
from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass
from pathlib import Path

from lacia.brain.neural_engine import ModelConfig, NeuralEngine
from lacia.brain.tokenizer import load_tokenizer
from lacia.trainer.checkpoint import load_checkpoint


@dataclass
class Turn:
    user: str
    assistant: str


class ConversationManager:
    def __init__(self, root: Path, config: dict):
        self.root = Path(root)
        self.config = config
        self.max_turns = max(1, int(config.get("max_turns", 4)))
        self.history: deque[Turn] = deque(maxlen=self.max_turns)
        self.engine: NeuralEngine | None = None
        self.status = "deshabilitado"
        if not bool(config.get("enabled", False)):
            return
        checkpoint = self.root / str(config["checkpoint"])
        try:
            meta_path = checkpoint.with_suffix(".json")
            data = json.loads(meta_path.read_text(encoding="utf-8"))
            tokenizer_path = checkpoint.parent / "tokenizer.json"
            tokenizer = load_tokenizer(tokenizer_path)
            engine = NeuralEngine(ModelConfig(**data["model"]), tokenizer)
            load_checkpoint(checkpoint, engine)
            self.engine = engine
            fallback = "activo" if bool(config.get("neural_fallback", False)) else "desactivado"
            self.status = f"conectado: paso {data['step']}, checkpoint {checkpoint.name}; respaldo {fallback}"
        except (OSError, KeyError, ValueError, json.JSONDecodeError):
            self.status = "no disponible"

    def clear(self) -> None:
        self.history.clear()

    def respond(self, text: str) -> str | None:
        if not bool(self.config.get("neural_fallback", False)):
            return None
        if self.engine is None:
            return None
        parts = []
        for turn in self.history:
            parts.append(f"Usuario: {turn.user}\nLACIA: {turn.assistant}")
        parts.append(f"Usuario: {text}\nLACIA: ")
        prompt = "\n".join(parts)
        answer = self.engine.generate(
            prompt,
            max_new=int(self.config.get("max_new", 80)),
            temperature=float(self.config.get("temperature", 0.7)),
            top_k=int(self.config.get("top_k", 30)),
            top_p=float(self.config.get("top_p", 0.9)),
            add_bos=True,
        )
        answer = answer[len(prompt):].strip()
        if "\nUsuario:" in answer:
            answer = answer.split("\nUsuario:", 1)[0].strip()
        if not answer:
            return None
        self.history.append(Turn(text, answer))
        return answer
