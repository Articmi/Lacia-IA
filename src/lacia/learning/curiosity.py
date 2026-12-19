"""Motor de curiosidad: elige que preguntar. Determinista (el modelo neuronal aun no genera preguntas)."""
from __future__ import annotations

import random
from pathlib import Path

from lacia.core.config import load_json


class CuriosityEngine:
    def __init__(self, config_path: Path, rng: random.Random):
        data = load_json(config_path)
        self.bank: list[dict] = data["questions"]
        self.followups: list[str] = data["followups"]
        self.rng = rng

    def unseen(self, seen: set[str]) -> list[dict]:
        return [q for q in self.bank if q["id"] not in seen]

    def pick(self, seen: set[str]) -> dict | None:
        left = self.unseen(seen)
        return self.rng.choice(left) if left else None

    def followup(self) -> str:
        return self.rng.choice(self.followups)
