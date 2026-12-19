"""Personalidad configurable, con historial de cambios reversible.

Los 'estados' son parametros funcionales de comportamiento; no implican
conciencia ni sentimientos.
"""
from __future__ import annotations

from pathlib import Path

from lacia.core.config import load_json, save_json, utc_now_iso


class Personality:
    def __init__(self, config_dir: Path):
        self.path = Path(config_dir) / "personality.json"
        self.data = load_json(self.path)

    @property
    def parameters(self) -> dict[str, float]:
        return self.data["parameters"]

    @property
    def history(self) -> list[dict]:
        return self.data["history"]

    def get(self, name: str) -> float:
        return self.parameters[name]

    def set(self, name: str, value: float, reason: str = "") -> None:
        if name not in self.parameters:
            raise KeyError(f"Parametro desconocido: {name}")
        if not 0.0 <= value <= 1.0:
            raise ValueError("El valor debe estar entre 0.0 y 1.0")
        self.history.append(
            {"ts": utc_now_iso(), "parameter": name, "old": self.parameters[name], "new": value, "reason": reason}
        )
        self.parameters[name] = value
        save_json(self.path, self.data)

    def revert_last(self) -> dict | None:
        if not self.history:
            return None
        change = self.history.pop()
        self.parameters[change["parameter"]] = change["old"]
        save_json(self.path, self.data)
        return change
