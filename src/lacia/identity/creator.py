from __future__ import annotations

from pathlib import Path

from lacia.core.config import load_json, save_json


class CreatorInfo:
    def __init__(self, config_dir: Path):
        self.path = Path(config_dir) / "creator.json"
        self.data = load_json(self.path)

    @property
    def name(self) -> str | None:
        value = self.data.get("name")
        return value.strip() if isinstance(value, str) and value.strip() else None

    def set_name(self, name: str) -> None:
        name = name.strip()
        if not name:
            raise ValueError("El nombre del creador no puede estar vacio.")
        self.data["name"] = name
        self.data["note"] = "Registrado por el creador."
        save_json(self.path, self.data)
