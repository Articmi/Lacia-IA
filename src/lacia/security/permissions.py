"""Permisos por modulo. Politica por defecto: denegar."""
from __future__ import annotations

from pathlib import Path

from lacia.core.config import load_json


class PermissionManager:
    def __init__(self, modules_path: Path):
        self.modules: dict[str, dict] = load_json(modules_path).get("modules", {})

    def is_enabled(self, module_id: str) -> bool:
        return bool(self.modules.get(module_id, {}).get("enabled", False))

    def check(self, module_id: str, permission: str) -> bool:
        m = self.modules.get(module_id)
        return bool(m and m.get("enabled") and permission in m.get("permissions", []))
