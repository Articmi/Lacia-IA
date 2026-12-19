"""Identidad persistente, independiente de los pesos neuronales."""
from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from lacia.core.config import load_json, save_json, utc_now_iso


def human_duration(td: timedelta) -> str:
    secs = int(td.total_seconds())
    if secs < 60:
        return "menos de un minuto"
    days, rem = divmod(secs, 86400)
    hours, rem = divmod(rem, 3600)
    minutes = rem // 60
    parts = []
    if days:
        parts.append(f"{days} dia{'s' if days != 1 else ''}")
    if hours:
        parts.append(f"{hours} hora{'s' if hours != 1 else ''}")
    if minutes and not days:
        parts.append(f"{minutes} minuto{'s' if minutes != 1 else ''}")
    return ", ".join(parts)


class IdentityManager:
    def __init__(self, config_dir: Path):
        self.path = Path(config_dir) / "identity.json"
        self.data = load_json(self.path)
        self._session_start = time.monotonic()
        self.first_run = self._register_first_activation()

    def _register_first_activation(self) -> bool:
        if self.data.get("first_activation"):
            return False
        now = utc_now_iso()
        self.data["first_activation"] = now
        self.data.setdefault("created_at", None)
        if not self.data["created_at"]:
            self.data["created_at"] = now
        save_json(self.path, self.data)
        return True

    def get(self, key: str, default=None):
        return self.data.get(key, default)

    @staticmethod
    def format_ts(iso: str | None) -> str:
        if not iso:
            return "sin registrar"
        return datetime.fromisoformat(iso).strftime("%Y-%m-%d %H:%M UTC")

    def time_since_activation(self) -> timedelta:
        first = datetime.fromisoformat(self.data["first_activation"])
        return datetime.now(timezone.utc) - first

    def session_uptime(self) -> timedelta:
        return timedelta(seconds=time.monotonic() - self._session_start)
