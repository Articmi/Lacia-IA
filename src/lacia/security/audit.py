"""Registro de auditoria append-only con cadena de hashes (detecta manipulaciones)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from lacia.core.config import utc_now_iso

_GENESIS = "0" * 64


class AuditLog:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._last_hash = self._read_last_hash()

    def _read_last_hash(self) -> str:
        if not self.path.exists():
            return _GENESIS
        last = _GENESIS
        with open(self.path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    last = json.loads(line)["hash"]
        return last

    @staticmethod
    def _digest(prev: str, body: dict) -> str:
        raw = prev + json.dumps(body, ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def record(self, actor: str, action: str, detail: str = "") -> None:
        body = {"ts": utc_now_iso(), "actor": actor, "action": action, "detail": detail}
        entry = {**body, "prev": self._last_hash, "hash": self._digest(self._last_hash, body)}
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        self._last_hash = entry["hash"]

    def verify(self) -> bool:
        prev = _GENESIS
        if not self.path.exists():
            return True
        with open(self.path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                e = json.loads(line)
                body = {k: e[k] for k in ("ts", "actor", "action", "detail")}
                if e["prev"] != prev or e["hash"] != self._digest(prev, body):
                    return False
                prev = e["hash"]
        return True
