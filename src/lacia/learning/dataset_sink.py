"""Pares pregunta-respuesta del usuario en JSONL (futuro entrenamiento conversacional, Nivel B).

Cada linea lleva el id del recuerdo: si el usuario olvida o corrige un recuerdo, la linea se borra/actualiza tambien.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from lacia.core.config import utc_now_iso


class DatasetSink:
    def __init__(self, path: Path | str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _read(self) -> list[dict]:
        if not self.path.exists():
            return []
        with open(self.path, encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]

    def _write(self, rows: list[dict]) -> None:
        tmp = self.path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        os.replace(tmp, self.path)

    def append(self, mem_id: int, topic: str, question: str, answer: str) -> None:
        rec = {"id": mem_id, "ts": utc_now_iso(), "topic": topic, "pregunta": question, "respuesta": answer,
               "fuente": "usuario", "licencia": "aportado por el creador", "verificado": False}
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def remove(self, mem_id: int) -> bool:
        rows = self._read()
        kept = [r for r in rows if r["id"] != mem_id]
        if len(kept) == len(rows):
            return False
        self._write(kept)
        return True

    def update_answer(self, mem_id: int, answer: str) -> bool:
        rows = self._read()
        hit = False
        for r in rows:
            if r["id"] == mem_id:
                r["respuesta"], hit = answer, True
        if hit:
            self._write(rows)
        return hit
