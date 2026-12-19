"""Memoria a largo plazo (aprendido del usuario) y registro de dudas/preguntas."""
from __future__ import annotations

import json

from lacia.core.config import utc_now_iso
from lacia.core.intent import normalize
from lacia.memory.database import Database

_STOP = set("""que qué como cómo cual cuál cuales es son era fue de del la las el los un una unos unas en y o a al por para con sin
se me te mi tu su lo le les ti si no ni mas más muy ya hay ser esta este esto eso esa ese tiene tengo puedes puede podrias
podrías quiero dime dices entre sobre hacer""".split())


def content_tokens(text: str) -> set[str]:
    return {w for w in normalize(text).split() if len(w) > 2 and w not in _STOP}


def similarity(a: str, b: str) -> float:
    ta, tb = content_tokens(a), content_tokens(b)
    return len(ta & tb) / len(ta | tb) if ta and tb else 0.0


class MemoryManager:
    def __init__(self, db: Database):
        self.db = db

    # ---- recuerdos ----
    def add(self, kind: str, category: str, question: str | None, content: str, source: str = "usuario",
            confidence: float = 0.6, validation: str = "sin_verificar", tags: list[str] | None = None) -> int:
        now = utc_now_iso()
        with self.db.tx() as c:
            cur = c.execute(
                "INSERT INTO memories(kind,category,question,content,source,confidence,validation,tags,created_at,updated_at)"
                " VALUES (?,?,?,?,?,?,?,?,?,?)",
                (kind, category, question, content, source, confidence, validation,
                 json.dumps(tags or [], ensure_ascii=False), now, now))
            return int(cur.lastrowid)

    def get(self, mem_id: int) -> dict | None:
        with self.db.tx() as c:
            row = c.execute("SELECT * FROM memories WHERE id=?", (mem_id,)).fetchone()
        return dict(row) if row else None

    def list(self, limit: int = 10) -> list[dict]:
        with self.db.tx() as c:
            return [dict(r) for r in c.execute("SELECT * FROM memories ORDER BY id DESC LIMIT ?", (limit,))]

    def count(self) -> int:
        with self.db.tx() as c:
            return int(c.execute("SELECT COUNT(*) FROM memories").fetchone()[0])

    def delete(self, mem_id: int) -> bool:
        with self.db.tx() as c:
            return c.execute("DELETE FROM memories WHERE id=?", (mem_id,)).rowcount > 0

    def update_content(self, mem_id: int, content: str) -> bool:
        with self.db.tx() as c:
            return c.execute("UPDATE memories SET content=?, updated_at=? WHERE id=?",
                             (content, utc_now_iso(), mem_id)).rowcount > 0

    def find_taught(self, text: str, threshold: float = 0.5) -> tuple[dict, float] | None:
        """Busca entre lo ensenado la pregunta mas parecida (solapamiento de palabras; no es razonamiento)."""
        best, best_score = None, 0.0
        with self.db.tx() as c:
            rows = [dict(r) for r in c.execute("SELECT * FROM memories WHERE question IS NOT NULL")]
        for r in rows:
            s = similarity(text, r["question"])
            if s > best_score:
                best, best_score = r, s
        return (best, best_score) if best and best_score >= threshold else None

    # ---- dudas ----
    def add_doubt(self, text: str) -> int | None:
        norm = normalize(text)
        if not norm:
            return None
        with self.db.tx() as c:
            try:
                return int(c.execute("INSERT INTO doubts(text,norm,created_at) VALUES (?,?,?)",
                                     (text.strip(), norm, utc_now_iso())).lastrowid)
            except Exception:  # ya existia
                return None

    def pending_doubts(self, limit: int = 20) -> list[dict]:
        with self.db.tx() as c:
            return [dict(r) for r in c.execute(
                "SELECT * FROM doubts WHERE status='pending' ORDER BY id LIMIT ?", (limit,))]

    def resolve_doubt(self, doubt_id: int, status: str) -> None:
        with self.db.tx() as c:
            c.execute("UPDATE doubts SET status=?, resolved_at=? WHERE id=?", (status, utc_now_iso(), doubt_id))

    def clear_doubts(self) -> int:
        with self.db.tx() as c:
            return c.execute("DELETE FROM doubts WHERE status='pending'").rowcount

    # ---- preguntas ya formuladas ----
    def question_status(self, qid: str) -> str | None:
        with self.db.tx() as c:
            row = c.execute("SELECT status FROM question_log WHERE qid=?", (qid,)).fetchone()
        return row[0] if row else None

    def log_question(self, qid: str, status: str) -> None:
        with self.db.tx() as c:
            c.execute("INSERT OR REPLACE INTO question_log(qid,status,ts) VALUES (?,?,?)", (qid, status, utc_now_iso()))
