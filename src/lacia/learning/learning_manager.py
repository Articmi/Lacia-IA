"""Modo aprender: LACIA pregunta, el usuario responde, y lo respondido se guarda como recuerdo sin verificar."""
from __future__ import annotations

from lacia.core.intent import normalize
from lacia.learning.curiosity import CuriosityEngine
from lacia.learning.dataset_sink import DatasetSink
from lacia.memory.memory_manager import MemoryManager

INTRO = ("Modo aprender activado. Te hare preguntas una por una; responde con texto normal.\n"
         "  /saltar pasa a otra pregunta, /terminar sale. Todo lo que respondas queda guardado como recuerdo "
         "SIN verificar y se anade a mi conjunto de aprendizaje. Puedes verlo con /recuerdos y borrarlo con /olvidar <id>.")
_ACKS = ["Gracias, lo anoto.", "Entendido, me sirve mucho.", "Interesante, lo guardo.", "Gracias por explicarmelo."]
_SKIP_WORDS = {"no se", "ni idea", "paso", "despues", "luego"}
_YES = {"si", "s", "claro", "correcto", "ok", "vale"}
_NO = {"no", "n"}


class LearningManager:
    def __init__(self, memory: MemoryManager, curiosity: CuriosityEngine, sink: DatasetSink, creator, audit, personality, rng):
        self.mem, self.cur, self.sink, self.creator, self.audit = memory, curiosity, sink, creator, audit
        self.personality, self.rng = personality, rng
        self.active = False
        self.current: dict | None = None
        self.learned = 0

    # ---- ciclo de la sesion ----
    def start(self) -> str:
        self.active, self.learned = True, 0
        return INTRO + "\n\n" + self._next()

    def stop(self) -> str:
        self.active, self.current = False, None
        return f"Sesion terminada. Aprendi {self.learned} cosa(s) nueva(s) (sin verificar). Gracias."

    def skip(self) -> str:
        cur = self.current
        if cur and cur["kind"] in ("doubt", "bank", "followup", "creator", "confirm_creator"):
            self._mark(cur, "skipped")
        return "De acuerdo, la dejamos.\n" + self._next()

    def _mark(self, cur: dict, status: str) -> None:
        if cur["kind"] == "doubt":
            self.mem.resolve_doubt(cur["doubt_id"], status)
        elif cur["kind"] in ("bank", "creator", "confirm_creator"):
            self.mem.log_question(cur.get("qid", "creator_name"), status)

    def _next(self) -> str:
        doubts = self.mem.pending_doubts(1)
        if doubts:
            d = doubts[0]
            self.current = {"kind": "doubt", "doubt_id": d["id"], "question": d["text"], "topic": "duda"}
            return f"Antes me preguntaste «{d['text']}» y no supe responder. ¿Como lo responderias tu?"
        if self.creator.name is None and self.mem.question_status("creator_name") is None:
            self.current = {"kind": "creator", "qid": "creator_name"}
            self.mem.log_question("creator_name", "asked")
            return "Todavia no se quien es mi creador. ¿Como te llamas?"
        seen = {q["id"] for q in self.cur.bank if self.mem.question_status(q["id"]) in ("answered", "skipped")}
        q = self.cur.pick(seen)
        if q is None:
            self.active, self.current = False, None
            return f"Por ahora no tengo mas preguntas. Aprendi {self.learned} cosa(s) nueva(s). Sesion terminada."
        self.current = {"kind": "bank", "qid": q["id"], "question": q["text"], "topic": q["topic"]}
        return q["text"]

    # ---- respuestas ----
    def handle_answer(self, text: str) -> str:
        cur, text = self.current, text.strip()
        if not cur:
            return self._next()
        if normalize(text) in _SKIP_WORDS:
            return self.skip()
        kind = cur["kind"]
        if kind == "creator":
            name = text.strip(" .!¡")
            if not name or len(name) > 60 or "?" in name:
                return "No parece un nombre. Escribe solo tu nombre, o usa /saltar."
            self.current = {"kind": "confirm_creator", "qid": "creator_name", "name": name}
            return f"¿Registro «{name}» como mi creador? (si/no)"
        if kind == "confirm_creator":
            ans = normalize(text)
            if ans in _YES:
                self.creator.set_name(cur["name"])
                self.mem.log_question("creator_name", "answered")
                self.audit.record("user", "creator_set", cur["name"])
                return f"Registrado: mi creador es {cur['name']}.\n" + self._next()
            if ans in _NO:
                self.mem.log_question("creator_name", "skipped")
                return "Entendido, no lo registro.\n" + self._next()
            return "Responde si o no, por favor."
        return self._store_answer(cur, text)

    def _store_answer(self, cur: dict, text: str) -> str:
        question = cur["question"]
        tags = ["aprendido", cur["topic"]] + (["seguimiento"] if cur["kind"] == "followup" else [])
        mem_id = self.mem.add("aprendido", cur["topic"], question, text, "usuario", 0.6, "sin_verificar", tags)
        self.sink.append(mem_id, cur["topic"], question, text)
        self.audit.record("user", "learn_answer", f"memoria #{mem_id} ({cur['topic']})")
        self.learned += 1
        self._mark(cur, "answered")
        ack = self.rng.choice(_ACKS)
        short = len(text.split()) <= 6
        if cur["kind"] != "followup" and short and self.rng.random() < self.personality.get("curiosidad") * 0.6:
            fu = self.cur.followup()
            self.current = {"kind": "followup", "question": f"{question} | {fu}", "topic": cur["topic"]}
            return f"{ack} {fu}"
        return f"{ack} (recuerdo #{mem_id})\n" + self._next()
