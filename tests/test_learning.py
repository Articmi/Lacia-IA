import json
import random
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lacia.core.orchestrator import Orchestrator  # noqa: E402
from lacia.memory.memory_manager import similarity  # noqa: E402


class Fixture(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        shutil.copytree(ROOT / "config", self.tmp / "config")
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        cfg = self.tmp / "config"
        (cfg / "creator.json").write_text(json.dumps({"name": "Alguien"}), encoding="utf-8")  # sin pregunta de creador
        pers = json.loads((cfg / "personality.json").read_text(encoding="utf-8"))
        pers["parameters"]["curiosidad"] = 0.0  # sin preguntas de seguimiento: flujo predecible
        pers["history"] = []
        (cfg / "personality.json").write_text(json.dumps(pers), encoding="utf-8")

    def lacia(self, seed=1):
        return Orchestrator(self.tmp, rng=random.Random(seed))

    @property
    def jsonl(self):
        p = self.tmp / "datasets" / "conversations" / "aprendizaje_usuario.jsonl"
        return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines()] if p.exists() else []


class TestSimilarity(unittest.TestCase):
    def test_overlap(self):
        self.assertGreaterEqual(similarity("¿Qué significa hogar?", "¿Qué significa para ti la palabra «hogar»?"), 0.5)
        self.assertLess(similarity("¿Cómo está el clima?", "¿Qué significa para ti la palabra «hogar»?"), 0.2)


class TestLearning(Fixture):
    def test_unknown_becomes_doubt_then_taught_then_recalled(self):
        a = self.lacia()
        r = a.handle("¿Qué es un volcán?")
        self.assertIn("duda", r.text)
        self.assertIn("volc", a.handle("/dudas").text)
        a.handle("/aprender")
        self.assertEqual(a.learning.current["kind"], "doubt")  # primero resuelve sus dudas
        out = a.handle("Una montaña por donde sale lava").text
        self.assertIn("#1", out)
        self.assertEqual(a.memory.count(), 1)
        self.assertEqual(self.jsonl[0]["respuesta"], "Una montaña por donde sale lava")
        a.handle("/terminar")
        self.assertIn("lava", self.lacia().handle("¿Qué es un volcán?").text)  # persiste entre reinicios

    def test_skip_stores_nothing_and_no_repeat(self):
        a = self.lacia()
        a.handle("/aprender")
        first = a.learning.current["qid"]
        a.handle("/saltar")
        self.assertEqual(a.memory.count(), 0)
        self.assertEqual(a.memory.question_status(first), "skipped")
        a.handle("no sé")
        self.assertEqual(a.memory.count(), 0)
        seen = {first}
        for _ in range(5):
            qid = a.learning.current["qid"]
            self.assertNotIn(qid, seen)
            seen.add(qid)
            a.handle("/saltar")

    def test_commands_work_inside_learning_and_plain_text_is_answer(self):
        a = self.lacia()
        a.handle("/aprender")
        self.assertIn("Version", a.handle("/status").text)
        self.assertEqual(a.memory.count(), 0)
        a.handle("una respuesta cualquiera")
        self.assertEqual(a.memory.count(), 1)
        self.assertTrue(a.handle("/exit").exit)

    def test_forget_and_correct_sync_dataset(self):
        a = self.lacia()
        a.handle("/aprender"); a.handle("respuesta uno")
        a.handle("respuesta dos")
        a.handle("/terminar")
        a.handle("/corregir 1 respuesta corregida")
        self.assertEqual(a.memory.get(1)["content"], "respuesta corregida")
        self.assertEqual([r["respuesta"] for r in self.jsonl], ["respuesta corregida", "respuesta dos"])
        self.assertIn("olvidado", a.handle("/olvidar 1").text)
        self.assertIsNone(a.memory.get(1))
        self.assertEqual([r["id"] for r in self.jsonl], [2])
        self.assertIn("No existe", a.handle("/olvidar 99").text)
        self.assertTrue(a.audit.verify())

    def test_followup_when_curious_and_short_answer(self):
        cfg = self.tmp / "config" / "personality.json"
        d = json.loads(cfg.read_text(encoding="utf-8")); d["parameters"]["curiosidad"] = 1.0
        cfg.write_text(json.dumps(d), encoding="utf-8")
        a = self.lacia(seed=3)
        a.handle("/aprender")
        saw = False
        for _ in range(8):
            a.handle("algo corto")
            if a.learning.current and a.learning.current["kind"] == "followup":
                saw = True
                break
        self.assertTrue(saw)
        a.handle("porque si lo pienso bien")
        self.assertTrue(any("seguimiento" in m["tags"] for m in a.memory.list(10)))

    def test_creator_question_needs_confirmation(self):
        (self.tmp / "config" / "creator.json").write_text(json.dumps({"name": None}), encoding="utf-8")
        a = self.lacia()
        out = a.handle("/aprender").text
        self.assertIn("¿Como te llamas?", out)
        self.assertIn("¿Registro", a.handle("Ada").text)
        self.assertIsNone(a.creator.name)  # aun no confirmado
        a.handle("si")
        self.assertEqual(self.lacia().creator.name, "Ada")

    def test_unrelated_question_not_matched(self):
        a = self.lacia()
        a.handle("¿Qué es un volcán?"); a.handle("/aprender"); a.handle("lava"); a.handle("/terminar")
        self.assertNotIn("lava", a.handle("¿Cómo funciona un avión?").text)


if __name__ == "__main__":
    unittest.main()
