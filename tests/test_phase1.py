import json
import random
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lacia.core.intent import classify  # noqa: E402
from lacia.core.orchestrator import Orchestrator  # noqa: E402
from lacia.perception.hardware import detect_hardware  # noqa: E402
from lacia.perception.resource_manager import select_profile  # noqa: E402
from lacia.security.audit import AuditLog  # noqa: E402


class TempRoot(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        shutil.copytree(ROOT / "config", self.tmp / "config")
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        # Los tests no deben depender del estado real del proyecto: se parte de una instalacion limpia.
        cfg = self.tmp / "config"
        ident = json.loads((cfg / "identity.json").read_text(encoding="utf-8"))
        ident["first_activation"] = ident["created_at"] = None
        (cfg / "identity.json").write_text(json.dumps(ident), encoding="utf-8")
        (cfg / "creator.json").write_text(json.dumps({"name": None}), encoding="utf-8")
        pers = json.loads((cfg / "personality.json").read_text(encoding="utf-8"))
        pers["history"] = []
        (cfg / "personality.json").write_text(json.dumps(pers), encoding="utf-8")

    def lacia(self):
        return Orchestrator(self.tmp, rng=random.Random(1))


class TestHardware(unittest.TestCase):
    def test_detect(self):
        hw = detect_hardware()
        self.assertGreaterEqual(hw.logical_cpus, 1)
        self.assertTrue(hw.python_version)

    def test_profiles(self):
        self.assertEqual(select_profile(7900, 4).name, "ligero")      # equipo de 8 GB
        self.assertEqual(select_profile(16000, 8).name, "equilibrado")
        self.assertEqual(select_profile(32000, 8).name, "avanzado")
        self.assertEqual(select_profile(None, 4).name, "ligero")
        self.assertTrue(select_profile(2000, 2).below_minimum)
        self.assertEqual(select_profile(32000, 8, "ligero").name, "ligero")


class TestIntent(unittest.TestCase):
    def test_questions(self):
        cases = {
            "¿Cómo te llamas?": "name",
            "¿Cuántos años tienes?": "age",
            "¿Quién te creó?": "creator",
            "¿Qué eres?": "who",
            "¿Cuál es tu función?": "function",
            "¿Cuándo fue tu primera activación?": "first_activation",
            "¿Dónde estás ejecutándote?": "where",
            "¿Qué hardware estás utilizando?": "hardware",
            "¿Qué funcionalidades te faltan?": "missing",
            "¿Qué capacidades tienes?": "capabilities",
            "¿Cuál es tu versión actual?": "version",
            "¿Cuánto has aprendido?": "learned",
            "Hola": "greeting",
            "receta de paella": "unknown",
        }
        for text, expected in cases.items():
            self.assertEqual(classify(text), expected, text)


class TestIdentityAndCreator(TempRoot):
    def test_first_activation_persists(self):
        a = self.lacia()
        self.assertTrue(a.identity.first_run)
        first = a.identity.get("first_activation")
        b = self.lacia()
        self.assertFalse(b.identity.first_run)
        self.assertEqual(b.identity.get("first_activation"), first)

    def test_creator_not_invented(self):
        a = self.lacia()
        self.assertIn("no tengo registrado", a.handle("¿Quién te creó?").text)
        a.handle("/creator set Ada")
        self.assertIn("Ada", self.lacia().handle("¿Quién te creó?").text)

    def test_identity_answers(self):
        a = self.lacia()
        self.assertIn("LACIA", a.handle("¿Cómo te llamas?").text)
        self.assertIn("20", a.handle("¿Cuántos años tienes?").text)


class TestPersonality(TempRoot):
    def test_revertible(self):
        p = self.lacia().personality
        old = p.get("curiosidad")
        p.set("curiosidad", 0.2, "prueba")
        self.assertEqual(p.get("curiosidad"), 0.2)
        p.revert_last()
        self.assertEqual(p.get("curiosidad"), old)
        with self.assertRaises(ValueError):
            p.set("curiosidad", 2.0)
        with self.assertRaises(KeyError):
            p.set("inexistente", 0.5)


class TestAuditAndCommands(TempRoot):
    def test_audit_chain_detects_tampering(self):
        log = AuditLog(self.tmp / "logs" / "t.jsonl")
        log.record("a", "x"); log.record("a", "y")
        self.assertTrue(log.verify())
        lines = (self.tmp / "logs" / "t.jsonl").read_text(encoding="utf-8").splitlines()
        e = json.loads(lines[0]); e["detail"] = "alterado"
        lines[0] = json.dumps(e)
        (self.tmp / "logs" / "t.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
        self.assertFalse(AuditLog(self.tmp / "logs" / "t.jsonl").verify())

    def test_commands(self):
        a = self.lacia()
        for cmd in ["/help", "/about", "/identity", "/creator", "/system", "/brain",
                    "/training", "/memory", "/modules", "/status"]:
            self.assertTrue(a.handle(cmd).text, cmd)
        self.assertTrue(a.handle("/exit").exit)
        self.assertIn("desconocido", a.handle("/nada").text)
        self.assertIn("duda", a.handle("explícame la relatividad").text)

    def test_environment_saved(self):
        self.lacia()
        env = json.loads((self.tmp / "config" / "environment.json").read_text(encoding="utf-8"))
        self.assertIn("hardware", env)


if __name__ == "__main__":
    unittest.main()
