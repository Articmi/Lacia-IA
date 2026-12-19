"""Orquestador: enruta cada entrada a comandos o a herramientas deterministas."""
from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

from lacia import __version__
from lacia.core.config import DEFAULT_ROOT, load_toml
from lacia.core.conversation import ConversationManager
from lacia.core.intent import classify
from lacia.identity.creator import CreatorInfo
from lacia.identity.identity_manager import IdentityManager, human_duration
from lacia.identity.personality import Personality
from lacia.perception.environment import EnvironmentPerception
from lacia.learning.curiosity import CuriosityEngine
from lacia.learning.dataset_sink import DatasetSink
from lacia.learning.learning_manager import LearningManager
from lacia.memory.database import Database
from lacia.memory.memory_manager import MemoryManager
from lacia.security.audit import AuditLog
from lacia.trainer.checkpoint import latest_checkpoint_meta
from lacia.security.permissions import PermissionManager


@dataclass
class Reply:
    text: str
    exit: bool = False


HELP = """Comandos disponibles:
  /help      Esta ayuda
  /about     Acerca de LACIA
  /identity  Mi identidad
  /creator   Mi creador (/creator set <nombre> para registrarlo)
  /system    Hardware y perfil de ejecucion
  /brain     Estado del cerebro neuronal
  /training  Estado del entrenamiento
  /memory    Estado de la memoria
  /chatclear Limpia el contexto del cerebro conversacional
  /aprender  Chat de aprendizaje: LACIA te hace preguntas (/saltar, /terminar)
  /dudas     Cosas que no supe responder (/dudas borrar)
  /recuerdos Lo que me has enseñado (con su id)
  /olvidar <id>  Borra un recuerdo     /corregir <id> <texto>  Lo corrige
  /modules   Modulos y permisos
  /status    Resumen general
  /exit      Salir"""


class Orchestrator:
    def __init__(self, root: Path | str | None = None, rng: random.Random | None = None):
        self.root = Path(root) if root else DEFAULT_ROOT
        cfg = self.root / "config"
        self.settings = load_toml(cfg / "lacia.toml")
        self.rng = rng or random.Random()
        self.identity = IdentityManager(cfg)
        self.creator = CreatorInfo(cfg)
        self.personality = Personality(cfg)
        self.permissions = PermissionManager(cfg / "modules.json")
        self.audit = AuditLog(self.root / self.settings["paths"]["logs"] / "audit.jsonl")
        self.env = EnvironmentPerception(self.root, self.settings["runtime"]["profile"])
        self.env.save()
        self.memory = MemoryManager(Database(self.root / self.settings["paths"]["data"] / "memory" / "lacia.db"))
        self.sink = DatasetSink(self.root / "datasets" / "conversations" / "aprendizaje_usuario.jsonl")
        self.learning = LearningManager(self.memory, CuriosityEngine(cfg / "curiosity.json", self.rng), self.sink,
                                        self.creator, self.audit, self.personality, self.rng)
        conversation_cfg = self.settings.get("conversation", {})
        self.conversation = ConversationManager(self.root, conversation_cfg)
        self.audit.record("system", "startup", f"version={__version__} profile={self.env.profile.name}")
        if self.identity.first_run:
            self.audit.record("system", "first_activation", self.identity.get("first_activation"))

    # ---------- entrada principal ----------
    def handle(self, text: str) -> Reply:
        text = text.strip()
        if not text:
            return Reply("")
        if text.startswith("/"):
            return self._command(text)
        if self.learning.active:
            return Reply(self.learning.handle_answer(text))
        return Reply(self._answer(classify(text), text))

    def introduction(self) -> str:
        i = self.identity
        extra = " Esta es mi primera activacion." if i.first_run else ""
        return (
            f"Hola. Soy {i.get('name')}, una {i.get('nature')}. "
            f"Mi version actual es {i.get('version')} ({i.get('stage')}).{extra}\n"
            "Escribe /help para ver los comandos."
        )

    # ---------- comandos ----------
    def _command(self, text: str) -> Reply:
        cmd, _, arg = text.partition(" ")
        cmd = cmd.lower()
        arg = arg.strip()
        handlers = {
            "/help": lambda: HELP,
            "/about": self._about,
            "/identity": self._identity,
            "/system": self.env.summary,
            "/brain": self._brain,
            "/training": self._training,
            "/memory": self._memory,
            "/chatclear": lambda: self._chatclear(),
            "/aprender": self.learning.start,
            "/terminar": lambda: self.learning.stop() if self.learning.active else "No estamos en modo aprender.",
            "/saltar": lambda: self.learning.skip() if self.learning.active else "No estamos en modo aprender.",
            "/recuerdos": self._recuerdos,
            "/modules": self._modules,
            "/status": self._status,
        }
        if cmd == "/exit":
            self.audit.record("user", "exit")
            return Reply("Hasta pronto.", exit=True)
        if cmd == "/creator":
            return Reply(self._creator_cmd(arg))
        if cmd == "/dudas":
            return Reply(self._dudas(arg))
        if cmd == "/olvidar":
            return Reply(self._olvidar(arg))
        if cmd == "/corregir":
            return Reply(self._corregir(arg))
        if cmd in handlers:
            return Reply(handlers[cmd]())
        return Reply(f"Comando desconocido: {cmd}. Escribe /help.")

    def _meta(self) -> dict | None:
        try:
            return latest_checkpoint_meta(self.root)
        except Exception:
            return None

    def _brain(self) -> str:
        m = self._meta()
        if not m:
            return "Cerebro neuronal: motor disponible, pero todavia no hay ningun checkpoint entrenado."
        c = m["model"]
        conversation_state = self.conversation.status
        return (f"Transformer decoder-only: {m['n_parameters']:,} parametros | d_model={c['d_model']}, "
                f"capas={c['n_layers']}, cabezas={c['n_heads']}, d_ff={c['d_ff']}, contexto={c['max_seq_len']}, "
                f"vocabulario={c['vocab_size']} caracteres\n"
                f"Checkpoint mas reciente: {m['run']} paso {m['step']} (val_loss {m['val_loss']:.3f}, perplejidad {m['val_ppl']:.1f}).\n"
                f"Conversacion neural: {conversation_state}.")

    def _chatclear(self) -> str:
        self.conversation.clear()
        return "Contexto conversacional de corto plazo limpio."

    def _training(self) -> str:
        m = self._meta()
        if not m:
            return "Entrenamiento: sin corridas registradas. Ejecuta scripts/train_experiment.py."
        d = m.get("data", {})
        tl = m.get("train_loss")
        return (f"Corrida: {m['run']} | paso {m['step']} | guardado: {m['saved_at']}\n"
                f"Perdida de entrenamiento: {tl:.3f} | validacion: {m['val_loss']:.3f} | acierto top-1: {m['val_acc']:.3f}\n"
                f"Tokens: {d.get('train_tokens', '?')} entrenamiento / {d.get('val_tokens', '?')} validacion")

    def _memory(self) -> str:
        return (f"Memoria a largo plazo: {self.memory.count()} recuerdo(s) aprendido(s), "
                f"{len(self.memory.pending_doubts(1000))} duda(s) pendiente(s). "
                "Memoria de corto plazo, episodica y semantica: aun no implementadas.")

    def _recuerdos(self) -> str:
        items = self.memory.list(10)
        if not items:
            return "Aun no me has ensenado nada. Prueba con /aprender."
        lines = []
        for m in items:
            q = f"{m['question']} -> " if m["question"] else ""
            lines.append(f"#{m['id']} [{m['category']}] {q}{m['content']}  ({m['validation'].replace('_', ' ')})")
        return "\n".join(lines)

    def _dudas(self, arg: str) -> str:
        if arg.lower() == "borrar":
            return f"Dudas borradas: {self.memory.clear_doubts()}."
        items = self.memory.pending_doubts(15)
        if not items:
            return "No tengo dudas pendientes."
        return "Cosas que no supe responder (puedes ensenarme con /aprender):\n" + "\n".join(f"- {d['text']}" for d in items)

    @staticmethod
    def _parse_id(arg: str) -> tuple[int | None, str]:
        head, _, rest = arg.lstrip("#").partition(" ")
        return (int(head), rest.strip()) if head.isdigit() else (None, "")

    def _olvidar(self, arg: str) -> str:
        mem_id, _ = self._parse_id(arg)
        if mem_id is None:
            return "Uso: /olvidar <id> (los ids se ven con /recuerdos)."
        if not self.memory.delete(mem_id):
            return f"No existe el recuerdo #{mem_id}."
        self.sink.remove(mem_id)
        self.audit.record("user", "memory_delete", f"#{mem_id}")
        return f"Recuerdo #{mem_id} olvidado (tambien lo quite de mi conjunto de aprendizaje)."

    def _corregir(self, arg: str) -> str:
        mem_id, text = self._parse_id(arg)
        if mem_id is None or not text:
            return "Uso: /corregir <id> <texto nuevo>."
        if not self.memory.update_content(mem_id, text):
            return f"No existe el recuerdo #{mem_id}."
        self.sink.update_answer(mem_id, text)
        self.audit.record("user", "memory_update", f"#{mem_id}")
        return f"Recuerdo #{mem_id} corregido."

    def _about(self) -> str:
        i = self.identity
        return (
            f"{i.get('full_name')} v{i.get('version')} - {i.get('stage')}\n"
            "Inteligencia artificial modular desarrollada desde cero. "
            "Dispongo de identidad, personalidad, percepcion del entorno, terminal y un motor neuronal "
            "experimental (aun no conectado a la conversacion)."
        )

    def _identity(self) -> str:
        i = self.identity
        creator = self.creator.name or "no registrado"
        return "\n".join([
            f"Nombre: {i.get('name')} ({i.get('full_name')})",
            f"Naturaleza: {i.get('nature')} - genero representado: {i.get('gender_represented')}",
            f"Edad equivalente: {i.get('equivalent_age')} anos ({i.get('age_type')}); edad biologica: no aplicable",
            f"Creador: {creator}",
            f"Proposito: {i.get('purpose')}",
            f"Primera activacion: {i.format_ts(i.get('first_activation'))}",
            f"Tiempo desde la activacion: {human_duration(i.time_since_activation())}",
        ])

    def _creator_cmd(self, arg: str) -> str:
        if arg.lower().startswith("set"):
            name = arg[3:].strip()
            try:
                self.creator.set_name(name)
            except ValueError as e:
                return str(e)
            self.audit.record("user", "creator_set", name)
            return f"Creador registrado: {name}."
        if self.creator.name:
            return f"Mi creador es {self.creator.name}."
        return "Todavia no tengo registrado el nombre de mi creador. Usa /creator set <nombre>."

    def _modules(self) -> str:
        lines = []
        for mid, m in self.permissions.modules.items():
            state = "activo" if m.get("enabled") else "inactivo"
            lines.append(f"- {m.get('name', mid)} v{m.get('version')} [{state}] permisos: {', '.join(m.get('permissions', []))}")
        return "\n".join(lines) or "Sin modulos registrados."

    def _status(self) -> str:
        enabled = sum(1 for m in self.permissions.modules.values() if m.get("enabled"))
        return "\n".join([
            f"Version: {__version__}",
            f"Sesion activa desde hace: {human_duration(self.identity.session_uptime())}",
            f"Perfil de ejecucion: {self.env.profile.name}",
            f"Modulos activos: {enabled}/{len(self.permissions.modules)}",
            f"Cerebro neuronal: {self.conversation.status}",
            f"Auditoria integra: {'si' if self.audit.verify() else 'NO (cadena alterada)'}",
        ])

    # ---------- respuestas deterministas por intencion ----------
    def _pick(self, options: list[str]) -> str:
        return self.rng.choice(options)

    def _answer(self, intent: str, text: str = "") -> str:
        i, h = self.identity, self.env.hardware
        formal = self.personality.get("formalidad") >= 0.5
        if intent == "greeting":
            return self._pick(
                ["Buenos dias. Es un placer atenderle.", "Hola. Me alegra verle por aqui."]
                if formal else ["Hola. ¿Que tal?", "Hola, me alegra saludarte."]
            )
        if intent == "howare":
            return self._pick(["Me encuentro funcionando correctamente. ¿Y tu?", "Todo en orden por aqui. ¿Como te encuentras tu?"])
        if intent == "name":
            return self._pick([f"Mi nombre es {i.get('name')}.", f"Me llamo {i.get('name')}; mi nombre completo es {i.get('full_name')}."])
        if intent in ("who", "function"):
            return f"Soy {i.get('full_name')}, una {i.get('nature')} en desarrollo. Mi proposito es {i.get('purpose')}."
        if intent == "age":
            return f"Mi edad equivalente es de {i.get('equivalent_age')} anos, aunque es ficticia y configurable. No tengo edad biologica."
        if intent == "creator":
            return self._creator_cmd("")
        if intent == "created_when":
            return f"Mi instalacion se registro el {i.format_ts(i.get('created_at'))}."
        if intent == "first_activation":
            return f"Mi primera activacion fue el {i.format_ts(i.get('first_activation'))}, hace {human_duration(i.time_since_activation())}."
        if intent == "where":
            return f"Me ejecuto en {h.os_name} {h.os_version}, con Python {h.python_version}, sobre {h.cpu_name}."
        if intent == "hardware":
            return self.env.summary()
        if intent == "version":
            return f"Mi version actual es {i.get('version')} ({i.get('stage')})."
        if intent == "learned":
            m = self._meta()
            if not m:
                return "Por ahora, nada: no hay ningun modelo entrenado todavia."
            return (f"Muy poco. Tengo un modelo experimental de {m['n_parameters']:,} parametros entrenado {m['step']} pasos "
                    f"sobre texto propio; su perplejidad de validacion es {m['val_ppl']:.1f}. "
                    f"Estado conversacional: {self.conversation.status}.")
        if intent == "capabilities":
            return "Hoy puedo: responder sobre mi identidad y mi entorno, entrenar un modelo neuronal experimental propio, detectar tu hardware y ajustar mi perfil de ejecucion, registrar auditoria y mantener mi personalidad configurable."
        if intent == "missing":
            return "Me faltan: un cerebro entrenado con datos suficientes (BPE, conversacion), memoria persistente, base de conocimiento, busqueda web, exploracion, plugins y autoanalisis."
        found = self.memory.find_taught(text)
        if found:
            m, score = found
            return (f"Esto es lo que me ensenaste (recuerdo #{m['id']}, sin verificar, parecido {score:.0%}): {m['content']}")
        neural = self.conversation.respond(text)
        if neural:
            self.audit.record("user", "neural_response", text[:200])
            return neural
        if "?" in text or len(text.split()) >= 3:
            self.memory.add_doubt(text)
        return ("Aun no se responder eso: mi cerebro neuronal todavia no sabe conversar. Lo he anotado como duda; "
                "puedes ensenarmelo con /aprender. Tambien puedes preguntarme por mi identidad o mi entorno (/help).")
