"""Clasificador de intenciones por reglas (determinista).

Fase 1: aun no hay cerebro neuronal; las preguntas de identidad y entorno se
resuelven con herramientas deterministas, como indica el diseno del proyecto.
"""
from __future__ import annotations

import re
import unicodedata


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFD", text.lower())
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")
    text = re.sub(r"[^\w\s/]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


# El orden importa: las reglas mas especificas van primero.
_RULES: list[tuple[str, str]] = [
    ("creator", r"\bquien te (creo|hizo|programo|desarrollo|construyo)\b|\btu creador\b"),
    ("name", r"\bcomo te llamas\b|\bcual es tu nombre\b"),
    ("age", r"\bcuantos anos tienes\b|\bque edad tienes\b|\btu edad\b"),
    ("first_activation", r"\bprimera activacion\b"),
    ("created_when", r"\bcuando (comenzaste|empezaste) a existir\b|\bcuando (fuiste creada|te crearon|te creo)\b"),
    ("where", r"\bdonde estas ejecut"),
    ("hardware", r"\bhardware\b|\bque (procesador|cpu|equipo)\b|\bcuanta ram\b|\bmemoria ram\b"),
    ("missing", r"\bque (funcionalidades|funciones|capacidades) te faltan\b|\bque te falta\b"),
    ("capabilities", r"\bque capacidades\b|\bque puedes hacer\b|\bque sabes hacer\b"),
    ("version", r"\bversion\b"),
    ("learned", r"\bcuanto has aprendido\b"),
    ("function", r"\bcual es tu funcion\b|\bpara que sirves\b|\bcual es tu proposito\b"),
    ("who", r"\bquien eres\b|\bque eres\b"),
    ("howare", r"\bcomo estas\b"),
    ("greeting", r"^(hola|buenas|buenos dias|buenas tardes|buenas noches|hey)\b"),
]
_COMPILED = [(name, re.compile(rx)) for name, rx in _RULES]


def classify(text: str) -> str:
    norm = normalize(text)
    for name, rx in _COMPILED:
        if rx.search(norm):
            return name
    return "unknown"
