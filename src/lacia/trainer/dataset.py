"""Carga, limpieza minima y division de corpus de texto."""
from __future__ import annotations

import hashlib
import json
import os
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path


class DatasetError(Exception):
    pass


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    file: str
    category: str
    language: str
    source: str
    license: str
    contains_personal_data: bool = False


def validate_text(text: str, name: str = "corpus") -> dict:
    if not text or not text.strip():
        raise DatasetError(f"{name}: corpus vacio")
    if unicodedata.normalize("NFC", text) != text:
        raise DatasetError(f"{name}: texto no normalizado NFC")
    if "\x00" in text:
        raise DatasetError(f"{name}: contiene caracteres NUL")
    control = sum(1 for c in text if unicodedata.category(c) == "Cc" and c not in "\n\t\r")
    if control:
        raise DatasetError(f"{name}: contiene {control} caracteres de control")
    return {
        "name": name,
        "characters": len(text),
        "lines": text.count("\n") + 1,
        "unique_chars": len(set(text)),
        "sha256": sha256_text(text),
        "nfc": True,
    }


def load_text(path: Path | str) -> str:
    raw = Path(path).read_bytes()
    try:
        text = raw.decode("utf-8-sig")  # valida UTF-8 (falla si el archivo esta danado)
    except UnicodeDecodeError as e:
        raise DatasetError(f"{path}: no es UTF-8 valido ({e})") from e
    text = unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+\n", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip() + "\n"


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def split_text(text: str, val_fraction: float = 0.1) -> tuple[str, str]:
    """Division contigua (sin mezclar) cortando en limite de parrafo cuando es posible."""
    cut = int(len(text) * (1.0 - val_fraction))
    boundary = text.rfind("\n\n", 0, cut)
    if boundary > len(text) * 0.5:
        cut = boundary + 2
    train, val = text[:cut], text[cut:]
    if not val.strip():
        raise DatasetError("El conjunto de validacion quedo vacio")
    return train, val


class DatasetManager:
    """Preparacion valida y reproducible de corpus locales de texto."""

    def __init__(self, root: Path | str):
        self.root = Path(root)

    def prepare(self, sources: list[Path | str], output: Path | str,
                manifest_dir: Path | str | None = None) -> dict:
        if not sources:
            raise DatasetError("No se proporcionaron fuentes")
        blocks: list[str] = []
        provenance: list[dict] = []
        for source in sources:
            path = Path(source)
            if not path.is_absolute():
                path = self.root / path
            text = load_text(path)
            report = validate_text(text, str(path.relative_to(self.root)) if path.is_relative_to(self.root) else path.name)
            blocks.append(text.strip())
            provenance.append({"file": (str(path.relative_to(self.root)).replace("\\", "/") if path.is_relative_to(self.root) else str(path)),
                               "sha256": report["sha256"], "characters": report["characters"],
                               "language": "es"})
        corpus = "\n\n".join(blocks).strip() + "\n"
        validate_text(corpus, "corpus preparado")

        output = Path(output)
        if not output.is_absolute():
            output = self.root / output
        output.parent.mkdir(parents=True, exist_ok=True)
        tmp = output.with_suffix(output.suffix + ".tmp")
        tmp.write_text(corpus, encoding="utf-8", newline="\n")
        os.replace(tmp, output)

        manifest_dir = Path(manifest_dir) if manifest_dir is not None else self.root / "datasets" / "manifests"
        if not manifest_dir.is_absolute():
            manifest_dir = self.root / manifest_dir
        manifest_dir.mkdir(parents=True, exist_ok=True)
        manifest = {
            "name": output.stem,
            "file": str(output.relative_to(self.root)).replace("\\", "/"),
            "category": "corpus preparado para preentrenamiento",
            "language": "es",
            "source": "Fuentes locales del proyecto LACIA",
            "license": "Segun la licencia de cada fuente",
            "characters": len(corpus),
            "unique_chars": len(set(corpus)),
            "sha256": sha256_text(corpus),
            "contains_personal_data": False,
            "provenance": provenance,
        }
        manifest_path = manifest_dir / f"{output.stem}.json"
        tmp_manifest = manifest_path.with_suffix(".tmp")
        tmp_manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp_manifest, manifest_path)
        manifest["_path"] = str(manifest_path)
        return manifest


def _load_conversation_records(paths: list[Path | str]) -> list[tuple[str, str, str]]:
    """Carga pares JSONL validados, su fuente declarada y quita duplicados exactos."""
    if not paths:
        raise DatasetError("No se proporcionaron datasets conversacionales")
    records: list[tuple[str, str, str]] = []
    seen: set[tuple[str, str]] = set()
    for source in paths:
        path = Path(source)
        if not path.is_file():
            raise DatasetError(f"No existe el dataset conversacional: {path}")
        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                raise DatasetError(f"{path}:{line_number}: JSON invalido ({e})") from e
            question = str(row.get("usuario", "")).strip()
            answer = str(row.get("lacia", "")).strip()
            if not question or not answer:
                raise DatasetError(f"{path}:{line_number}: se requieren usuario y lacia")
            validate_text(question, f"{path}:{line_number} usuario")
            validate_text(answer, f"{path}:{line_number} lacia")
            key = (question.casefold(), answer.casefold())
            if key in seen:
                continue
            seen.add(key)
            declared_source = str(row.get("source", "conjunto propio"))
            records.append((question, answer, declared_source))
    if not records:
        raise DatasetError("Los datasets no contienen pares conversacionales")
    return records


def load_conversation_pairs(paths: list[Path | str]) -> list[tuple[str, str]]:
    """Carga pares JSONL validados en orden de fuente y quita duplicados exactos."""
    return [(question, answer) for question, answer, _ in _load_conversation_records(paths)]


def load_conversation_pairs_by_source(
    paths: list[Path | str],
) -> dict[str, list[tuple[str, str]]]:
    grouped: dict[str, list[tuple[str, str]]] = {}
    for question, answer, source in _load_conversation_records(paths):
        grouped.setdefault(source, []).append((question, answer))
    return grouped


def limit_conversation_source_share(
    pairs_by_source: dict[str, list[tuple[str, str]]],
    source: str,
    max_share: float,
    seed: int = 0,
) -> tuple[list[tuple[str, str]], dict[str, int]]:
    """Limita una fuente a su cuota máxima del total mediante muestreo determinista."""
    import random

    if not 0.0 < max_share <= 1.0:
        raise ValueError("max_share debe estar en (0, 1]")
    selected = {name: list(pairs) for name, pairs in pairs_by_source.items()}
    if max_share < 1.0 and source in selected:
        other_count = sum(len(pairs) for name, pairs in selected.items() if name != source)
        allowed = int(max_share * other_count / (1.0 - max_share))
        if len(selected[source]) > allowed:
            selected[source] = random.Random(seed).sample(selected[source], allowed)
    counts = {name: len(pairs) for name, pairs in selected.items()}
    pairs = [pair for source_pairs in selected.values() for pair in source_pairs]
    if not pairs:
        raise DatasetError("El limite por fuente descarto todos los pares")
    return pairs, counts


def prepare_conversation_sources(paths: list[Path | str], output: Path | str) -> dict:
    """Combina pares JSONL validados y los convierte en texto etiquetado."""
    pairs = load_conversation_pairs(paths)
    sources: list[dict] = []
    for source in paths:
        path = Path(source)
        declared_sources: set[str] = set()
        licenses: set[str] = set()
        source_pairs = 0
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            declared_sources.add(str(row.get("source", "conjunto propio")))
            licenses.add(str(row.get("license", "uso interno del proyecto")))
            source_pairs += 1
        sources.append({"file": str(path), "pairs": source_pairs,
                        "declared_sources": sorted(declared_sources),
                        "licenses": sorted(licenses)})
    text = "\n\n".join(f"Usuario: {question}\nLACIA: {answer}" for question, answer in pairs) + "\n"
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(output.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp, output)
    report = {
        "pairs": len(pairs),
        "characters": len(text),
        "sha256": sha256_text(text),
        "file": str(output),
        "sources": sources,
    }
    manifest_path = output.with_suffix(".manifest.json")
    manifest_tmp = manifest_path.with_suffix(".tmp")
    manifest_tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(manifest_tmp, manifest_path)
    report["manifest"] = str(manifest_path)
    return report


def prepare_conversation_jsonl(path: Path | str, output: Path | str) -> dict:
    """Compatibilidad: prepara un unico dataset JSONL."""
    return prepare_conversation_sources([path], output)
