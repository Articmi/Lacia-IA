"""Exporta pares espanoles breves de Aya Collection para la Fase 5."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import unicodedata
from collections import Counter
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "datasets" / "conversations" / "aya_es.jsonl"
DATASET = "CohereLabs/aya_collection"
CONFIG = "aya_dataset"
REVISION = "09069079fad96ad9c7f8781be8c1d70471dfa768"
LICENSE = "Apache-2.0"
MAX_PAIRS = 3000
MIN_QUESTION_CHARS = 10
MAX_QUESTION_CHARS = 120
MIN_ANSWER_CHARS = 15
MAX_ANSWER_CHARS = 180


def _clean(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    return " ".join(unicodedata.normalize("NFC", value).split())


def extract_aya_pairs(
    rows: Iterable[dict[str, Any]],
    limit: int = MAX_PAIRS,
    progress: Callable[[int], None] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    if limit < 1:
        raise ValueError("limit debe ser positivo")
    selected: list[dict[str, Any]] = []
    seen_questions: set[str] = set()
    counts: Counter[str] = Counter()
    scanned = 0

    for row_number, row in enumerate(rows, start=1):
        scanned = row_number
        if progress and row_number % 10000 == 0:
            progress(row_number)
        if row.get("language") != "spa":
            counts["other_language"] += 1
            continue
        question, answer = _clean(row.get("inputs")), _clean(row.get("targets"))
        if not question or not answer:
            counts["empty"] += 1
            continue
        if "\ufffd" in question or "\ufffd" in answer or any(
            unicodedata.category(char) == "Cc" for char in question + answer
        ):
            counts["corrupt_text"] += 1
            continue
        if not MIN_QUESTION_CHARS <= len(question) <= MAX_QUESTION_CHARS:
            counts["question_length"] += 1
            continue
        if not MIN_ANSWER_CHARS <= len(answer) <= MAX_ANSWER_CHARS:
            counts["answer_length"] += 1
            continue
        key = question.casefold()
        if key in seen_questions:
            counts["duplicate_question"] += 1
            continue
        seen_questions.add(key)
        selected.append({
            "usuario": question,
            "lacia": answer,
            "source": DATASET,
            "license": LICENSE,
            "source_revision": REVISION,
            "source_id": str(row.get("id", "")),
            "source_dataset": str(row.get("dataset_name", "")),
            "source_subdataset": str(row.get("sub_dataset_name", "")),
            "task_type": str(row.get("task_type", "")),
            "language": "spa",
        })
        counts["accepted"] += 1
        if len(selected) >= limit:
            break
    counts["scanned"] = scanned
    return selected, dict(counts)


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepara pares espanoles de Aya Collection")
    parser.add_argument("--max-pairs", type=int, default=MAX_PAIRS)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.max_pairs < 1:
        parser.error("--max-pairs debe ser positivo")

    # Avoid the workspace's datasets/ directory shadowing the external package.
    sys.path = [entry for entry in sys.path if entry not in ("", ".", str(ROOT))]
    from datasets import load_dataset

    print(f"Cargando {DATASET} ({CONFIG}, streaming)...", flush=True)
    dataset = load_dataset(
        DATASET,
        CONFIG,
        split="train",
        streaming=True,
        revision=REVISION,
    )

    pairs, counts = extract_aya_pairs(
        dataset,
        limit=args.max_pairs,
        progress=lambda count: print(f"Revisados {count:,} ejemplos...", flush=True),
    )
    if not pairs:
        raise RuntimeError("Aya Collection no produjo pares espanoles compatibles con los filtros")

    output = args.output if args.output.is_absolute() else ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(output.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as file:
        for pair in pairs:
            file.write(json.dumps(pair, ensure_ascii=False) + "\n")
    tmp.replace(output)
    report = {
        "dataset": DATASET,
        "config": CONFIG,
        "revision": REVISION,
        "license": LICENSE,
        "file": str(output),
        "pairs": len(pairs),
        "sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
        "counts": counts,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
