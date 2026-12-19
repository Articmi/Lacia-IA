"""Descarga pares espanoles revisados de OASST1 para la Fase 5."""
from __future__ import annotations

import json
import random
import sys
import argparse
from pathlib import Path
from collections.abc import Callable, Iterable
from typing import Any


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "datasets" / "conversations" / "oasst1_es_corto.jsonl"
MAX_PAIRS = 3000
MIN_QUESTION_CHARS = 10
MAX_QUESTION_CHARS = 120
MIN_ANSWER_CHARS = 15
MAX_ANSWER_CHARS = 180
MIN_REVIEW_COUNT = 1
MIN_QUALITY = 0.5
MAX_FLAG_SCORE = 0.5
REJECT_LABELS = {
    "spam",
    "lang_mismatch",
    "pii",
    "not_appropriate",
    "hate_speech",
    "sexual_content",
    "toxicity",
}


def _label_map(labels: Any) -> dict[str, float]:
    if isinstance(labels, dict):
        names, values = labels.get("name", []), labels.get("value", [])
        if isinstance(names, list) and isinstance(values, list):
            return {str(name): float(value) for name, value in zip(names, values)}
        return {str(name): float(value) for name, value in labels.items()
                if isinstance(value, (int, float))}
    if isinstance(labels, list):
        result = {}
        for item in labels:
            if isinstance(item, dict) and "name" in item and "value" in item:
                result[str(item["name"])] = float(item["value"])
        return result
    return {}


def _accepted_message(row: dict) -> bool:
    if row.get("deleted", False) or row.get("review_result") is not True:
        return False
    if row.get("tree_state") not in (None, "ready_for_export"):
        return False
    if int(row.get("review_count") or 0) < MIN_REVIEW_COUNT:
        return False
    labels = _label_map(row.get("labels"))
    quality = labels.get("quality")
    if quality is None or quality < MIN_QUALITY:
        return False
    return not any(labels.get(name, 0.0) >= MAX_FLAG_SCORE for name in REJECT_LABELS)


def _clean(text: str) -> str:
    return " ".join(text.split())


def extract_pairs(rows: Iterable[dict], limit: int = MAX_PAIRS, seed: int = 17,
                  progress: Callable[[int], None] | None = None) -> list[dict]:
    prompts: dict[str, dict] = {}
    candidates: dict[str, dict] = {}
    for row_number, row in enumerate(rows, start=1):
        if progress and row_number % 10000 == 0:
            progress(row_number)
        if row.get("lang") != "es" or not row.get("text") or not _accepted_message(row):
            continue
        if row.get("role") == "prompter":
            prompts[row["message_id"]] = row
            continue
        if row.get("role") != "assistant":
            continue
        parent = prompts.get(row.get("parent_id"))
        if parent is None:
            continue
        question, answer = _clean(parent["text"]), _clean(row["text"])
        if not MIN_QUESTION_CHARS <= len(question) <= MAX_QUESTION_CHARS:
            continue
        if not MIN_ANSWER_CHARS <= len(answer) <= MAX_ANSWER_CHARS:
            continue
        labels = _label_map(row.get("labels"))
        rank = row.get("rank")
        rank = int(rank) if rank is not None else 10**9
        quality = labels.get("quality", -1.0)
        candidate = {
            "usuario": question,
            "lacia": answer,
            "source": "OpenAssistant/oasst1",
            "license": "Apache-2.0",
            "source_message_id": row["message_id"],
            "source_tree_id": row.get("message_tree_id"),
            "review_count": int(row.get("review_count") or 0),
            "quality_score": quality,
            "rank": rank if rank != 10**9 else None,
        }
        key = question.casefold()
        current = candidates.get(key)
        score = (rank, -quality, -candidate["review_count"])
        if current is None or score < current["_score"]:
            candidate["_score"] = score
            candidates[key] = candidate

    selected = list(candidates.values())
    random.Random(seed).shuffle(selected)
    selected = selected[:limit]
    for row in selected:
        row.pop("_score", None)
    return selected


def main() -> int:
    parser = argparse.ArgumentParser(description="Descarga pares espanoles revisados de OASST1")
    parser.add_argument("--max-pairs", type=int, default=MAX_PAIRS)
    args = parser.parse_args()
    if args.max_pairs < 1:
        parser.error("--max-pairs debe ser positivo")

    # Avoid the workspace's datasets/ directory shadowing the external package.
    sys.path = [entry for entry in sys.path if entry not in ("", ".", str(ROOT))]
    from datasets import load_dataset

    print("Cargando OASST1 (la primera descarga puede tardar)...", flush=True)
    dataset = load_dataset("OpenAssistant/oasst1", split="train")
    print(f"Dataset cargado: {len(dataset):,} mensajes. Filtrando...", flush=True)

    def report_progress(count: int) -> None:
        print(f"Revisados {count:,} mensajes...", flush=True)

    pairs = extract_pairs(dataset, limit=args.max_pairs, progress=report_progress)
    if not pairs:
        raise RuntimeError("OASST1 no produjo pares espanoles que pasen los filtros")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUTPUT.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        for pair in pairs:
            f.write(json.dumps(pair, ensure_ascii=False) + "\n")
    tmp.replace(OUTPUT)
    print(f"Guardados {len(pairs)} pares revisados en {OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
