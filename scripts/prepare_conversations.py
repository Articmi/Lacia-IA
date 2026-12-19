"""Prepara pares conversacionales propios para el entrenamiento de Fase 5."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lacia.trainer.dataset import DatasetError, prepare_conversation_sources


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "sources",
        nargs="*",
        default=[
            "datasets/conversations/fase5.jsonl",
            "datasets/conversations/oasst1_es_corto.jsonl",
            "datasets/conversations/aya_es.jsonl",
        ],
        help="Uno o varios datasets JSONL con campos usuario/lacia",
    )
    ap.add_argument("--output", default="datasets/processed/conversacion_fase5.txt")
    ap.add_argument("--root", default=str(ROOT))
    args = ap.parse_args()
    root = Path(args.root)
    sources = [Path(source) if Path(source).is_absolute() else root / source for source in args.sources]
    output = root / args.output
    try:
        report = prepare_conversation_sources(sources, output)
        report["file"] = str(output.relative_to(root)).replace("\\", "/")
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0
    except DatasetError as e:
        print(f"Error de dataset conversacional: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
