"""Prepara y valida corpus locales para el preentrenamiento."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lacia.trainer.dataset import DatasetError, DatasetManager


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("sources", nargs="+", help="Archivos de texto locales")
    ap.add_argument("--output", default="datasets/processed/corpus_fase4.txt")
    ap.add_argument("--root", default=str(ROOT))
    args = ap.parse_args()
    root = Path(args.root)
    try:
        manifest = DatasetManager(root).prepare(args.sources, args.output)
        print(json.dumps({k: v for k, v in manifest.items() if k != "_path"}, ensure_ascii=False, indent=2))
        print(f"Manifiesto: {manifest['_path']}")
        return 0
    except DatasetError as e:
        print(f"Error de dataset: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
