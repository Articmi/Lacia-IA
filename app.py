"""Punto de entrada de LACIA AI."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from lacia.core.orchestrator import Orchestrator  # noqa: E402
from lacia.interface.terminal import run  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="LACIA AI")
    parser.add_argument("--root", default=str(ROOT), help="Carpeta raiz del proyecto")
    args = parser.parse_args()
    return run(Orchestrator(args.root))


if __name__ == "__main__":
    raise SystemExit(main())
