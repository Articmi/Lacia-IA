from __future__ import annotations

import sys

from lacia.core.orchestrator import Orchestrator


def _prepare_console() -> None:
    for stream in (sys.stdout, sys.stdin):
        try:
            stream.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
        except Exception:
            pass


def run(orchestrator: Orchestrator) -> int:
    _prepare_console()
    print("=" * 56)
    print(" LACIA AI - terminal")
    print("=" * 56)
    print(orchestrator.introduction())
    while True:
        try:
            line = input("\nTu> ")
        except (EOFError, KeyboardInterrupt):
            print("\nHasta pronto.")
            orchestrator.audit.record("user", "exit", "interrupcion")
            return 0
        reply = orchestrator.handle(line)
        if reply.text:
            print(f"\nLACIA> {reply.text}")
        if reply.exit:
            return 0
