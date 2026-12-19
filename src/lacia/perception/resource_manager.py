"""Perfiles de ejecucion segun la RAM detectada.

Los valores son un punto de partida conservador; se ajustaran midiendo
el entrenamiento real (Fase 2 en adelante).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class ExecutionProfile:
    name: str
    batch_size: int
    max_seq_len: int
    max_workers: int
    cache_mb: int
    threads: int
    below_minimum: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


# Umbrales con margen: un equipo de "8 GB" suele reportar ~7.9 GB utilizables.
_LIGHT_MAX_MB = int(8.5 * 1024)
_BALANCED_MAX_MB = int(16.5 * 1024)
_MIN_MB = 4 * 1024 - 256


def select_profile(ram_total_mb: int | None, logical_cpus: int, forced: str = "auto") -> ExecutionProfile:
    threads_light = max(1, logical_cpus - 1)  # deja un hilo libre al sistema
    presets = {
        "ligero": ExecutionProfile("ligero", 8, 128, 1, 64, threads_light),
        "equilibrado": ExecutionProfile("equilibrado", 16, 256, 2, 256, max(1, logical_cpus - 1)),
        "avanzado": ExecutionProfile("avanzado", 32, 512, 4, 1024, max(1, logical_cpus)),
    }
    if forced in presets:
        return presets[forced]
    if ram_total_mb is None:
        return presets["ligero"]  # sin datos: lo mas prudente
    if ram_total_mb <= _LIGHT_MAX_MB:
        p = presets["ligero"]
        if ram_total_mb < _MIN_MB:
            return ExecutionProfile(**{**asdict(p), "below_minimum": True})
        return p
    if ram_total_mb <= _BALANCED_MAX_MB:
        return presets["equilibrado"]
    return presets["avanzado"]
