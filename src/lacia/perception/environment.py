"""Percepcion del entorno: combina hardware + perfil y lo persiste."""
from __future__ import annotations

from pathlib import Path

from lacia.core.config import save_json, utc_now_iso
from lacia.perception.hardware import HardwareInfo, detect_hardware
from lacia.perception.resource_manager import ExecutionProfile, select_profile


class EnvironmentPerception:
    def __init__(self, root: Path, forced_profile: str = "auto"):
        self.root = Path(root)
        self.forced_profile = forced_profile
        self.hardware: HardwareInfo = detect_hardware(self.root)
        self.profile: ExecutionProfile = select_profile(
            self.hardware.ram_total_mb, self.hardware.logical_cpus, forced_profile
        )

    def refresh(self) -> None:
        self.__init__(self.root, self.forced_profile)

    def snapshot(self) -> dict:
        return {
            "detected_at": utc_now_iso(),
            "hardware": self.hardware.to_dict(),
            "profile": self.profile.to_dict(),
        }

    def save(self) -> None:
        save_json(self.root / "config" / "environment.json", self.snapshot())

    @staticmethod
    def fmt_ram(mb: int | None) -> str:
        return "desconocida" if mb is None else f"{mb / 1024:.1f} GB"

    def summary(self) -> str:
        h, p = self.hardware, self.profile
        lines = [
            f"Sistema: {h.os_name} {h.os_version} [{h.architecture}]",
            f"Procesador: {h.cpu_name} ({h.logical_cpus} hilos logicos)",
            f"RAM: {self.fmt_ram(h.ram_total_mb)} total, {self.fmt_ram(h.ram_available_mb)} disponible",
            f"Disco: {h.disk_free_gb} GB libres de {h.disk_total_gb} GB",
            f"Python: {h.python_version}",
            f"GPU: {h.gpu}",
            f"Perfil: {p.name} (lote={p.batch_size}, secuencia={p.max_seq_len}, hilos={p.threads}, cache={p.cache_mb} MB)",
        ]
        if p.below_minimum:
            lines.append("Aviso: la RAM esta por debajo del minimo recomendado (4 GB).")
        return "\n".join(lines)
