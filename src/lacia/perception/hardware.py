"""Deteccion de hardware sin dependencias externas (Windows y Linux)."""
from __future__ import annotations

import ctypes
import os
import platform
import shutil
import sys
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class HardwareInfo:
    os_name: str
    os_version: str
    architecture: str
    cpu_name: str
    logical_cpus: int
    ram_total_mb: int | None
    ram_available_mb: int | None
    disk_total_gb: float | None
    disk_free_gb: float | None
    python_version: str
    gpu: str

    def to_dict(self) -> dict:
        return asdict(self)


class _MemoryStatusEx(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def _ram_windows() -> tuple[int, int] | None:
    try:
        st = _MemoryStatusEx()
        st.dwLength = ctypes.sizeof(_MemoryStatusEx)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):  # type: ignore[attr-defined]
            return None
        return st.ullTotalPhys // (1024 * 1024), st.ullAvailPhys // (1024 * 1024)
    except Exception:
        return None


def _ram_linux() -> tuple[int, int] | None:
    try:
        values: dict[str, int] = {}
        with open("/proc/meminfo", encoding="ascii") as f:
            for line in f:
                key, _, rest = line.partition(":")
                values[key] = int(rest.split()[0])
        total = values["MemTotal"] // 1024
        avail = values.get("MemAvailable", values.get("MemFree", 0)) // 1024
        return total, avail
    except Exception:
        return None


def detect_ram() -> tuple[int, int] | None:
    if sys.platform.startswith("win"):
        return _ram_windows()
    if sys.platform.startswith("linux"):
        return _ram_linux()
    return None


def detect_cpu_name() -> str:
    try:
        if sys.platform.startswith("win"):
            import winreg  # type: ignore[import-not-found]

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            ) as key:
                return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        if sys.platform.startswith("linux"):
            with open("/proc/cpuinfo", encoding="utf-8") as f:
                for line in f:
                    if line.lower().startswith("model name"):
                        return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or "desconocido"


def detect_hardware(disk_path: Path | str | None = None) -> HardwareInfo:
    ram = detect_ram()
    try:
        usage = shutil.disk_usage(str(disk_path or Path.cwd()))
        disk_total, disk_free = round(usage.total / 1024**3, 1), round(usage.free / 1024**3, 1)
    except OSError:
        disk_total = disk_free = None
    return HardwareInfo(
        os_name=platform.system() or "desconocido",
        os_version=f"{platform.release()} ({platform.version()})",
        architecture=platform.machine() or "desconocida",
        cpu_name=detect_cpu_name(),
        logical_cpus=os.cpu_count() or 1,
        ram_total_mb=ram[0] if ram else None,
        ram_available_mb=ram[1] if ram else None,
        disk_total_gb=disk_total,
        disk_free_gb=disk_free,
        python_version=platform.python_version(),
        gpu="no determinada (deteccion de GPU pendiente)",
    )
