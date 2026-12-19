"""Checkpoints versionados. Nunca se sobrescriben ni se borran pesos anteriores."""
from __future__ import annotations

import os
from pathlib import Path

from lacia.core.config import load_json, save_json, utc_now_iso


def _paths(run_dir: Path, step: int) -> tuple[Path, Path]:
    return run_dir / f"ckpt_{step:07d}.npz", run_dir / f"ckpt_{step:07d}.json"


def save_checkpoint(run_dir: Path, step: int, engine, optimizer, extra: dict) -> Path:
    import numpy as np

    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    npz, meta_path = _paths(run_dir, step)
    if npz.exists():
        return npz  # ya guardado: no se reemplaza
    arrays = {f"p/{n}": p for n, p, _ in engine.model.named_parameters()}
    arrays.update(optimizer.state_arrays())
    tmp = run_dir / f".tmp_{step:07d}.npz"
    with open(tmp, "wb") as f:
        np.savez(f, **arrays)
    os.replace(tmp, npz)
    meta = {"step": step, "saved_at": utc_now_iso(), "n_parameters": engine.n_parameters,
            "model": engine.config.to_dict(), "tokenizer": engine.tokenizer.fingerprint(),
            "optimizer_step": optimizer.t, **extra}
    save_json(meta_path, meta)
    return npz


def load_checkpoint(npz_path: Path, engine, optimizer=None,
                    allow_seq_len_extension: bool = False) -> dict:
    import numpy as np

    npz_path = Path(npz_path)
    meta = load_json(npz_path.with_suffix(".json"))
    checkpoint_model = meta["model"]
    current_model = engine.config.to_dict()
    compatible = checkpoint_model == current_model
    if allow_seq_len_extension and not compatible:
        extended = dict(current_model)
        extended["max_seq_len"] = checkpoint_model["max_seq_len"]
        compatible = (
            current_model["max_seq_len"] >= checkpoint_model["max_seq_len"]
            and checkpoint_model == extended
        )
    if not compatible:
        raise ValueError("La arquitectura del checkpoint no coincide con el modelo actual")
    if meta["tokenizer"] != engine.tokenizer.fingerprint():
        raise ValueError("El tokenizador del checkpoint no coincide con el actual")
    with np.load(npz_path, allow_pickle=False) as data:
        for name, p, _ in engine.model.named_parameters():
            arr = data[f"p/{name}"]
            if arr.shape != p.shape:
                raise ValueError(f"Forma incompatible en {name}")
            p[...] = arr
        if optimizer is not None:
            optimizer.load_state(data, meta["optimizer_step"])
    return meta


def list_checkpoints(run_dir: Path) -> list[Path]:
    return sorted(Path(run_dir).glob("ckpt_*.npz"))


def latest_in_run(run_dir: Path) -> Path | None:
    items = list_checkpoints(run_dir)
    return items[-1] if items else None


def best_in_run(run_dir: Path) -> Path | None:
    best, best_loss = None, float("inf")
    for npz in list_checkpoints(run_dir):
        v = load_json(npz.with_suffix(".json")).get("val_loss")
        if v is not None and v < best_loss:
            best, best_loss = npz, v
    return best


def latest_checkpoint_meta(root: Path) -> dict | None:
    """Metadatos del checkpoint mas reciente del proyecto (sin importar NumPy)."""
    metas = []
    for p in (Path(root) / "models" / "checkpoints").glob("*/ckpt_*.json"):
        m = load_json(p)
        m["run"] = p.parent.name
        metas.append(m)
    return max(metas, key=lambda m: m["saved_at"]) if metas else None
