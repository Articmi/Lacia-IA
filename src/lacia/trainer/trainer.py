"""LACIA TRAINER (version experimental): bucle de entrenamiento con checkpoints y reanudacion."""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from lacia.brain.backpropagation import clip_grad_norm
from lacia.brain.loss import cross_entropy
from lacia.brain.optimizer import AdamW, lr_schedule
from lacia.core.config import utc_now_iso
from lacia.trainer.checkpoint import latest_in_run, load_checkpoint, save_checkpoint
from lacia.trainer.dataloader import DataLoader
from lacia.trainer.evaluator import evaluate, unigram_baseline
from lacia.trainer.metrics import MetricsLogger, process_rss_mb


class TrainingError(Exception):
    pass


@dataclass
class TrainConfig:
    run_name: str = "exp"
    steps: int = 1000
    batch_size: int = 16
    seq_len: int = 64
    lr: float = 3e-3
    min_lr: float = 3e-4
    warmup_steps: int = 50
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    eval_every: int = 100
    checkpoint_every: int = 200
    log_every: int = 25
    seed: int = 0
    early_stop_patience: int = 3


class Trainer:
    def __init__(self, engine, train_ids, val_ids, cfg: TrainConfig, run_dir: Path, log=print, data_info: dict | None = None):
        if cfg.seq_len > engine.config.max_seq_len:
            raise ValueError("seq_len mayor que max_seq_len del modelo")
        self.engine, self.train_ids, self.val_ids, self.cfg = engine, train_ids, val_ids, cfg
        self.run_dir, self.log, self.data_info = Path(run_dir), log, data_info or {}
        self.metrics = MetricsLogger(self.run_dir / "metrics.jsonl")

    def _eval(self) -> dict:
        return evaluate(self.engine.model, self.val_ids, self.cfg.batch_size, self.cfg.seq_len)

    def _save(self, step: int, train_loss: float | None, ev: dict) -> None:
        save_checkpoint(self.run_dir, step, self.engine, self.opt, {
            "run": self.cfg.run_name, "train_loss": train_loss, "val_loss": ev["loss"], "val_ppl": ev["ppl"],
            "val_acc": ev["acc"], "train_config": asdict(self.cfg), "data": self.data_info})

    def train(self, resume: bool = False, until: int | None = None) -> dict:
        """until: detiene el entrenamiento en ese paso sin alterar la planificacion de lr (pausa/reanudacion)."""
        cfg, model = self.cfg, self.engine.model
        self.opt = AdamW(model.named_parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        self.engine.tokenizer.save(self.run_dir / "tokenizer.json")
        start = 0
        if resume and (ck := latest_in_run(self.run_dir)):
            start = load_checkpoint(ck, self.engine, self.opt)["step"]
            self.log(f"Reanudando desde el paso {start} ({ck.name})")
        loader = DataLoader(self.train_ids, cfg.batch_size, cfg.seq_len, cfg.seed)
        tok_per_step = cfg.batch_size * cfg.seq_len
        baseline = unigram_baseline(self.train_ids, self.val_ids, self.engine.config.vocab_size)
        ev0 = self._eval()
        self.log(f"Parametros: {self.engine.n_parameters:,} | train: {len(self.train_ids):,} tok | val: {len(self.val_ids):,} tok")
        self.log(f"Paso {start}: val_loss={ev0['loss']:.4f} (ln V = {np.log(self.engine.config.vocab_size):.4f}) | baseline unigrama={baseline:.4f}")
        t0, cpu0, win_loss, win_n, last_ev, last_train = time.perf_counter(), time.process_time(), 0.0, 0, ev0, None
        history = []
        best_val_loss = float("inf")
        epochs_without_improvement = 0
        end = min(until or cfg.steps, cfg.steps)
        try:
            for step in range(start + 1, end + 1):
                lr = lr_schedule(step, cfg.lr, cfg.min_lr, cfg.warmup_steps, cfg.steps)
                x, y = loader.batch_for_step(step)
                loss, dlogits = cross_entropy(model.forward(x), y)
                model.backward(dlogits)
                gnorm = clip_grad_norm(model.named_parameters(), cfg.grad_clip)
                self.opt.step(lr)
                win_loss += loss
                win_n += 1
                ev_now = None
                if step % cfg.eval_every == 0 or step == end:
                    ev_now = last_ev = self._eval()
                    if ev_now["loss"] < best_val_loss - 1e-4:
                        best_val_loss = ev_now["loss"]
                        epochs_without_improvement = 0
                    else:
                        epochs_without_improvement += 1
                if step % cfg.log_every == 0 or step == end:
                    last_train = win_loss / win_n
                    wall, cpu = time.perf_counter() - t0, time.process_time() - cpu0
                    rec = {"step": step, "epoch": round(step * tok_per_step / len(self.train_ids), 3),
                           "train_loss": last_train, "lr": lr, "grad_norm": gnorm, "elapsed_s": round(wall, 1),
                           "cpu_pct": round(100 * cpu / max(wall, 1e-9)), "rss_mb": process_rss_mb()}
                    if ev_now:
                        rec.update(val_loss=ev_now["loss"], val_ppl=ev_now["ppl"], val_acc=ev_now["acc"])
                    self.metrics.log(rec)
                    history.append(rec)
                    self.log(f"paso {step:5d} | ep {rec['epoch']:6.2f} | train {last_train:.4f}"
                             + (f" | val {ev_now['loss']:.4f} (ppl {ev_now['ppl']:.1f}, acc {ev_now['acc']:.3f})" if ev_now else "")
                             + f" | {wall:6.1f}s | cpu {rec['cpu_pct']}% | rss {rec['rss_mb'] and round(rec['rss_mb'])} MB")
                    win_loss, win_n = 0.0, 0
                if step % cfg.checkpoint_every == 0 or step == end:
                    if ev_now is None:
                        last_ev = self._eval()
                    self._save(step, last_train, last_ev)
                if (cfg.early_stop_patience > 0
                        and epochs_without_improvement >= cfg.early_stop_patience
                        and step >= cfg.warmup_steps):
                    self.log(f"Parada temprana: validacion sin mejora en {cfg.early_stop_patience} evaluaciones.")
                    end = step
                    break
        except MemoryError as e:
            raise TrainingError("Sin memoria durante el entrenamiento: reduce batch_size, seq_len o d_model "
                                "y reanuda con --resume (el ultimo checkpoint esta a salvo).") from e
        return {"run": self.cfg.run_name, "steps": end, "n_parameters": self.engine.n_parameters,
                "initial_val_loss": ev0["loss"], "final_val": last_ev, "unigram_baseline": baseline,
                "elapsed_s": round(time.perf_counter() - t0, 1), "finished_at": utc_now_iso(), "history": history}
