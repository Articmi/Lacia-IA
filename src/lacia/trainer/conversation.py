"""Entrenamiento supervisado de turnos con perdida solo en las respuestas."""
from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from lacia.core.config import utc_now_iso
from lacia.brain.backpropagation import clip_grad_norm
from lacia.brain.loss import masked_cross_entropy
from lacia.brain.optimizer import AdamW, lr_schedule
from lacia.brain.tokenizer import BOS, EOS, PAD, UNK
from lacia.trainer.checkpoint import save_checkpoint
from lacia.trainer.metrics import MetricsLogger
from lacia.trainer.trainer import TrainConfig


@dataclass
class ConversationExample:
    inputs: np.ndarray
    targets: np.ndarray
    loss_mask: np.ndarray


def split_conversation_pairs(pairs: list[tuple[str, str]], val_fraction: float = 0.15,
                             seed: int = 0) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction debe estar entre 0 y 1")
    if len(pairs) < 2:
        raise ValueError("Se requieren al menos dos pares para separar entrenamiento y validacion")
    indices = list(range(len(pairs)))
    random.Random(seed).shuffle(indices)
    n_val = min(len(pairs) - 1, max(1, round(len(pairs) * val_fraction)))
    val_indices = set(indices[:n_val])
    train = [pair for i, pair in enumerate(pairs) if i not in val_indices]
    val = [pair for i, pair in enumerate(pairs) if i in val_indices]
    return train, val


def filter_pairs_to_tokenizer(
    pairs: list[tuple[str, str]],
    tokenizer,
) -> tuple[list[tuple[str, str]], int]:
    """Keep only pairs fully representable by a tokenizer."""
    accepted = []
    skipped = 0
    for question, answer in pairs:
        if UNK in tokenizer.encode(question) or UNK in tokenizer.encode(answer):
            skipped += 1
            continue
        accepted.append((question, answer))
    return accepted, skipped


def encode_conversation_pairs(pairs: list[tuple[str, str]], tokenizer,
                              max_seq_len: int) -> tuple[list[ConversationExample], int]:
    if max_seq_len < 32:
        raise ValueError("max_seq_len debe ser al menos 32 para turnos conversacionales")
    role_prefix = tokenizer.encode("Usuario: ")
    role_suffix = tokenizer.encode("\nLACIA: ")
    if UNK in role_prefix or UNK in role_suffix:
        raise ValueError("El vocabulario base no incluye los marcadores de turno")
    max_total = max_seq_len + 1
    fixed_prefix_len = 1 + len(role_prefix) + len(role_suffix)
    answer_budget = min(max_seq_len // 2, max_total - fixed_prefix_len - 2)
    question_budget = max_total - fixed_prefix_len - answer_budget - 1
    examples: list[ConversationExample] = []
    skipped_unknown = 0

    for question, answer in pairs:
        question_ids = tokenizer.encode(question)
        answer_ids = tokenizer.encode(answer)
        if UNK in question_ids or UNK in answer_ids:
            skipped_unknown += 1
            continue
        if not question_ids or not answer_ids:
            continue
        question_ids = question_ids[-question_budget:]
        prefix = [BOS, *role_prefix, *question_ids, *role_suffix]
        available_answer = max_total - len(prefix) - 1
        answer_ids = answer_ids[:min(answer_budget, available_answer)]
        if not answer_ids:
            continue
        full = np.asarray([*prefix, *answer_ids, EOS], dtype=np.int64)
        targets = full[1:]
        loss_mask = np.zeros(targets.shape, dtype=bool)
        loss_mask[len(prefix) - 1:] = True
        examples.append(ConversationExample(full[:-1], targets, loss_mask))

    if not examples:
        raise ValueError("No quedaron pares conversacionales compatibles con el tokenizador")
    return examples, skipped_unknown


def collate_conversation_examples(examples: list[ConversationExample]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not examples:
        raise ValueError("El lote conversacional no puede estar vacio")
    max_len = max(len(example.inputs) for example in examples)
    inputs = np.full((len(examples), max_len), PAD, dtype=np.int64)
    targets = np.full((len(examples), max_len), PAD, dtype=np.int64)
    masks = np.zeros((len(examples), max_len), dtype=bool)
    for row, example in enumerate(examples):
        length = len(example.inputs)
        inputs[row, :length] = example.inputs
        targets[row, :length] = example.targets
        masks[row, :length] = example.loss_mask
    return inputs, targets, masks


def evaluate_conversation(model, examples: list[ConversationExample], batch_size: int) -> dict:
    total_loss = 0.0
    total_tokens = 0
    correct = 0
    for start in range(0, len(examples), batch_size):
        batch = examples[start:start + batch_size]
        inputs, targets, mask = collate_conversation_examples(batch)
        logits = model.forward(inputs)
        loss, _ = masked_cross_entropy(logits, targets, mask)
        count = int(mask.sum())
        total_loss += loss * count
        total_tokens += count
        correct += int(((logits.argmax(-1) == targets) & mask).sum())
    loss = total_loss / total_tokens
    return {"loss": loss, "ppl": float(np.exp(min(loss, 50))), "acc": correct / total_tokens,
            "tokens": total_tokens}


class ConversationTrainer:
    def __init__(self, engine, train_examples: list[ConversationExample],
                 val_examples: list[ConversationExample], cfg: TrainConfig,
                 run_dir: Path, data_info: dict | None = None, log=print):
        if cfg.seq_len > engine.config.max_seq_len:
            raise ValueError("seq_len mayor que max_seq_len del modelo")
        if not train_examples or not val_examples:
            raise ValueError("Se requieren ejemplos de entrenamiento y validacion")
        self.engine = engine
        self.train_examples = train_examples
        self.val_examples = val_examples
        self.cfg = cfg
        self.run_dir = Path(run_dir)
        self.data_info = data_info or {}
        self.log = log
        self.metrics = MetricsLogger(self.run_dir / "metrics.jsonl")

    def train(self) -> dict:
        cfg = self.cfg
        model = self.engine.model
        optimizer = AdamW(model.named_parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.engine.tokenizer.save(self.run_dir / "tokenizer.json")
        initial = evaluate_conversation(model, self.val_examples, cfg.batch_size)
        save_checkpoint(self.run_dir, 0, self.engine, optimizer, {
            "run": cfg.run_name, "train_loss": None, "val_loss": initial["loss"],
            "val_ppl": initial["ppl"], "val_acc": initial["acc"],
            "train_config": cfg.__dict__, "data": self.data_info, "objective": "assistant_response_only",
        })
        self.log(f"Ejemplos: {len(self.train_examples)} train / {len(self.val_examples)} validacion")
        self.log(f"Paso 0: val_loss_respuesta={initial['loss']:.4f}, ppl={initial['ppl']:.2f}")

        best_loss = initial["loss"]
        patience = 0
        history: list[dict] = []
        total_steps = cfg.steps
        for step in range(1, total_steps + 1):
            batch_rng = np.random.default_rng([cfg.seed, step])
            indexes = batch_rng.integers(0, len(self.train_examples), size=cfg.batch_size)
            batch = [self.train_examples[int(i)] for i in indexes]
            inputs, targets, mask = collate_conversation_examples(batch)
            loss, dlogits = masked_cross_entropy(model.forward(inputs), targets, mask)
            model.backward(dlogits)
            grad_norm = clip_grad_norm(model.named_parameters(), cfg.grad_clip)
            lr = lr_schedule(step, cfg.lr, cfg.min_lr, cfg.warmup_steps, cfg.steps)
            optimizer.step(lr)

            ev = None
            if step % cfg.eval_every == 0 or step == total_steps:
                ev = evaluate_conversation(model, self.val_examples, cfg.batch_size)
                if ev["loss"] < best_loss - 1e-4:
                    best_loss = ev["loss"]
                    patience = 0
                else:
                    patience += 1

            if step % cfg.log_every == 0 or step == total_steps:
                rec = {"step": step, "train_loss": loss, "lr": lr, "grad_norm": grad_norm}
                if ev is not None:
                    rec.update(val_loss=ev["loss"], val_ppl=ev["ppl"], val_acc=ev["acc"])
                self.metrics.log(rec)
                history.append(rec)
                self.log(f"paso {step:5d} | train_resp {loss:.4f}"
                         + (f" | val_resp {ev['loss']:.4f} (ppl {ev['ppl']:.2f}, acc {ev['acc']:.3f})" if ev else ""))

            should_stop = cfg.early_stop_patience > 0 and patience >= cfg.early_stop_patience
            if ev is not None or step % cfg.checkpoint_every == 0 or step == total_steps or should_stop:
                if ev is None:
                    ev = evaluate_conversation(model, self.val_examples, cfg.batch_size)
                save_checkpoint(self.run_dir, step, self.engine, optimizer, {
                    "run": cfg.run_name, "train_loss": loss, "val_loss": ev["loss"],
                    "val_ppl": ev["ppl"], "val_acc": ev["acc"], "train_config": cfg.__dict__,
                    "data": self.data_info, "objective": "assistant_response_only",
                })

            if should_stop:
                self.log(f"Parada temprana: validacion sin mejora en {patience} evaluaciones.")
                total_steps = step
                break

        final = evaluate_conversation(model, self.val_examples, cfg.batch_size)
        return {"run": cfg.run_name, "steps": total_steps, "initial_val": initial,
                "final_val": final, "best_val_loss": best_loss, "history": history,
                "finished_at": utc_now_iso()}
