"""Afinamiento conversacional del checkpoint PyTorch externo."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import tokenizers
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lacia.brain.pytorch_model import LaciaGPT  # noqa: E402
from lacia.trainer.conversation import encode_conversation_pairs, split_conversation_pairs  # noqa: E402
from lacia.trainer.dataset import (  # noqa: E402
    limit_conversation_source_share,
    load_conversation_pairs_by_source,
)

MODEL_DIR = ROOT / "models" / "external" / "colab_t4_pretrain_20261219"
DEFAULT_SOURCES = [
    "datasets/conversations/fase5.jsonl",
    "datasets/conversations/oasst1_es_corto.jsonl",
    "datasets/conversations/aya_es.jsonl",
]
PAD_ID, UNK_ID, BOS_ID, EOS_ID = 0, 1, 2, 3


class TokenizerAdapter:
    def __init__(self, tokenizer: Tokenizer):
        self.tokenizer = tokenizer

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text).ids


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", default="pytorch_sft_v1")
    parser.add_argument("--checkpoint", type=Path, default=MODEL_DIR / "best_model.pt")
    parser.add_argument(
        "--tokenizer", type=Path, default=MODEL_DIR / "tokenizer_bpe.json"
    )
    parser.add_argument(
        "--datasets", nargs="*", default=[str(ROOT / path) for path in DEFAULT_SOURCES]
    )
    parser.add_argument(
        "--evaluation",
        type=Path,
        default=ROOT / "datasets" / "conversations" / "eval_fase5.jsonl",
    )
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--max-aya-share", type=float, default=0.25)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--min-lr", type=float, default=2e-6)
    parser.add_argument("--warmup-steps", type=int, default=10)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--eval-every", type=int, default=25)
    parser.add_argument("--early-stop-patience", type=int, default=5)
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    return parser.parse_args()


def read_reserved_evaluation(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"No existe la evaluacion reservada: {path}")
    records = []
    seen = set()
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"{path}:{line_number}: JSON invalido") from error
        question = str(row.get("usuario", "")).strip()
        answer = str(row.get("referencia", "")).strip()
        if not question or not answer:
            raise ValueError(
                f"{path}:{line_number}: se requieren usuario y referencia"
            )
        key = question.casefold()
        if key in seen:
            raise ValueError(f"{path}:{line_number}: pregunta de evaluacion duplicada")
        seen.add(key)
        records.append({
            "categoria": str(row.get("categoria", "")),
            "usuario": question,
            "referencia": answer,
        })
    if not records:
        raise ValueError(f"La evaluacion reservada esta vacia: {path}")
    return records


def collate_examples(examples, pad_id: int, device: torch.device):
    max_length = max(len(example.inputs) for example in examples)
    inputs = torch.full(
        (len(examples), max_length), pad_id, dtype=torch.long, device=device
    )
    targets = torch.full(
        (len(examples), max_length), -100, dtype=torch.long, device=device
    )
    for row, example in enumerate(examples):
        length = len(example.inputs)
        inputs[row, :length] = torch.as_tensor(
            example.inputs.copy(), dtype=torch.long, device=device
        )
        target = torch.as_tensor(
            example.targets.copy(), dtype=torch.long, device=device
        )
        mask = torch.as_tensor(
            example.loss_mask.copy(), dtype=torch.bool, device=device
        )
        targets[row, :length] = torch.where(mask, target, -100)
    return inputs, targets


@torch.inference_mode()
def evaluate_examples(model, examples, batch_size: int, pad_id: int) -> dict:
    model.eval()
    loss_sum = 0.0
    token_count = 0
    correct = 0
    for start in range(0, len(examples), batch_size):
        inputs, targets = collate_examples(
            examples[start:start + batch_size], pad_id, next(model.parameters()).device
        )
        logits = model(inputs)
        loss_sum += F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            targets.reshape(-1),
            ignore_index=-100,
            reduction="sum",
        ).item()
        mask = targets != -100
        token_count += int(mask.sum().item())
        correct += int(((logits.argmax(-1) == targets) & mask).sum().item())
    if token_count == 0:
        raise ValueError("La evaluacion no contiene tokens de respuesta")
    loss = loss_sum / token_count
    return {
        "loss": loss,
        "ppl": math.exp(min(loss, 50.0)),
        "acc": correct / token_count,
        "tokens": token_count,
    }


def generate_answer(
    model,
    tokenizer: Tokenizer,
    question: str,
    device: torch.device,
    max_new_tokens: int,
    seed: int,
) -> str:
    prefix = [BOS_ID, *tokenizer.encode("Usuario: ").ids]
    prefix.extend(tokenizer.encode(question).ids)
    prefix.extend(tokenizer.encode("\nLACIA: ").ids)
    prompt = torch.tensor([prefix], dtype=torch.long, device=device)
    torch.manual_seed(seed)
    generated = model.generate(
        prompt,
        max_new_tokens=max_new_tokens,
        temperature=0.4,
        top_k=10,
        eos_token_id=EOS_ID,
        forbidden_token_ids=(PAD_ID, UNK_ID, BOS_ID),
    )[0, len(prefix):].tolist()
    return tokenizer.decode(generated, skip_special_tokens=True).strip()


def save_state_dict(model, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    state = {name: value.detach().cpu() for name, value in model.state_dict().items()}
    torch.save(state, temporary)
    os.replace(temporary, path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    args = parse_args()
    if args.steps < 1 or args.batch_size < 1 or args.eval_every < 1:
        raise ValueError("steps, batch-size y eval-every deben ser positivos")
    if not 32 <= args.seq_len <= 384:
        raise ValueError("seq-len debe estar entre 32 y 384")
    if not 0.0 < args.val_fraction < 1.0:
        raise ValueError("val-fraction debe estar entre 0 y 1")
    if not 0.0 < args.max_aya_share <= 1.0:
        raise ValueError("max-aya-share debe estar en (0, 1]")
    if args.threads < 1:
        raise ValueError("threads debe ser positivo")
    if args.early_stop_patience < 0:
        raise ValueError("early-stop-patience no puede ser negativo")
    if args.lr <= 0 or args.min_lr < 0 or args.min_lr > args.lr:
        raise ValueError("Se requiere lr > 0 y 0 <= min-lr <= lr")
    if args.warmup_steps < 0:
        raise ValueError("warmup-steps no puede ser negativo")
    if Path(args.run_name).name != args.run_name:
        raise ValueError("run-name debe ser un nombre simple, no una ruta")

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Se solicito CUDA, pero no hay una GPU CUDA disponible")
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available() else
        "cpu" if args.device == "auto" else args.device
    )
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    checkpoint = args.checkpoint.resolve()
    tokenizer_path = args.tokenizer.resolve()
    evaluation_path = args.evaluation.resolve()
    sources = [Path(path).resolve() for path in args.datasets]
    for path in (checkpoint, tokenizer_path):
        if not path.is_file():
            raise FileNotFoundError(f"No existe el archivo requerido: {path}")

    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    for token, expected_id in (
        ("<pad>", PAD_ID), ("<unk>", UNK_ID), ("<bos>", BOS_ID), ("<eos>", EOS_ID)
    ):
        if tokenizer.token_to_id(token) != expected_id:
            raise ValueError(f"El tokenizador no coincide: {token} debe tener id {expected_id}")
    if tokenizer.get_vocab_size() != 8192:
        raise ValueError("El checkpoint requiere el vocabulario BPE de 8192 tokens")

    groups = load_conversation_pairs_by_source(sources)
    pairs, source_counts = limit_conversation_source_share(
        groups, "CohereLabs/aya_collection", args.max_aya_share, args.seed
    )
    evaluation_records = read_reserved_evaluation(evaluation_path)
    reserved_questions = {item["usuario"].casefold() for item in evaluation_records}
    overlap = reserved_questions & {question.casefold() for question, _ in pairs}
    if overlap:
        raise ValueError(
            f"Hay {len(overlap)} preguntas de evaluacion tambien presentes en entrenamiento"
        )

    train_pairs, val_pairs = split_conversation_pairs(
        pairs, args.val_fraction, args.seed
    )
    adapter = TokenizerAdapter(tokenizer)
    train_examples, dropped_train = encode_conversation_pairs(
        train_pairs, adapter, args.seq_len
    )
    val_examples, dropped_val = encode_conversation_pairs(
        val_pairs, adapter, args.seq_len
    )
    reserved_pairs = [
        (item["usuario"], item["referencia"]) for item in evaluation_records
    ]
    reserved_examples, dropped_reserved = encode_conversation_pairs(
        reserved_pairs, adapter, args.seq_len
    )

    run_dir = ROOT / "models" / "checkpoints" / args.run_name
    if run_dir.exists():
        raise FileExistsError(f"El directorio de corrida ya existe: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=False)
    shutil.copy2(tokenizer_path, run_dir / "tokenizer_bpe.json")

    model = LaciaGPT(tokenizer.get_vocab_size()).to(device)
    state_dict = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    print(f"Dispositivo: {device} | hilos CPU: {args.threads}")
    print(f"Modelo: {sum(p.numel() for p in model.parameters()):,} parametros")
    print(f"Base: {checkpoint.name} | vocabulario BPE: {tokenizer.get_vocab_size()}")
    print(
        f"Pares: {len(pairs)} total | fuentes: {json.dumps(source_counts, ensure_ascii=False)}"
    )
    print(
        f"Ejemplos: {len(train_examples)} train / {len(val_examples)} validacion; "
        f"reservados: {len(reserved_examples)}"
    )
    print(
        f"Descartados por tokens desconocidos: train={dropped_train}, "
        f"val={dropped_val}, evaluacion={dropped_reserved}"
    )

    initial_val = evaluate_examples(model, val_examples, args.batch_size, PAD_ID)
    initial_reserved = evaluate_examples(
        model, reserved_examples, args.batch_size, PAD_ID
    )
    print(
        f"Paso 0: val_loss_resp={initial_val['loss']:.4f} "
        f"(ppl {initial_val['ppl']:.2f}); "
        f"eval reservada={initial_reserved['loss']:.4f}"
    )
    best_loss = initial_val["loss"]
    best_step = 0
    save_state_dict(model, run_dir / "best_model.pt")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, betas=(0.9, 0.95),
        weight_decay=args.weight_decay
    )
    train_rng = random.Random(args.seed)
    history = []
    losses = []
    evaluations_without_improvement = 0
    started = time.perf_counter()
    final_step = args.steps

    with (run_dir / "metrics.jsonl").open("w", encoding="utf-8") as metrics:
        metrics.write(json.dumps({
            "step": 0, "val_loss": initial_val["loss"],
            "reserved_loss": initial_reserved["loss"],
        }) + "\n")
        for step in range(1, args.steps + 1):
            if step <= args.warmup_steps and args.warmup_steps:
                lr = args.lr * step / args.warmup_steps
            else:
                progress = (step - args.warmup_steps) / max(
                    1, args.steps - args.warmup_steps
                )
                lr = args.min_lr + 0.5 * (args.lr - args.min_lr) * (
                    1.0 + math.cos(math.pi * min(progress, 1.0))
                )
            for group in optimizer.param_groups:
                group["lr"] = lr

            model.train()
            batch = train_rng.choices(train_examples, k=args.batch_size)
            inputs, targets = collate_examples(batch, PAD_ID, device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=-100,
            )
            if not torch.isfinite(loss):
                raise RuntimeError(f"Perdida no finita en el paso {step}")
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.item()))

            if step % args.eval_every != 0 and step != args.steps:
                continue
            validation = evaluate_examples(
                model, val_examples, args.batch_size, PAD_ID
            )
            improved = validation["loss"] < best_loss - 1e-4
            if improved:
                best_loss = validation["loss"]
                best_step = step
                evaluations_without_improvement = 0
                save_state_dict(model, run_dir / "best_model.pt")
            else:
                evaluations_without_improvement += 1

            record = {
                "step": step,
                "train_loss": sum(losses) / len(losses),
                "val_loss": validation["loss"],
                "val_ppl": validation["ppl"],
                "val_acc": validation["acc"],
                "lr": lr,
                "grad_norm": float(grad_norm.item()),
                "improved": improved,
            }
            history.append(record)
            metrics.write(json.dumps(record) + "\n")
            metrics.flush()
            print(
                f"paso {step:4d} | train_resp {record['train_loss']:.4f} | "
                f"val_resp {validation['loss']:.4f} "
                f"(ppl {validation['ppl']:.2f}, acc {validation['acc']:.3f}) | "
                f"lr {lr:.2e} | {time.perf_counter() - started:.1f}s"
            )
            losses.clear()

            if (
                args.early_stop_patience > 0
                and evaluations_without_improvement >= args.early_stop_patience
            ):
                print("Parada temprana: validacion sin mejora.")
                final_step = step
                break

    best_state = torch.load(
        run_dir / "best_model.pt", map_location=device, weights_only=True
    )
    model.load_state_dict(best_state, strict=True)
    final_val = evaluate_examples(model, val_examples, args.batch_size, PAD_ID)
    final_reserved = evaluate_examples(
        model, reserved_examples, args.batch_size, PAD_ID
    )

    qualitative = []
    for item in evaluation_records[:5]:
        base_reply = generate_answer(
            model, tokenizer, item["usuario"], device,
            args.max_new_tokens, args.seed
        )
        qualitative.append({
            "categoria": item["categoria"],
            "usuario": item["usuario"],
            "referencia": item["referencia"],
            "generacion": base_reply,
        })
    with (run_dir / "evaluation.jsonl").open("w", encoding="utf-8") as output:
        for record in qualitative:
            output.write(json.dumps(record, ensure_ascii=False) + "\n")

    summary = {
        "run": args.run_name,
        "base_checkpoint": str(checkpoint),
        "tokenizer": str(tokenizer_path),
        "tokenizer_vocab_size": tokenizer.get_vocab_size(),
        "model": {
            "block_size": 384, "d_model": 384, "n_heads": 6, "n_layers": 8,
            "dropout": 0.1,
        },
        "training": {
            "steps_requested": args.steps,
            "steps_completed": final_step,
            "best_step": best_step,
            "batch_size": args.batch_size,
            "seq_len": args.seq_len,
            "learning_rate": args.lr,
            "max_aya_share": args.max_aya_share,
            "seed": args.seed,
            "device": str(device),
            "torch_version": torch.__version__,
            "tokenizers_version": tokenizers.__version__,
        },
        "data": {
            "train_pairs": len(train_pairs),
            "val_pairs": len(val_pairs),
            "source_counts": source_counts,
            "dropped_unknown": {
                "train": dropped_train, "validation": dropped_val,
                "reserved_evaluation": dropped_reserved,
            },
            "source_sha256": {str(path): sha256_file(path) for path in sources},
            "reserved_evaluation": str(evaluation_path),
            "reserved_evaluation_sha256": sha256_file(evaluation_path),
            "objective": "assistant_response_only",
        },
        "initial_validation": initial_val,
        "final_validation": final_val,
        "initial_reserved_evaluation": initial_reserved,
        "final_reserved_evaluation": final_reserved,
        "history": history,
        "qualitative_samples": len(qualitative),
        "elapsed_seconds": round(time.perf_counter() - started, 1),
    }
    summary_path = run_dir / "summary.json"
    temporary_summary = summary_path.with_suffix(".json.tmp")
    temporary_summary.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    os.replace(temporary_summary, summary_path)
    print(
        f"Mejor checkpoint: {run_dir / 'best_model.pt'} | paso {best_step} | "
        f"val_loss {best_loss:.4f}"
    )
    print(
        f"Evaluacion reservada: loss {initial_reserved['loss']:.4f} -> "
        f"{final_reserved['loss']:.4f}"
    )
    print(f"Resultados cualitativos: {run_dir / 'evaluation.jsonl'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
