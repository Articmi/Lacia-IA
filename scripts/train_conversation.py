"""Afinamiento conversacional con perdida solo en las respuestas."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lacia.perception.hardware import detect_hardware
from lacia.perception.resource_manager import select_profile


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", default="fase5_sft")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seq-len", type=int, default=128)
    ap.add_argument("--val-fraction", type=float, default=0.15)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--min-lr", type=float, default=5e-5)
    ap.add_argument("--warmup-steps", type=int, default=20)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--early-stop-patience", type=int, default=3)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--threads", type=int)
    ap.add_argument("--max-aya-share", type=float, default=0.25,
                    help="Proporcion maxima de Aya en el total (1 desactiva el limite)")
    ap.add_argument("--common-tokenizer-checkpoint",
                    help="Filtra pares al vocabulario de este checkpoint para comparar tokenizadores")
    ap.add_argument("--checkpoint", default="models/checkpoints/fase4_v2/ckpt_0001500.npz")
    ap.add_argument("--datasets", nargs="*", default=[
        "datasets/conversations/fase5.jsonl",
        "datasets/conversations/oasst1_es_corto.jsonl",
        "datasets/conversations/aya_es.jsonl",
    ])
    ap.add_argument("--root", default=str(ROOT))
    args = ap.parse_args()
    if args.steps < 1 or args.batch_size < 1 or args.eval_every < 1:
        ap.error("steps, batch-size y eval-every deben ser positivos")
    if not 0.0 < args.max_aya_share <= 1.0:
        ap.error("max-aya-share debe estar en (0, 1]")
    root = Path(args.root).resolve()
    checkpoint = Path(args.checkpoint)
    if not checkpoint.is_absolute():
        checkpoint = root / checkpoint
    sources = [Path(p) if Path(p).is_absolute() else root / p for p in args.datasets]

    hardware = detect_hardware(root)
    profile = select_profile(hardware.ram_total_mb, hardware.logical_cpus)
    threads = str(args.threads or profile.threads)
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[variable] = threads

    from lacia.brain.neural_engine import ModelConfig, NeuralEngine
    from lacia.brain.tokenizer import CharTokenizer, load_tokenizer
    from lacia.trainer.checkpoint import best_in_run, list_checkpoints, load_checkpoint
    from lacia.trainer.conversation import (
        ConversationTrainer,
        encode_conversation_pairs,
        filter_pairs_to_tokenizer,
        split_conversation_pairs,
    )
    from lacia.trainer.dataset import (
        limit_conversation_source_share,
        load_conversation_pairs_by_source,
    )
    from lacia.trainer.trainer import TrainConfig

    metadata = json.loads(checkpoint.with_suffix(".json").read_text(encoding="utf-8"))
    base_config = dict(metadata["model"])
    if args.seq_len < base_config["max_seq_len"]:
        raise ValueError("seq-len debe ser igual o mayor que el contexto del checkpoint base")
    base_config["max_seq_len"] = args.seq_len
    tokenizer = load_tokenizer(checkpoint.parent / "tokenizer.json")
    engine = NeuralEngine(ModelConfig(**base_config), tokenizer, seed=args.seed)
    load_checkpoint(checkpoint, engine, allow_seq_len_extension=True)

    pairs_by_source = load_conversation_pairs_by_source(sources)
    common_vocab_dropped = {}
    if args.common_tokenizer_checkpoint:
        common_checkpoint = Path(args.common_tokenizer_checkpoint)
        if not common_checkpoint.is_absolute():
            common_checkpoint = root / common_checkpoint
        common_tokenizer = CharTokenizer.load(
            common_checkpoint.parent / "tokenizer.json"
        )
        for source, source_pairs in pairs_by_source.items():
            pairs_by_source[source], common_vocab_dropped[source] = (
                filter_pairs_to_tokenizer(source_pairs, common_tokenizer)
            )
    pairs, source_counts = limit_conversation_source_share(
        pairs_by_source,
        "CohereLabs/aya_collection",
        args.max_aya_share,
        args.seed,
    )
    train_pairs, val_pairs = split_conversation_pairs(pairs, args.val_fraction, args.seed)
    train_examples, dropped_train = encode_conversation_pairs(train_pairs, tokenizer, args.seq_len)
    val_examples, dropped_val = encode_conversation_pairs(val_pairs, tokenizer, args.seq_len)
    cfg = TrainConfig(
        run_name=args.run_name,
        steps=args.steps,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        lr=args.lr,
        min_lr=args.min_lr,
        warmup_steps=args.warmup_steps,
        eval_every=args.eval_every,
        checkpoint_every=args.eval_every,
        log_every=max(1, args.eval_every // 2),
        seed=args.seed,
        early_stop_patience=args.early_stop_patience,
    )
    data_info = {
        "objective": "assistant_response_only",
        "train_pairs": len(train_pairs),
        "val_pairs": len(val_pairs),
        "source_pairs": source_counts,
        "max_aya_share": args.max_aya_share,
        "common_tokenizer_checkpoint": (
            str(common_checkpoint.resolve()) if args.common_tokenizer_checkpoint else None
        ),
        "common_vocab_dropped": common_vocab_dropped,
        "skipped_unknown_train": dropped_train,
        "skipped_unknown_val": dropped_val,
        "sources": [
            {"file": (str(path.resolve().relative_to(root)).replace("\\", "/")
                      if path.resolve().is_relative_to(root) else str(path.resolve())),
             "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            for path in sources
        ],
    }
    print(f"Perfil: {profile.name} | hilos BLAS: {threads} | contexto: {args.seq_len}")
    print(f"Base: {checkpoint.name} | vocabulario: {tokenizer.vocab_size} | pares: {len(pairs)}")
    print(f"Pares por fuente tras el limite: {json.dumps(source_counts, ensure_ascii=False)}")
    if args.common_tokenizer_checkpoint:
        print(f"Pares descartados fuera del vocabulario comun: "
              f"{json.dumps(common_vocab_dropped, ensure_ascii=False)}")
    print(f"Pares descartados por tokens desconocidos: train={dropped_train}, val={dropped_val}")
    run_dir = root / "models" / "checkpoints" / args.run_name
    if list_checkpoints(run_dir):
        raise FileExistsError(f"La corrida {args.run_name} ya tiene checkpoints; usa otro --run-name")
    summary = ConversationTrainer(
        engine, train_examples, val_examples, cfg, run_dir, data_info=data_info
    ).train()

    best = best_in_run(run_dir)
    if best is None:
        raise RuntimeError("No se guardo ningun checkpoint de afinamiento")
    best_meta = load_checkpoint(best, engine)
    summary["best_checkpoint"] = best.name
    summary["best_val_loss"] = best_meta["val_loss"]
    output = run_dir / "summary.json"
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Mejor checkpoint: {best.name} | val_loss respuesta={best_meta['val_loss']:.4f}")
    for question in ("¿Cómo te llamas?", "¿Quién eres?", "Hola"):
        prompt = f"Usuario: {question}\nLACIA: "
        print(f"{question}\n-> {engine.generate(prompt, max_new=80, temperature=0.4, top_k=10, seed=1, add_bos=True)[len(prompt):].strip()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
