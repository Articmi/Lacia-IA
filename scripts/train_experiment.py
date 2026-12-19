"""Preentrenamiento experimental de LACIA (Fase 4).

Uso:  python scripts/train_experiment.py [--steps N] [--run-name X] [--resume] [--threads N]
"""
import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lacia.core.config import load_toml  # noqa: E402  (no importa NumPy)
from lacia.perception.hardware import detect_hardware  # noqa: E402
from lacia.perception.resource_manager import select_profile  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int)
    ap.add_argument("--run-name")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--threads", type=int, help="Hilos de BLAS (por defecto, segun el perfil)")
    ap.add_argument("--checkpoint", help="Checkpoint base para afinamiento; conserva su tokenizador y arquitectura")
    ap.add_argument("--corpus", help="Archivo de corpus alternativo")
    ap.add_argument("--tokenizer", choices=("char", "bpe"), default="char",
                    help="Tokenizador para un modelo nuevo; al cargar checkpoint se usa el suyo")
    ap.add_argument("--tokenizer-vocab-size", type=int, default=512,
                    help="Vocabulario objetivo para BPE (incluye tokens especiales)")
    ap.add_argument("--tokenizer-data", nargs="*", default=[],
                    help="Textos adicionales usados solo para aprender el vocabulario BPE")
    ap.add_argument("--root", default=str(ROOT))
    args = ap.parse_args()
    root = Path(args.root)

    cfg = load_toml(root / "config" / "brain.toml")
    hw = detect_hardware(root)
    profile = select_profile(hw.ram_total_mb, hw.logical_cpus)
    threads = str(args.threads or profile.threads)
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = threads  # debe fijarse ANTES de importar NumPy

    from lacia.brain.neural_engine import ModelConfig, NeuralEngine  # noqa: E402
    from lacia.brain.tokenizer import BPETokenizer, CharTokenizer, load_tokenizer  # noqa: E402
    from lacia.trainer.dataset import load_text, sha256_text, split_text  # noqa: E402
    from lacia.trainer.trainer import TrainConfig, Trainer  # noqa: E402
    from lacia.trainer.checkpoint import load_checkpoint  # noqa: E402
    import numpy as np  # noqa: E402

    t = dict(cfg["training"])
    if args.steps:
        t["steps"] = args.steps
    if args.run_name:
        t["run_name"] = args.run_name
    corpus_path = Path(args.corpus) if args.corpus else root / t.pop("corpus")
    t.pop("corpus", None)
    if not corpus_path.is_absolute():
        corpus_path = root / corpus_path
    corpus = load_text(corpus_path)
    tokenizer_sources = []
    val_fraction = t.pop("val_fraction")
    train_txt, val_txt = split_text(corpus, val_fraction)
    if args.checkpoint:
        checkpoint_path = Path(args.checkpoint)
        if not checkpoint_path.is_absolute():
            checkpoint_path = root / checkpoint_path
        if args.tokenizer_data:
            ap.error("--tokenizer-data solo puede usarse al crear un modelo desde cero")
        tok = load_tokenizer(checkpoint_path.parent / "tokenizer.json")
    else:
        tokenizer_text = corpus
        if args.tokenizer_data:
            extra_texts = []
            for item in args.tokenizer_data:
                extra_path = Path(item)
                if not extra_path.is_absolute():
                    extra_path = root / extra_path
                extra_text = load_text(extra_path)
                extra_texts.append(extra_text)
                resolved = extra_path.resolve()
                tokenizer_sources.append({
                    "file": (str(resolved.relative_to(root)).replace("\\", "/")
                             if resolved.is_relative_to(root) else str(resolved)),
                    "sha256": sha256_text(extra_text),
                })
            tokenizer_text += "\n\n" + "\n\n".join(extra_texts)
        if args.tokenizer == "bpe":
            tok = BPETokenizer.from_text(tokenizer_text, vocab_size=args.tokenizer_vocab_size)
        else:
            tok = CharTokenizer.from_text(tokenizer_text)
    engine = NeuralEngine(ModelConfig(vocab_size=tok.vocab_size, **cfg["model"]), tok, seed=t["seed"])
    if args.checkpoint:
        load_checkpoint(checkpoint_path, engine)
        print(f"Checkpoint base: {checkpoint_path.name}")
    train_ids = np.array(tok.encode(train_txt), dtype=np.int64)
    val_ids = np.array(tok.encode(val_txt), dtype=np.int64)
    info = {
        "corpus_sha256": sha256_text(corpus),
        "train_tokens": len(train_ids),
        "val_tokens": len(val_ids),
        "tokenizer_type": tok.to_dict()["type"],
        "tokenizer_vocab_size": tok.vocab_size,
        "tokenizer_sources": tokenizer_sources,
    }

    print(f"Perfil: {profile.name} | hilos BLAS: {threads} | "
          f"tokenizador: {tok.to_dict()['type']} | vocab: {tok.vocab_size}")
    run_dir = root / "models" / "checkpoints" / t["run_name"]
    summary = Trainer(engine, train_ids, val_ids, TrainConfig(**t), run_dir, data_info=info).train(resume=args.resume)

    from lacia.trainer.checkpoint import best_in_run, load_checkpoint  # noqa: E402

    fv = summary["final_val"]
    print("\n=== RESUMEN ===")
    print(f"Parametros: {summary['n_parameters']:,} | tiempo: {summary['elapsed_s']} s")
    print(f"val_loss inicial {summary['initial_val_loss']:.4f} -> final {fv['loss']:.4f} (ppl {fv['ppl']:.1f}, acierto {fv['acc']:.3f})")
    print(f"baseline unigrama: {summary['unigram_baseline']:.4f}")
    best = best_in_run(run_dir)  # el mejor checkpoint se elige por validacion, no por entrenamiento
    meta = load_checkpoint(best, engine)
    print(f"Mejor checkpoint: {best.name} (val_loss {meta['val_loss']:.4f}, ppl {meta['val_ppl']:.1f}, acierto {meta['val_acc']:.3f})")
    summary["best_checkpoint"] = best.name
    print("Muestra del mejor checkpoint (temperatura 0.7):")
    print(engine.generate("La ", max_new=200, temperature=0.7, seed=1))
    (run_dir / "summary.json").write_text(json.dumps({k: v for k, v in summary.items() if k != "history"}, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
