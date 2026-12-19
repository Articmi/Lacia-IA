"""Evalua prompts conversacionales contra un checkpoint Fase 5."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lacia.brain.neural_engine import ModelConfig, NeuralEngine
from lacia.brain.tokenizer import load_tokenizer
from lacia.trainer.checkpoint import load_checkpoint


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--evaluation-set", default="datasets/conversations/eval_fase5.jsonl")
    ap.add_argument("--output", help="Guarda pares referencia/generacion en JSONL")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-k", type=int, default=30)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--max-new", type=int, default=80)
    args = ap.parse_args()

    checkpoint = Path(args.checkpoint)
    if not checkpoint.is_absolute():
        checkpoint = ROOT / checkpoint
    evaluation_set = Path(args.evaluation_set)
    if not evaluation_set.is_absolute():
        evaluation_set = ROOT / evaluation_set
    rows = []
    for line_number, line in enumerate(evaluation_set.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"{evaluation_set}:{line_number}: JSON invalido") from error
        question = str(row.get("usuario", "")).strip()
        reference = str(row.get("referencia", "")).strip()
        if not question or not reference:
            raise ValueError(f"{evaluation_set}:{line_number}: se requieren usuario y referencia")
        rows.append({
            "categoria": str(row.get("categoria", "general")),
            "usuario": question,
            "referencia": reference,
        })
    if not rows:
        raise ValueError(f"El conjunto de evaluacion esta vacio: {evaluation_set}")

    meta = json.loads(checkpoint.with_suffix(".json").read_text(encoding="utf-8"))
    tokenizer = load_tokenizer(checkpoint.parent / "tokenizer.json")
    engine = NeuralEngine(ModelConfig(**meta["model"]), tokenizer)
    load_checkpoint(checkpoint, engine)

    print(f"Checkpoint: {checkpoint.name} | paso {meta['step']}")
    results = []
    for row in rows:
        prompt_text = f"Usuario: {row['usuario']}\nLACIA: "
        output = engine.generate(
            prompt_text,
            max_new=args.max_new,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            seed=1,
            add_bos=True,
        )
        answer = output[len(prompt_text):].strip()
        result = {**row, "generada": answer}
        results.append(result)
        print(f"[{row['categoria']}] {row['usuario']}")
        print(f"Referencia: {row['referencia']}")
        print(f"Generada: {answer or '(sin salida)'}")
    if args.output:
        output_path = Path(args.output)
        if not output_path.is_absolute():
            output_path = ROOT / output_path
        output_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = output_path.with_suffix(output_path.suffix + ".tmp")
        with tmp.open("w", encoding="utf-8", newline="\n") as file:
            for result in results:
                file.write(json.dumps(result, ensure_ascii=False) + "\n")
        tmp.replace(output_path)
        print(f"Resultados guardados en {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
