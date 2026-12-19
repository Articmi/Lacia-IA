"""Genera texto con el checkpoint PyTorch externo entrenado en Colab."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch
from tokenizers import Tokenizer

from lacia.brain.pytorch_model import LaciaGPT  # noqa: E402

MODEL_DIR = ROOT / "models" / "external" / "colab_t4_pretrain_20261219"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=MODEL_DIR / "best_model.pt")
    parser.add_argument(
        "--tokenizer", type=Path, default=MODEL_DIR / "tokenizer_bpe.json"
    )
    parser.add_argument(
        "--prompt", default="La inteligencia artificial es "
    )
    parser.add_argument("--max-new-tokens", type=int, default=80)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"No existe el checkpoint: {args.checkpoint}")
    if not args.tokenizer.is_file():
        raise FileNotFoundError(f"No existe el tokenizador: {args.tokenizer}")

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Se solicito CUDA, pero no hay una GPU CUDA disponible")
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available() else
        "cpu" if args.device == "auto" else args.device
    )
    if device.type == "cuda":
        print(f"Usando GPU: {torch.cuda.get_device_name(device)}")
    else:
        print("Usando CPU")

    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    model = LaciaGPT(tokenizer.get_vocab_size()).to(device)
    state_dict = torch.load(
        args.checkpoint, map_location=device, weights_only=True
    )
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    input_ids = tokenizer.encode(args.prompt).ids
    if not input_ids:
        raise ValueError("El prompt no produjo tokens")
    prompt = torch.tensor([input_ids], dtype=torch.long, device=device)
    generated = model.generate(
        prompt,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
    )[0].tolist()
    print(tokenizer.decode(generated))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
