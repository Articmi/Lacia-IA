import sys
from pathlib import Path

# Evita que la carpeta local "datasets/" tape la librería de Hugging Face
root = str(Path(__file__).resolve().parent)
sys.path = [p for p in sys.path if p not in ("", ".", root)]

from datasets import load_dataset

out_path = Path("datasets/general/wikipedia_es_muestra.txt")
target_chars = 2_000_000  # ~2 MB de texto
total = 0

ds = load_dataset("wikimedia/wikipedia", "20231101.es", split="train", streaming=True)

with out_path.open("w", encoding="utf-8") as f:
    for row in ds:
        texto = row["text"].strip()
        if len(texto) < 300:
            continue
        f.write(texto + "\n\n")
        total += len(texto)
        if total >= target_chars:
            break

print(f"Guardado {out_path} con {total:,} caracteres.")