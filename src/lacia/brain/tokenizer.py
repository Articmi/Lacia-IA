"""Tokenizadores propios de caracteres y BPE."""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Protocol

SPECIALS = ["<pad>", "<unk>", "<bos>", "<eos>"]
PAD, UNK, BOS, EOS = range(4)
_PRETOKENIZER = re.compile(r"\s+|[^\W_]+|_+|[^\w\s]", re.UNICODE)


class Tokenizer(Protocol):
    @property
    def vocab_size(self) -> int: ...

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]: ...

    def decode(self, ids, skip_special: bool = True) -> str: ...

    def fingerprint(self) -> str: ...

    def save(self, path: Path | str) -> None: ...


class CharTokenizer:
    def __init__(self, chars: list[str] | None = None):
        self.itos: list[str] = list(SPECIALS) + list(chars or [])
        self.stoi: dict[str, int] = {c: i for i, c in enumerate(self.itos)}

    @classmethod
    def from_text(cls, text: str) -> "CharTokenizer":
        return cls(sorted(set(text)))

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        ids = [self.stoi.get(c, UNK) for c in text]
        return ([BOS] if add_bos else []) + ids + ([EOS] if add_eos else [])

    def decode(self, ids, skip_special: bool = True) -> str:
        out = []
        for i in ids:
            i = int(i)
            if not 0 <= i < len(self.itos):
                continue
            if skip_special and i < len(SPECIALS):
                continue
            out.append(self.itos[i])
        return "".join(out)

    def extend(self, text: str) -> list[str]:
        """Anade solo caracteres nuevos al final: los ids existentes NO cambian.
        Cambiar el vocabulario cambia la forma del modelo: requiere nueva version del cerebro."""
        added = sorted(c for c in set(text) if c not in self.stoi)
        for c in added:
            self.stoi[c] = len(self.itos)
            self.itos.append(c)
        return added

    def to_dict(self) -> dict:
        return {"type": "char", "version": 1, "specials": SPECIALS, "chars": self.itos[len(SPECIALS):]}

    def fingerprint(self) -> str:
        raw = json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    def save(self, path: Path | str) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: Path | str) -> "CharTokenizer":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        if d.get("specials") != SPECIALS:
            raise ValueError("Tokens especiales incompatibles")
        if d.get("type", "char") != "char":
            raise ValueError("El archivo no contiene un tokenizador de caracteres")
        return cls(d["chars"])


class BPETokenizer:
    """BPE a nivel de caracteres, con fusiones aprendidas por frecuencia."""

    def __init__(self, chars: list[str], merges: list[tuple[int, int]]):
        if len(set(chars)) != len(chars):
            raise ValueError("El vocabulario BPE contiene caracteres duplicados")
        self.chars = list(chars)
        self.pieces = list(SPECIALS) + self.chars
        self.char_to_id = {char: i + len(SPECIALS) for i, char in enumerate(self.chars)}
        self.merges: list[tuple[int, int]] = []
        self._merge_to_id: dict[tuple[int, int], int] = {}
        for pair in merges:
            left, right = pair
            if not (len(SPECIALS) <= left < len(self.pieces)
                    and len(SPECIALS) <= right < len(self.pieces)):
                raise ValueError("La fusion BPE referencia un token inexistente o especial")
            token_id = len(self.pieces)
            self.merges.append((left, right))
            self._merge_to_id[(left, right)] = token_id
            self.pieces.append(self.pieces[left] + self.pieces[right])

    @classmethod
    def from_text(cls, text: str, vocab_size: int = 512,
                  min_frequency: int = 2) -> "BPETokenizer":
        if not text:
            raise ValueError("El corpus para entrenar BPE no puede estar vacio")
        if vocab_size < 1 or min_frequency < 1:
            raise ValueError("vocab_size y min_frequency deben ser positivos")
        chars = sorted(set(text))
        initial_size = len(SPECIALS) + len(chars)
        if vocab_size < initial_size:
            raise ValueError(
                f"vocab_size ({vocab_size}) es menor que los {initial_size} "
                "tokens especiales y caracteres requeridos"
            )
        char_to_id = {char: i + len(SPECIALS) for i, char in enumerate(chars)}
        word_counts: Counter[tuple[int, ...]] = Counter()
        for match in _PRETOKENIZER.finditer(text):
            word_counts[tuple(char_to_id[char] for char in match.group())] += 1

        merges: list[tuple[int, int]] = []
        pieces = list(SPECIALS) + chars
        while len(pieces) < vocab_size:
            pair_counts: Counter[tuple[int, int]] = Counter()
            for symbols, frequency in word_counts.items():
                for pair in zip(symbols, symbols[1:]):
                    pair_counts[pair] += frequency
            if not pair_counts:
                break
            pair = max(pair_counts, key=lambda item: (pair_counts[item], item))
            if pair_counts[pair] < min_frequency:
                break

            new_id = len(pieces)
            merges.append(pair)
            pieces.append(pieces[pair[0]] + pieces[pair[1]])
            next_counts: Counter[tuple[int, ...]] = Counter()
            for symbols, frequency in word_counts.items():
                merged: list[int] = []
                index = 0
                while index < len(symbols):
                    if (index + 1 < len(symbols)
                            and (symbols[index], symbols[index + 1]) == pair):
                        merged.append(new_id)
                        index += 2
                    else:
                        merged.append(symbols[index])
                        index += 1
                next_counts[tuple(merged)] += frequency
            word_counts = next_counts
        return cls(chars, merges)

    @classmethod
    def from_dict(cls, data: dict) -> "BPETokenizer":
        if data.get("type") != "bpe" or data.get("version") != 1:
            raise ValueError("Formato o version BPE incompatibles")
        if data.get("specials") != SPECIALS:
            raise ValueError("Tokens especiales incompatibles")
        try:
            chars = data["chars"]
            merges = [tuple(pair) for pair in data["merges"]]
            if not all(isinstance(char, str) and len(char) == 1 for char in chars):
                raise ValueError("Caracteres base BPE invalidos")
            if not all(len(pair) == 2 and all(isinstance(token, int) for token in pair)
                       for pair in merges):
                raise ValueError("Fusiones BPE invalidas")
        except (KeyError, TypeError) as error:
            raise ValueError("Datos del tokenizador BPE invalidos") from error
        return cls(chars, merges)

    @property
    def vocab_size(self) -> int:
        return len(self.pieces)

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        ids = [BOS] if add_bos else []
        segment_cache: dict[str, list[int]] = {}
        for match in _PRETOKENIZER.finditer(text):
            segment = match.group()
            symbols = segment_cache.get(segment)
            if symbols is None:
                symbols = [self.char_to_id.get(char, UNK) for char in segment]
                for pair in self.merges:
                    merged: list[int] = []
                    index = 0
                    while index < len(symbols):
                        if (index + 1 < len(symbols)
                                and (symbols[index], symbols[index + 1]) == pair):
                            merged.append(self._merge_to_id[pair])
                            index += 2
                        else:
                            merged.append(symbols[index])
                            index += 1
                    symbols = merged
                segment_cache[segment] = symbols
            ids.extend(symbols)
        if add_eos:
            ids.append(EOS)
        return ids

    def decode(self, ids, skip_special: bool = True) -> str:
        output = []
        for token_id in ids:
            token_id = int(token_id)
            if not 0 <= token_id < len(self.pieces):
                continue
            if skip_special and token_id < len(SPECIALS):
                continue
            output.append(self.pieces[token_id])
        return "".join(output)

    def to_dict(self) -> dict:
        return {
            "type": "bpe",
            "version": 1,
            "specials": SPECIALS,
            "chars": self.chars,
            "merges": [list(pair) for pair in self.merges],
        }

    def fingerprint(self) -> str:
        raw = json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    def save(self, path: Path | str) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=1), encoding="utf-8")


def load_tokenizer(path: Path | str) -> Tokenizer:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("type", "char") == "bpe":
        return BPETokenizer.from_dict(data)
    if data.get("type", "char") == "char":
        if data.get("specials") != SPECIALS:
            raise ValueError("Tokens especiales incompatibles")
        return CharTokenizer(data["chars"])
    raise ValueError(f"Tipo de tokenizador desconocido: {data.get('type')}")
