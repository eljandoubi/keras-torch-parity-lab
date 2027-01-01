"""ZINC250k as SELFIES symbols: vocabulary, seeded split and padded rows."""

import json
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import selfies

PAD, BOS, EOS, UNK = 0, 1, 2, 3
SPECIALS = ("<pad>", "<bos>", "<eos>", "<unk>")
SYMBOL = re.compile(r"\[[^\]]*\]|\.")


def selfies_symbols(text: str) -> list[str]:
    """Split a SELFIES string into its bracketed symbols and fragment dots."""
    return SYMBOL.findall(text)


@dataclass(frozen=True)
class Vocabulary:
    """Special symbols first, then the SELFIES symbols in sorted order."""

    symbols: tuple[str, ...]

    @classmethod
    def from_strings(cls, strings: Iterable[str]) -> "Vocabulary":
        found = {symbol for text in strings for symbol in selfies_symbols(text)}
        return cls(tuple(sorted(found)))

    @property
    def size(self) -> int:
        return len(SPECIALS) + len(self.symbols)

    def ids(self) -> dict[str, int]:
        return {symbol: len(SPECIALS) + i for i, symbol in enumerate(self.symbols)}

    def encode(self, text: str, length: int) -> tuple[np.ndarray, int]:
        """Row of begin, symbols, end and padding; also the count of unknown symbols."""
        table = self.ids()
        ids = [table.get(symbol, UNK) for symbol in selfies_symbols(text)]
        if len(ids) + 2 > length:
            raise ValueError(f"{len(ids) + 2} symbols do not fit in {length}")
        row = np.full(length, PAD, dtype=np.int32)
        row[: len(ids) + 2] = [BOS, *ids, EOS]
        return row, ids.count(UNK)

    def encode_all(self, strings: Sequence[str], length: int) -> np.ndarray:
        return np.stack([self.encode(text, length)[0] for text in strings])


@dataclass(frozen=True)
class Split:
    """Training and validation SELFIES strings with the counts of the selection."""

    train: list[str]
    val: list[str]
    counts: dict[str, int]


def read_smiles(path: Path) -> list[str]:
    """SMILES column of the ZINC250k table, trailing newlines stripped."""
    return pd.read_csv(path)["smiles"].str.strip().tolist()


def build_split(
    smiles: Sequence[str],
    seed: int = 0,
    n_train: int = 20_000,
    n_val: int = 2_000,
    max_symbols: int = 65,
) -> Split:
    """Visit rows in a seeded order and keep the first molecules that fit."""
    wanted = n_train + n_val
    kept: list[str] = []
    visited = failed = too_long = 0
    for index in np.random.default_rng(seed).permutation(len(smiles)):
        visited += 1
        try:
            text = selfies.encoder(smiles[index])
        except selfies.EncoderError:
            failed += 1
            continue
        if len(selfies_symbols(text)) + 2 > max_symbols:
            too_long += 1
            continue
        kept.append(text)
        if len(kept) == wanted:
            break
    if len(kept) < wanted:
        raise ValueError(f"only {len(kept)} of {wanted} molecules fit")
    counts = {
        "visited": visited,
        "conversion_failed": failed,
        "too_long": too_long,
        "kept": wanted,
    }
    return Split(kept[:n_train], kept[n_train:], counts)


def save_split(split: Split, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"train": split.train, "val": split.val, "counts": split.counts}
    path.write_text(json.dumps(payload))


def load_split(path: Path) -> Split:
    payload = json.loads(path.read_text())
    return Split(payload["train"], payload["val"], payload["counts"])


def epoch_permutation(n: int, seed: int, epoch: int) -> np.ndarray:
    """Order of the training rows in one epoch; the only source of data order."""
    return np.random.default_rng([seed, epoch]).permutation(n)
