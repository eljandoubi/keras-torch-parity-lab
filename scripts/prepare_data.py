"""Select the SELFIES training and validation sets and write their summary."""

from pathlib import Path

import numpy as np

from keras_torch_parity.data import (
    PAD,
    Vocabulary,
    build_split,
    read_smiles,
    save_split,
    selfies_symbols,
)
from keras_torch_parity.results import write_json

ROOT = Path(__file__).resolve().parents[1]
MAX_SYMBOLS = 65


def main() -> None:
    smiles = read_smiles(ROOT / "data" / "zinc250k.csv")
    split = build_split(
        smiles, seed=0, n_train=20_000, n_val=2_000, max_symbols=MAX_SYMBOLS
    )
    save_split(split, ROOT / "data" / "split.json")
    vocab = Vocabulary.from_strings(split.train)
    encoded = [vocab.encode(text, MAX_SYMBOLS) for text in split.val]
    unknown = sum(count for _, count in encoded)
    val_rows = np.stack([row for row, _ in encoded])
    lengths = np.array([len(selfies_symbols(t)) for t in split.train + split.val])
    counts = split.counts
    skipped = counts["conversion_failed"] + counts["too_long"]
    summary = {
        "table_rows": len(smiles),
        **counts,
        "share_skipped": skipped / counts["visited"],
        "train_molecules": len(split.train),
        "val_molecules": len(split.val),
        "vocabulary_size": vocab.size,
        "unknown_symbols_in_validation": unknown,
        "validation_target_symbols": int((val_rows[:, 1:] != PAD).sum()),
        "symbols_per_molecule": {
            "mean": float(lengths.mean()),
            "median": float(np.median(lengths)),
            "p95": float(np.percentile(lengths, 95)),
            "max": int(lengths.max()),
        },
    }
    print(write_json(ROOT / "results" / "data_summary.json", summary))


if __name__ == "__main__":
    main()
