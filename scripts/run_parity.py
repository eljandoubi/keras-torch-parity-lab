"""P1: logit and gradient parity of the Keras variants against PyTorch."""

from pathlib import Path

import keras
import torch

from keras_torch_parity.data import PAD, Vocabulary, load_split
from keras_torch_parity.parity import (
    GRADIENT_TOLERANCE,
    LOGIT_TOLERANCE,
    compare,
    copy_weights,
    single_setting_changes,
)
from keras_torch_parity.results import library_versions, load_average, write_json
from keras_torch_parity.spec import ModelSpec
from keras_torch_parity.tf_model import (
    VARIANTS,
    TfDecoder,
    TfOptions,
    configure_threads,
)
from keras_torch_parity.torch_model import TorchDecoder

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (0, 1, 2)
BATCH_ROWS = 64


def record(seed: int, variant: str, build: str, torch_model, tf_model, tokens) -> dict:
    result = compare(torch_model, tf_model, tokens, PAD)
    return {
        "seed": seed,
        "variant": variant,
        "build": build,
        "max_abs_logit_difference": result.max_abs_logit_difference,
        "max_relative_gradient_difference": result.max_relative_gradient_difference,
        "worst_parameter": result.worst_parameter,
        "logit_within_tolerance": result.max_abs_logit_difference <= LOGIT_TOLERANCE,
        "gradient_within_tolerance": (
            result.max_relative_gradient_difference <= GRADIENT_TOLERANCE
        ),
    }


def main() -> None:
    configure_threads()
    torch.set_num_threads(4)
    split = load_split(ROOT / "data" / "split.json")
    vocab = Vocabulary.from_strings(split.train)
    spec = ModelSpec(vocab_size=vocab.size)
    tokens = vocab.encode_all(split.val[:BATCH_ROWS], spec.context + 1).astype("int64")
    aligned = TfOptions.aligned(spec)
    builds = {
        "aligned": aligned,
        "library_defaults": TfOptions.library_defaults(spec),
    }
    rows = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        torch_model = TorchDecoder(spec)
        for variant in VARIANTS:
            for build, options in builds.items():
                tf_model = TfDecoder(spec, variant, options)
                copy_weights(torch_model, tf_model)
                rows.append(record(seed, variant, build, torch_model, tf_model, tokens))
                keras.backend.clear_session()
        for setting, options in single_setting_changes(spec, aligned).items():
            tf_model = TfDecoder(spec, "scratch", options)
            copy_weights(torch_model, tf_model)
            rows.append(
                record(
                    seed, "scratch", f"change:{setting}", torch_model, tf_model, tokens
                )
            )
            keras.backend.clear_session()
        print(f"seed {seed} done", flush=True)
    payload = {
        "tolerances": {"logit": LOGIT_TOLERANCE, "gradient": GRADIENT_TOLERANCE},
        "batch": f"first {BATCH_ROWS} validation sequences",
        "vocabulary_size": vocab.size,
        "rows": rows,
        "versions": library_versions(),
        "load_average": load_average(),
    }
    print(write_json(ROOT / "results" / "parity.json", payload))


if __name__ == "__main__":
    main()
