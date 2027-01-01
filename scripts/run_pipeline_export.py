"""P4: input pipelines, SavedModel export and reload, and forward-pass timings."""

import os
import platform
import tempfile
from pathlib import Path

import numpy as np
import tensorflow as tf
import torch

from keras_torch_parity.data import load_split
from keras_torch_parity.parity import copy_weights, tf_logits
from keras_torch_parity.pipelines import batch_agreement, order_agreement
from keras_torch_parity.recipe import recipe_data
from keras_torch_parity.results import library_versions, load_average, write_json
from keras_torch_parity.serving import (
    TOLERANCE,
    export_model,
    reload_in_fresh_process,
    time_interleaved,
)
from keras_torch_parity.spec import ModelSpec
from keras_torch_parity.stages import BATCH_SIZE, SEEDS
from keras_torch_parity.tf_model import TfDecoder, configure_threads
from keras_torch_parity.torch_model import TorchDecoder

ROOT = Path(__file__).resolve().parents[1]
EPOCHS = 2
FIXED_ROWS = 64
BATCH_SIZES = (1, 32)
WARMUP = 3
REPEATS = 30
TORCH_THREADS = 4


def forward_calls(torch_model, tf_model, saved, rows: np.ndarray) -> dict:
    """Callables that run one forward pass on the same rows, each ending in numpy."""
    torch_rows = torch.as_tensor(rows, dtype=torch.long)
    tf_rows = tf.constant(rows, tf.int32)
    graph = tf.function(lambda x: tf_model(x))
    compiled = tf.function(lambda x: tf_model(x), jit_compile=True)

    def torch_eager():
        with torch.no_grad():
            return torch_model(torch_rows).numpy()

    return {
        "PyTorch eager": torch_eager,
        "Keras eager": lambda: tf_model(tf_rows).numpy(),
        "tf.function": lambda: graph(tf_rows).numpy(),
        "tf.function jit_compile": lambda: compiled(tf_rows).numpy(),
        "SavedModel reloaded": lambda: saved.serve(tf_rows).numpy(),
    }


def timings(torch_model, tf_model, saved, tokens: np.ndarray) -> dict:
    result = {}
    for size in BATCH_SIZES:
        calls = forward_calls(torch_model, tf_model, saved, tokens[:size, :-1])
        usable = {}
        unsupported = {}
        for name, call in calls.items():
            try:
                for _ in range(WARMUP):
                    call()
                usable[name] = call
            except Exception as error:
                unsupported[name] = f"{type(error).__name__}: {str(error)[:160]}"
        before = load_average()
        measured = time_interleaved(usable, REPEATS)
        result[f"batch_{size}"] = {
            "measured": measured,
            "unsupported": unsupported,
            "load_average_before": before,
            "load_average_after": load_average(),
        }
        print(f"timings batch {size} done", flush=True)
    return result


def conditions() -> dict:
    """Machine, thread limits and call counts of the timings, read at run time."""
    threading = tf.config.threading
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "tensorflow_intra_op_threads": threading.get_intra_op_parallelism_threads(),
        "tensorflow_inter_op_threads": threading.get_inter_op_parallelism_threads(),
        "torch_threads": torch.get_num_threads(),
        "warmup_calls": WARMUP,
        "repeats": REPEATS,
    }


def main() -> None:
    configure_threads()
    torch.set_num_threads(TORCH_THREADS)
    split = load_split(ROOT / "data" / "split.json")
    data = recipe_data(split, ModelSpec.context)
    spec = ModelSpec(vocab_size=data.vocab.size)
    length = spec.context + 1
    agreement = []
    for seed in SEEDS:
        counts = batch_agreement(
            data.train, data.vocab, length, BATCH_SIZE, seed, EPOCHS
        )
        agreement.append({"seed": seed, **counts})
        print(f"pipelines seed {seed}: {counts}", flush=True)
    shuffles = [
        {"seed": seed, "pairs": order_agreement(len(data.train), seed, BATCH_SIZE)}
        for seed in SEEDS
    ]
    torch.manual_seed(0)
    torch_model = TorchDecoder(spec)
    tf_model = TfDecoder(spec, "scratch")
    copy_weights(torch_model, tf_model)
    tokens = data.val_rows[:FIXED_ROWS]
    reference = tf_logits(tf_model, tokens[:, :-1])
    with tempfile.TemporaryDirectory() as work:
        saved_path = Path(work) / "saved"
        export_model(tf_model, saved_path)
        fresh = reload_in_fresh_process(saved_path, tokens[:, :-1], reference)
        print(f"fresh process reload: {fresh}", flush=True)
        saved = tf.saved_model.load(str(saved_path))
        measured = timings(torch_model, tf_model, saved, tokens)
    payload = {
        "pipelines": {
            "train_rows": len(data.train),
            "batch_size": BATCH_SIZE,
            "epochs": EPOCHS,
            "by_seed": agreement,
            "native_shuffles": shuffles,
        },
        "export": {
            "rows": FIXED_ROWS,
            "tolerance": TOLERANCE,
            "max_abs_difference": fresh["max_abs_difference"],
            "reloaded_in_fresh_process": True,
        },
        "timings": measured,
        "conditions": conditions(),
        "versions": library_versions(),
        "load_average": load_average(),
    }
    print(write_json(ROOT / "results" / "pipeline_export.json", payload))


if __name__ == "__main__":
    main()
