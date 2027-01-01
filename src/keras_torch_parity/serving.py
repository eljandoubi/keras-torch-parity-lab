"""Export to SavedModel, reload in a fresh process, and time forward passes."""

import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf

from .tf_model import TfDecoder

RELOAD_SCRIPT = Path(__file__).with_name("reload_check.py")
TOLERANCE = 1e-5
RELOAD_TIMEOUT = 600.0


def export_model(model: TfDecoder, path: Path) -> None:
    """Write a SavedModel whose serve function takes int32 tokens of any shape."""
    model.export(str(path), input_signature=[tf.TensorSpec((None, None), tf.int32)])


def reload_in_fresh_process(
    path: Path,
    inputs: np.ndarray,
    reference: np.ndarray,
    timeout: float = RELOAD_TIMEOUT,
) -> dict[str, Any]:
    """Run reload_check.py in a new interpreter and return its parsed JSON line."""
    with tempfile.TemporaryDirectory() as work:
        inputs_path = Path(work) / "inputs.npy"
        reference_path = Path(work) / "reference.npy"
        np.save(inputs_path, inputs.astype(np.int32))
        np.save(reference_path, reference)
        command = [sys.executable, str(RELOAD_SCRIPT), str(path)]
        command += [str(inputs_path), str(reference_path)]
        try:
            done = subprocess.run(
                command, capture_output=True, text=True, check=False, timeout=timeout
            )
        except subprocess.TimeoutExpired as error:
            raise RuntimeError(f"the reload did not finish in {timeout} s") from error
    if done.returncode != 0:
        raise RuntimeError(done.stderr[-2000:])
    return json.loads(done.stdout.strip().splitlines()[-1])


def time_interleaved(
    calls: Mapping[str, Callable[[], object]], repeats: int
) -> dict[str, dict[str, object]]:
    """Time each call once per round, rounds in turn, so that load drift is shared."""
    samples: dict[str, list[float]] = {name: [] for name in calls}
    loads: dict[str, list[float]] = {name: [] for name in calls}
    for _ in range(repeats):
        for name, call in calls.items():
            loads[name].append(os.getloadavg()[0])
            start = time.perf_counter()
            call()
            samples[name].append(time.perf_counter() - start)
    return {
        name: {
            "median_ms": 1000 * statistics.median(values),
            "min_ms": 1000 * min(values),
            "repeats": repeats,
            "load1_mean": round(statistics.fmean(loads[name]), 2),
        }
        for name, values in samples.items()
    }
