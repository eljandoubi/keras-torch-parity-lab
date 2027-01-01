"""P3 support: compare the initial weights of a Keras stage with those of PyTorch."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import keras
import numpy as np
import torch

from .mapping import mapping_table
from .parity import torch_arrays
from .spec import ModelSpec
from .tf_model import TfDecoder, TfOptions
from .torch_model import TorchDecoder

MIN_ENTRIES = 8000


def initial_weight_check(
    spec: ModelSpec,
    options: TfOptions,
    seeds: Sequence[int],
    min_entries: int = MIN_ENTRIES,
) -> dict[str, Any]:
    """Standard deviation of each Keras tensor over the PyTorch one, at step 0."""
    tensors: dict[str, dict[str, Any]] = {}
    for seed in seeds:
        torch.manual_seed(seed)
        reference = torch_arrays(TorchDecoder(spec))
        keras.backend.clear_session()
        keras.utils.set_random_seed(seed)
        model = TfDecoder(spec, "scratch", options)
        weights = {name: v.numpy() for name, v in model.named_weights().items()}
        for row in mapping_table(spec, "scratch"):
            want = reference[row.torch_name]
            if row.span:
                want = want[row.span[0] : row.span[1]]
            got = weights[row.tf_name]
            entry = tensors.setdefault(
                row.tf_name,
                {"entries": int(want.size), "ratios": [], "constant_equal": []},
            )
            if want.std() == 0:
                entry["constant_equal"].append(bool(np.array_equal(want, got)))
            else:
                entry["ratios"].append(float(got.std() / want.std()))
    large = {
        name: max(abs(r - 1.0) for r in t["ratios"])
        for name, t in tensors.items()
        if t["ratios"] and t["entries"] >= min_entries
    }
    worst_name = max(large, key=lambda name: large[name])
    constants = [t["constant_equal"] for t in tensors.values() if t["constant_equal"]]
    return {
        "seeds": list(seeds),
        "min_entries": min_entries,
        "tensors": tensors,
        "large_tensors": len(large),
        "worst_large_tensor": worst_name,
        "worst_large_deviation": large[worst_name],
        "constant_tensors": len(constants),
        "constants_equal": all(all(flags) for flags in constants),
    }
