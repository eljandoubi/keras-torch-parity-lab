import numpy as np
import pytest

from keras_torch_parity.spec import ModelSpec


@pytest.fixture
def tiny_spec() -> ModelSpec:
    return ModelSpec(vocab_size=11, n_layer=2, d_model=32, n_head=4, context=16)


@pytest.fixture
def make_batch():
    """Padded rows of begin symbol, random symbols and padding, as int64."""

    def build(spec: ModelSpec, rows: int = 8, seed: int = 0) -> np.ndarray:
        rng = np.random.default_rng(seed)
        tokens = np.zeros((rows, spec.context + 1), dtype=np.int64)
        for row in tokens:
            length = int(rng.integers(spec.context // 2, spec.context + 2))
            row[:length] = rng.integers(4, spec.vocab_size, length)
            row[0] = 1
        return tokens

    return build
