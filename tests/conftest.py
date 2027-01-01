import pytest

from keras_torch_parity.spec import ModelSpec


@pytest.fixture
def tiny_spec() -> ModelSpec:
    return ModelSpec(vocab_size=11, n_layer=2, d_model=32, n_head=4, context=16)
