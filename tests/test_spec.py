import math

import pytest

from keras_torch_parity.spec import ModelSpec


def test_derived_sizes_of_the_study_model():
    spec = ModelSpec(vocab_size=110)
    assert spec.head_dim == 32  # 128 / 4
    assert spec.mlp_width == 512  # 4 * 128
    assert spec.attention_scale == pytest.approx(1 / math.sqrt(32))


def test_parameter_count_by_hand(tiny_spec):
    # d=32, vocab 11, context 16, 2 blocks.
    embeddings = 11 * 32 + 16 * 32
    block = (
        4 * 32  # two LayerNorms, scale and shift
        + 4 * (32 * 32 + 32)  # query, key, value and output projections
        + (32 * 128 + 128)  # MLP up
        + (128 * 32 + 32)  # MLP down
    )
    head = 2 * 32 + 32 * 11 + 11  # final LayerNorm and output projection
    assert tiny_spec.parameter_count() == embeddings + 2 * block + head == 26699


def test_parameter_count_of_the_study_model():
    # Hand count with vocabulary 110: 22,272 embeddings + 4 * 198,272 + 14,446.
    assert ModelSpec(vocab_size=110).parameter_count() == 829806


def test_width_must_split_into_heads():
    with pytest.raises(ValueError):
        ModelSpec(vocab_size=5, d_model=30, n_head=4)
