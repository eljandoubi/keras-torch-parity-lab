import math

import numpy as np
import pytest
import tensorflow as tf

from keras_torch_parity.spec import ModelSpec
from keras_torch_parity.tf_model import (
    VARIANTS,
    BuiltinAttention,
    ScratchAttention,
    TfDecoder,
    TfOptions,
    next_symbol_loss,
)


@pytest.mark.parametrize("variant", VARIANTS)
def test_parameter_count_matches_the_spec(tiny_spec, variant):
    model = TfDecoder(tiny_spec, variant)
    assert model.count_params() == tiny_spec.parameter_count()


@pytest.mark.parametrize("variant", VARIANTS)
def test_named_weights_cover_every_weight_once(tiny_spec, variant):
    model = TfDecoder(tiny_spec, variant)
    named = model.named_weights()
    assert len({id(v) for v in named.values()}) == len(named)
    assert {id(v) for v in named.values()} == {id(v) for v in model.weights}


@pytest.mark.parametrize("variant", VARIANTS)
def test_future_tokens_do_not_change_past_logits(tiny_spec, variant):
    model = TfDecoder(tiny_spec, variant)
    tokens = np.random.default_rng(0).integers(0, tiny_spec.vocab_size, (2, 12))
    changed = tokens.copy()
    changed[:, 7:] = (changed[:, 7:] + 1) % tiny_spec.vocab_size
    before = model(tf.constant(tokens, tf.int32)).numpy()
    after = model(tf.constant(changed, tf.int32)).numpy()
    assert np.abs(before[:, :7] - after[:, :7]).max() < 1e-6
    assert np.abs(before[:, 7:] - after[:, 7:]).max() > 1e-4


def _identity_attention(layer_class):
    """Attention with one head of width 2 whose four projections are identities."""
    spec = ModelSpec(vocab_size=3, n_layer=1, d_model=2, n_head=1, context=2)
    layer = layer_class(spec, TfOptions.aligned(spec))
    x = tf.constant([[[1.0, 0.0], [0.0, 1.0]]])
    layer(x)
    eye = np.eye(2, dtype="float32")
    if layer_class is ScratchAttention:
        projections = [layer.query, layer.key, layer.value, layer.output_proj]
        for dense in projections:
            dense.kernel.assign(eye)
    else:
        mha = layer.mha
        for dense in (mha.query_dense, mha.key_dense, mha.value_dense):
            dense.kernel.assign(eye.reshape(2, 1, 2))
        mha.output_dense.kernel.assign(eye.reshape(1, 2, 2))
    return layer, x


@pytest.mark.parametrize("layer_class", [ScratchAttention, BuiltinAttention])
def test_attention_on_two_positions_by_hand(layer_class):
    layer, x = _identity_attention(layer_class)
    # Scores of position 1 are [0, 1/sqrt(2)]: softmax is [1, e^s] / (1 + e^s).
    s = 1 / math.sqrt(2)
    expected_second = [1 / (1 + math.exp(s)), math.exp(s) / (1 + math.exp(s))]
    out = layer(x).numpy()[0]
    np.testing.assert_allclose(out[0], [1.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(out[1], expected_second, atol=1e-6)


def test_builtin_keeps_keras_initialisers(tiny_spec):
    options = TfOptions.aligned(tiny_spec)
    bad = TfOptions(**{**options.__dict__, "block_init": "torch"})
    with pytest.raises(ValueError):
        TfDecoder(tiny_spec, "builtin", bad)


def test_loss_is_ln_of_vocabulary_for_equal_logits():
    logits = tf.zeros((1, 3, 4))
    targets = tf.constant([[2, 3, 0]])  # the last target is padding (id 0)
    mean = next_symbol_loss(logits, targets, pad_id=0).numpy()
    total = next_symbol_loss(logits, targets, pad_id=0, reduction="sum").numpy()
    assert mean == pytest.approx(math.log(4))
    assert total == pytest.approx(2 * math.log(4))
