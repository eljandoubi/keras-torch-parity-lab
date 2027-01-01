import math
from dataclasses import replace

import keras
import numpy as np
import pytest
import tensorflow as tf
import torch

from keras_torch_parity.mapping import mapping_table
from keras_torch_parity.parity import torch_arrays as torch_arrays_of
from keras_torch_parity.spec import ModelSpec
from keras_torch_parity.tf_model import (
    VARIANTS,
    BuiltinAttention,
    ScratchAttention,
    TfDecoder,
    TfOptions,
    dense_initialisers,
    next_symbol_loss,
)
from keras_torch_parity.torch_model import TorchDecoder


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


@pytest.mark.parametrize("reduction", ["none", "max"])
def test_the_loss_refuses_a_reduction_other_than_mean_or_sum(reduction):
    logits, targets = tf.zeros((1, 3, 4)), tf.constant([[2, 3, 0]])
    with pytest.raises(ValueError, match="reduction"):
        next_symbol_loss(logits, targets, pad_id=0, reduction=reduction)


@pytest.mark.parametrize("style", ["keras", "torch"])
def test_an_unknown_layer_kind_is_refused(style):
    with pytest.raises(ValueError, match="kind"):
        dense_initialisers("mlp", 8, style, 8)


def test_tensorflow_keras_is_the_keras_package():
    assert tf.keras.layers.Dense is keras.layers.Dense
    assert tf.keras.optimizers.AdamW is keras.optimizers.AdamW
    assert tf.keras.__name__ == "keras._tf_keras.keras"


def torch_style(spec):
    options = TfOptions.aligned(spec)
    return replace(
        options, block_init="torch", embedding_init="torch", head_init="torch"
    )


def test_torch_style_initialisation_has_the_statistics_of_the_torch_model(tiny_spec):
    torch.manual_seed(0)
    torch_arrays = torch_arrays_of(TorchDecoder(tiny_spec))
    keras.utils.set_random_seed(0)
    model = TfDecoder(tiny_spec, "scratch", torch_style(tiny_spec))
    tf_arrays = {name: v.numpy() for name, v in model.named_weights().items()}
    for row in mapping_table(tiny_spec, "scratch"):
        reference = torch_arrays[row.torch_name]
        if row.span:
            reference = reference[row.span[0] : row.span[1]]
        got = tf_arrays[row.tf_name]
        if reference.std() == 0:
            np.testing.assert_array_equal(got, reference, err_msg=row.tf_name)
        elif reference.size >= 100:
            assert got.std() == pytest.approx(reference.std(), rel=0.2), row.tf_name


def test_torch_style_initialisation_draws_every_matrix_independently(tiny_spec):
    keras.utils.set_random_seed(0)
    model = TfDecoder(tiny_spec, "scratch", torch_style(tiny_spec))

    def correlation(a, b):
        n = min(len(a), len(b))
        return abs(np.corrcoef(a[:n].ravel(), b[:n].ravel())[0, 1])

    attn = model.blocks[0].attn
    q, k, v = (layer.kernel.numpy() for layer in (attn.query, attn.key, attn.value))
    other = model.blocks[1].attn.query.kernel.numpy()
    tok, pos = model.tok_emb.embeddings.numpy(), model.pos_emb.embeddings.numpy()
    for first, second in [(q, k), (q, v), (k, v), (q, other), (tok, pos)]:
        assert correlation(first, second) < 0.25


def test_one_seeded_initialiser_shared_by_two_layers_repeats_its_values():
    shared = keras.initializers.RandomUniform(-0.1, 0.1)
    first = keras.layers.Dense(4, kernel_initializer=shared)
    second = keras.layers.Dense(4, kernel_initializer=shared)
    first.build((None, 4))
    second.build((None, 4))
    np.testing.assert_array_equal(first.kernel.numpy(), second.kernel.numpy())
