import math
from dataclasses import fields

import keras
import numpy as np
import pytest
import torch

from keras_torch_parity.parity import (
    GRADIENT_TOLERANCE,
    LOGIT_TOLERANCE,
    compare,
    copy_weights,
    relative_difference,
    single_setting_changes,
)
from keras_torch_parity.spec import ModelSpec
from keras_torch_parity.tf_model import VARIANTS, TfDecoder, TfOptions
from keras_torch_parity.torch_model import TorchDecoder


def _twin(spec, variant, options=None, seed=0):
    torch.manual_seed(seed)
    torch_model = TorchDecoder(spec)
    tf_model = TfDecoder(spec, variant, options)
    copy_weights(torch_model, tf_model)
    return torch_model, tf_model


def test_tolerances_are_the_ones_of_the_protocol():
    assert LOGIT_TOLERANCE == 1e-4
    assert GRADIENT_TOLERANCE == 1e-3


def test_relative_difference_by_hand():
    reference = np.array([1.0, 2.0, 4.0])
    # Largest gap is |3 - 4| = 1, largest reference magnitude is 4.
    assert relative_difference(np.array([1.0, 2.0, 3.0]), reference) == 0.25
    zeros = np.zeros(3)
    assert relative_difference(zeros, zeros) == 0.0
    assert relative_difference(np.ones(3), zeros) == math.inf


@pytest.mark.parametrize("variant", VARIANTS)
def test_aligned_build_meets_both_tolerances(tiny_spec, make_batch, variant):
    torch_model, tf_model = _twin(tiny_spec, variant)
    result = compare(torch_model, tf_model, make_batch(tiny_spec), pad_id=0)
    assert result.max_abs_logit_difference <= LOGIT_TOLERANCE
    assert result.max_relative_gradient_difference <= GRADIENT_TOLERANCE
    assert result.torch_loss == pytest.approx(result.tf_loss, abs=1e-5)


@pytest.mark.parametrize("variant", VARIANTS)
def test_keras_default_epsilon_alone_breaks_the_logit_tolerance(
    tiny_spec, make_batch, variant
):
    options = TfOptions.library_defaults(tiny_spec)
    assert options.layer_norm_eps == 1e-3  # the Keras default, read by introspection
    torch_model, tf_model = _twin(tiny_spec, variant, options)
    result = compare(torch_model, tf_model, make_batch(tiny_spec), pad_id=0)
    assert result.max_abs_logit_difference > LOGIT_TOLERANCE


@pytest.mark.parametrize(
    ("setting", "is_cause"),
    [
        ("layer_norm_eps", True),
        ("attention_scale", True),
        ("mask_value", False),
        ("softmax_float64", False),
    ],
)
def test_single_setting_changes_of_the_scratch_build(
    tiny_spec, make_batch, setting, is_cause
):
    options = single_setting_changes(tiny_spec, TfOptions.aligned(tiny_spec))[setting]
    torch_model, tf_model = _twin(tiny_spec, "scratch", options)
    result = compare(torch_model, tf_model, make_batch(tiny_spec), pad_id=0)
    assert (result.max_abs_logit_difference > LOGIT_TOLERANCE) is is_cause


def test_each_single_change_moves_one_setting_to_the_value_the_protocol_names():
    # Protocol: epsilon 1e-3, tanh GELU, scale 1/sqrt(128) in place of 1/sqrt(32),
    # mask constant -1e9 in place of minus infinity, softmax in float64.
    spec = ModelSpec(vocab_size=11)
    aligned = TfOptions.aligned(spec)
    assert aligned.attention_scale == pytest.approx(1 / math.sqrt(32))
    assert (aligned.layer_norm_eps, aligned.gelu_approximate) == (1e-5, False)
    assert (aligned.mask_value, aligned.softmax_dtype) == (-math.inf, "float32")
    expected = {
        "layer_norm_eps": ("layer_norm_eps", 1e-3),
        "gelu_tanh": ("gelu_approximate", True),
        "attention_scale": ("attention_scale", pytest.approx(1 / math.sqrt(128))),
        "mask_value": ("mask_value", -1e9),
        "softmax_float64": ("softmax_dtype", "float64"),
    }
    changes = single_setting_changes(spec, aligned)
    assert changes.keys() == expected.keys()
    for name, (setting, value) in expected.items():
        moved = {
            f.name
            for f in fields(TfOptions)
            if getattr(changes[name], f.name) != getattr(aligned, f.name)
        }
        assert moved == {setting}, name
        assert getattr(changes[name], setting) == value, name


def test_tanh_gelu_differs_from_exact_gelu_as_hendrycks_and_gimpel_write_it():
    x = 1.0
    exact = x * 0.5 * (1 + math.erf(x / math.sqrt(2)))
    tanh = 0.5 * x * (1 + math.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x**3)))
    assert float(keras.activations.gelu(np.float32(x), approximate=False)) == (
        pytest.approx(exact, abs=1e-6)
    )
    assert float(keras.activations.gelu(np.float32(x), approximate=True)) == (
        pytest.approx(tanh, abs=1e-6)
    )
    assert abs(exact - tanh) > 1e-5
