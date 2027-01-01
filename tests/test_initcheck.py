import pytest

from keras_torch_parity.initcheck import initial_weight_check
from keras_torch_parity.recipe import keras_stages
from keras_torch_parity.tf_model import TfOptions


def test_the_torch_style_stage_has_the_torch_statistics(tiny_spec):
    options = keras_stages(tiny_spec)["K7"].options
    check = initial_weight_check(tiny_spec, options, (0, 1), min_entries=300)
    assert check["large_tensors"] >= 10
    assert check["worst_large_deviation"] < 0.2
    assert check["constant_tensors"] > 0
    assert check["constants_equal"]


def test_the_keras_default_embedding_is_far_from_the_torch_one(tiny_spec):
    options = TfOptions.library_defaults(tiny_spec)
    check = initial_weight_check(tiny_spec, options, (0,), min_entries=300)
    (ratio,) = check["tensors"]["tok_emb.embeddings"]["ratios"]
    assert ratio == pytest.approx(0.0289, abs=0.004)
    assert check["worst_large_deviation"] > 0.5
    assert check["worst_large_tensor"] in check["tensors"]


def test_the_entries_threshold_selects_the_tensors_that_count(tiny_spec):
    options = keras_stages(tiny_spec)["K7"].options
    few = initial_weight_check(tiny_spec, options, (0,), min_entries=4000)
    many = initial_weight_check(tiny_spec, options, (0,), min_entries=300)
    assert 0 < few["large_tensors"] < many["large_tensors"]
