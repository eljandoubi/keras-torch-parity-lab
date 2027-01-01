import numpy as np
import pytest

from keras_torch_parity.mapping import mapping_table, to_tf, to_torch, torch_shapes
from keras_torch_parity.spec import ModelSpec
from keras_torch_parity.tf_model import TfDecoder
from keras_torch_parity.torch_model import TorchDecoder

HAND_SPEC = ModelSpec(vocab_size=3, n_layer=1, d_model=4, n_head=2, context=2)


def _hand_arrays() -> dict[str, np.ndarray]:
    """Torch-layout arrays whose entries spell their own position."""
    arrays = {
        name: np.zeros(shape, dtype=np.float32)
        for name, shape in torch_shapes(HAND_SPEC).items()
    }
    arrays["blocks.0.attn.in_proj_weight"] = np.arange(48, dtype=np.float32).reshape(
        12, 4
    )
    arrays["blocks.0.attn.in_proj_bias"] = np.arange(12, dtype=np.float32)
    arrays["blocks.0.attn.out_proj.weight"] = np.arange(16, dtype=np.float32).reshape(
        4, 4
    )
    return arrays


def test_scratch_projections_by_hand():
    # In-projection row r holds 4r .. 4r+3. Query takes rows 0-3, key 4-7, value 8-11,
    # and a Dense kernel is the transpose: kernel[i, o] = W[o, i] = 4 * row + i.
    out = to_tf(_hand_arrays(), HAND_SPEC, "scratch")
    assert out["blocks.0.attn.query.kernel"][1, 2] == 4 * 2 + 1
    assert out["blocks.0.attn.key.kernel"][3, 0] == 4 * (4 + 0) + 3
    assert out["blocks.0.attn.value.kernel"][0, 3] == 4 * (8 + 3) + 0
    assert out["blocks.0.attn.key.bias"].tolist() == [4, 5, 6, 7]
    # Output projection: kernel[i, o] = W[o, i] with W = arange(16).reshape(4, 4).
    assert out["blocks.0.attn.output.kernel"][3, 1] == 4 * 1 + 3


def test_builtin_projections_by_hand():
    # Output channel c of a projection is head c // 2, position c % 2 in the head.
    out = to_tf(_hand_arrays(), HAND_SPEC, "builtin")
    query = out["blocks.0.attn.query.kernel"]
    assert query.shape == (4, 2, 2)
    assert query[1, 1, 0] == 4 * (2 * 1 + 0) + 1  # input 1, head 1, position 0
    assert query[3, 1, 1] == 4 * (2 * 1 + 1) + 3
    assert out["blocks.0.attn.query.bias"].tolist() == [[0, 1], [2, 3]]
    assert out["blocks.0.attn.value.bias"].tolist() == [[8, 9], [10, 11]]
    # Output kernel[h, j, o] = W[o, 2h + j] with W = arange(16).reshape(4, 4).
    assert out["blocks.0.attn.output.kernel"][1, 0, 3] == 4 * 3 + 2 * 1 + 0


@pytest.mark.parametrize("variant", ["scratch", "builtin"])
def test_round_trip_is_exact(tiny_spec, variant):
    rng = np.random.default_rng(0)
    arrays = {
        name: rng.normal(size=shape).astype(np.float32)
        for name, shape in torch_shapes(tiny_spec).items()
    }
    back = to_torch(to_tf(arrays, tiny_spec, variant), tiny_spec, variant)
    assert back.keys() == arrays.keys()
    for name, value in arrays.items():
        np.testing.assert_array_equal(back[name], value, err_msg=name)


@pytest.mark.parametrize("variant", ["scratch", "builtin"])
def test_table_names_and_shapes_match_the_real_models(tiny_spec, variant):
    torch_model = TorchDecoder(tiny_spec)
    real_torch = {n: tuple(p.shape) for n, p in torch_model.named_parameters()}
    assert torch_shapes(tiny_spec) == real_torch
    tf_model = TfDecoder(tiny_spec, variant)
    real_tf = {n: tuple(v.shape) for n, v in tf_model.named_weights().items()}
    table = {row.tf_name: row.tf_shape for row in mapping_table(tiny_spec, variant)}
    assert table == real_tf


@pytest.mark.parametrize("variant", ["scratch", "builtin"])
def test_every_torch_element_is_fed_once(tiny_spec, variant):
    covered = {
        name: np.zeros(shape[0], dtype=int)
        for name, shape in torch_shapes(tiny_spec).items()
    }
    for row in mapping_table(tiny_spec, variant):
        lo, hi = row.span or (0, len(covered[row.torch_name]))
        covered[row.torch_name][lo:hi] += 1
    assert all((c == 1).all() for c in covered.values())


def test_a_wrong_torch_shape_is_refused(tiny_spec):
    arrays = {n: np.zeros(s, np.float32) for n, s in torch_shapes(tiny_spec).items()}
    arrays["head.weight"] = np.zeros((3, 3), np.float32)
    with pytest.raises(ValueError):
        to_tf(arrays, tiny_spec, "scratch")
