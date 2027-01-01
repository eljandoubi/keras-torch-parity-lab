import math
import re

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from keras_torch_parity import defaults
from keras_torch_parity.defaults import (
    _derived,
    _growth,
    _mask_constants,
    _quoted,
    closed_forms,
    embedding_steps,
    keras_initialisers,
    keras_optimizer_defaults,
    one_step,
    read_defaults,
    sample_initialisations,
    source_checks,
    torch_initialisers,
    torch_optimizer_defaults,
    zero_gradient_step,
)

TORCH_DEFAULTS = {
    "lr": 1e-3,
    "betas": (0.9, 0.999),
    "eps": 1e-8,
    "weight_decay": 1e-2,
}
KERAS_DEFAULTS = {
    "learning_rate": 1e-3,
    "beta_1": 0.9,
    "beta_2": 0.999,
    "epsilon": 1e-7,
    "weight_decay": 4e-3,
}


@pytest.fixture(scope="module")
def table():
    return read_defaults()


def test_optimizer_constructor_defaults():
    torch_defaults = torch_optimizer_defaults()
    keras_defaults = keras_optimizer_defaults()
    assert {k: torch_defaults[k] for k in TORCH_DEFAULTS} == TORCH_DEFAULTS
    assert {k: keras_defaults[k] for k in KERAS_DEFAULTS} == KERAS_DEFAULTS


def test_layer_and_activation_defaults_in_the_table(table):
    by_id = {row["id"]: row for row in table["rows"]}
    assert (by_id["D1"]["torch"], by_id["D1"]["keras"]) == ("1e-05", "0.001")
    assert (by_id["D7"]["torch"], by_id["D7"]["keras"]) == ("1e-08", "1e-07")
    assert (by_id["D10"]["torch"], by_id["D10"]["keras"]) == ("0.01", "0.004")
    assert by_id["D14"]["same"] and by_id["D15"]["same"] and by_id["D19"]["same"]
    assert by_id["D15"]["torch"] == by_id["D15"]["keras"] == "0"
    assert by_id["D8"]["same"]


def test_default_initialisers_read_from_both_libraries():
    # Keras documents glorot_uniform and zeros for Dense and MultiHeadAttention and
    # uniform for Embedding; torch resets Linear with kaiming_uniform_(a=sqrt(5)).
    assert keras_initialisers() == {
        "dense.kernel": "glorot_uniform",
        "dense.bias": "zeros",
        "attention.kernel": "glorot_uniform",
        "attention.bias": "zeros",
        "embedding": "uniform",
    }
    assert torch_initialisers() == {
        "linear.kernel": "kaiming_uniform_(a=math.sqrt(5))",
        "linear.bias": "uniform_(-bound, bound)",
        "attention.in_proj": "xavier_uniform_()",
        "attention.bias": "constant_(0.0)",
        "embedding": "normal_()",
    }


def test_initialisation_rows_name_the_initialiser_behind_each_closed_form(table):
    by_id = {row["id"]: row for row in table["rows"]}
    assert by_id["D2"]["torch"] == "U(-b, b), b = 1/sqrt(fan_in) (kaiming_uniform_)"
    assert by_id["D2"]["keras"] == (
        "U(-b, b), b = sqrt(6/(fan_in+fan_out)) (glorot_uniform)"
    )
    assert by_id["D3"]["keras"] == "zeros"
    # torch.nn.Embedding draws from N(0, 1); keras uniform is U(-0.05, 0.05).
    assert by_id["D5"]["torch"] == "normal, mean 0, std 1 (normal_)"
    assert by_id["D5"]["keras"] == "U(-0.05, 0.05) (uniform)"
    assert by_id["D6"]["keras"] == "as Dense, b = sqrt(6/(d+vocab)) (glorot_uniform)"
    assert not any(by_id[i]["same"] for i in ("D2", "D3", "D4", "D5", "D6"))


def test_gelu_row_names_the_entry_points_and_the_default_of_keras_ops(table):
    # keras.activations.gelu has approximate=False, keras.ops.gelu approximate=True.
    gelu = {row["id"]: row for row in table["rows"]}["D14"]
    assert gelu["item"] == "GELU form of nn.GELU and keras.activations.gelu"
    assert gelu["torch"] == "exact (erf)"
    assert gelu["keras"] == "exact (erf); tanh in keras.ops.gelu"
    assert gelu["same"]


def test_rows_that_rest_on_the_source_or_on_a_measurement(table):
    by_id = {row["id"]: row for row in table["rows"]}
    for row_id in ("D11", "D12"):
        assert (by_id[row_id]["torch"], by_id[row_id]["keras"]) == ("yes", "yes")
    assert (
        by_id["D13"]["torch"]
        == by_id["D13"]["keras"]
        == ("kernel, bias, LayerNorm scale, LayerNorm offset, embedding")
    )
    assert by_id["D16"]["same"] and by_id["D18"]["same"] and by_id["D13"]["same"]
    assert by_id["D18"]["torch"] == by_id["D18"]["keras"] == "float32"
    assert not by_id["D9"]["same"] and by_id["D17"]["torch"] == "-inf"
    assert (by_id["D20"]["torch"], by_id["D20"]["keras"]) == (
        "lr, whatever n",
        "lr times sqrt(n)",
    )


def test_a_cell_is_refused_when_the_reading_behind_it_fails():
    assert _derived("zeros", "zeros", "zeros") == "zeros"
    assert _derived("U(-b, b)", "normal_()", "normal_()") == "U(-b, b) (normal_)"
    with pytest.raises(ValueError, match="he_uniform"):
        _derived("U(-b, b)", "he_uniform", "glorot_uniform")
    assert _quoted("yes", {"a statement": True}, "a statement") == "yes"
    with pytest.raises(ValueError, match="a statement"):
        _quoted("yes", {"a statement": False}, "a statement")
    with pytest.raises(ValueError, match="second"):
        _quoted("yes", {"first": True, "second": False}, "first", "second")


@pytest.mark.parametrize("statement", list(source_checks()))
def test_a_false_statement_about_the_source_stops_the_table(monkeypatch, statement):
    checks = {**source_checks(), statement: False}
    monkeypatch.setattr(defaults, "source_checks", lambda: checks)
    with pytest.raises(ValueError, match=re.escape(statement)):
        read_defaults()


def test_growth_of_the_first_embedding_step_by_hand():
    # With lr 0.1: steps of 0.1 for every n, or 0.1 * sqrt(n) for n = 1, 2, 4.
    assert _growth([-0.1, -0.1, -0.1], [1, 2, 4], 0.1) == "lr, whatever n"
    assert _growth([-0.1, -0.141421, -0.2], [1, 2, 4], 0.1) == "lr times sqrt(n)"
    assert _growth([-0.1, -0.3], [1, 2], 0.1) == "steps -0.1000, -0.3000"


def test_stages_follow_the_table_order_and_only_mark_rows_that_differ(table):
    staged = [row for row in table["rows"] if row["stage"]]
    assert [row["stage"] for row in staged] == [
        "K1",
        "K2",
        "K2",
        "K2",
        "K3",
        "K4",
        "K5",
        "K6",
        "K7",
    ]
    assert not any(row["same"] for row in staged)
    assert all(not row["stage"] for row in table["rows"] if row["same"])


def test_sampled_initial_weights_match_the_closed_forms(table):
    samples, forms = (
        table["initialisation_samples"],
        table["initialisation_closed_forms"],
    )
    assert samples.keys() == forms.keys()
    for name, form in forms.items():
        measured = samples[name]
        if form["std"] == 0.0:
            assert measured["min"] == measured["max"] == 0.0, name
            continue
        assert measured["std"] == pytest.approx(form["std"], rel=0.01), name
        if form["bound"] is not None:
            largest = max(abs(measured["min"]), abs(measured["max"]))
            assert largest <= form["bound"] * (1 + 1e-6), name
            assert largest >= form["bound"] * 0.999, name


def test_closed_forms_by_hand():
    # Width 512: torch Linear bound 1/sqrt(512); Keras Dense sqrt(6 / (512 + 2048)).
    forms = closed_forms(512)
    # torch.nn.Embedding draws from N(0, 1), which has no bound.
    assert forms["torch.embedding"] == {"bound": None, "std": 1.0}
    assert forms["torch.linear.kernel"]["bound"] == pytest.approx(0.0441942, abs=1e-7)
    assert forms["keras.dense.kernel"]["bound"] == pytest.approx(0.0484123, abs=1e-7)
    assert forms["torch.attention.in_proj"]["bound"] == pytest.approx(
        math.sqrt(6 / 2048)
    )


def test_first_adam_step_places_epsilon_as_each_library_does():
    # First step: m_hat = g and v_hat = g^2, so torch moves lr * g / (|g| + eps).
    # Keras moves lr * g / (|g| + eps / sqrt(1 - beta_2)) from the same state.
    lr, start, grad, eps, beta_2 = 0.1, 2.0, 1.0, 0.5, 0.999
    moved = one_step(weight_decay=0.0, epsilon=eps)
    assert moved["torch"] == pytest.approx(
        start - lr * grad / (abs(grad) + eps), abs=1e-6
    )
    keras_eps = eps / math.sqrt(1 - beta_2)
    assert moved["keras"] == pytest.approx(
        start - lr * grad / (abs(grad) + keras_eps), abs=1e-6
    )


def test_weight_decay_is_decoupled_scaled_by_the_rate_and_covers_every_weight():
    # Zero gradient, start 1, lr 0.1: weight 1 - lr * decay with each default decay.
    moved = zero_gradient_step()
    kinds = ["kernel", "bias", "LayerNorm scale", "LayerNorm offset", "embedding"]
    assert list(moved["torch"]) == list(moved["keras"]) == kinds
    assert list(moved["torch"].values()) == pytest.approx(
        [1 - 0.1 * 0.01] * 5, abs=1e-6
    )
    assert list(moved["keras"].values()) == pytest.approx(
        [1 - 0.1 * 0.004] * 5, abs=1e-6
    )


def test_mask_constants_of_keras():
    constants = _mask_constants()
    assert constants["keras_softmax_layer"] == -1e9
    assert constants["keras_fused_attention"] == pytest.approx(
        -0.7 * 3.38953e38, rel=1e-6
    )


def test_every_quoted_statement_about_the_source_holds():
    assert all(source_checks().values()), source_checks()


DROPOUT_PLACEMENT = "torch applies attention dropout to the softmax output"
SOFTMAX_DTYPE = (
    "torch attention softmax has no dtype, so it keeps the dtype of the scores"
)


def _dropout_before_a_float64_softmax(attn_output_weights, dropout_p):
    from torch.nn.functional import dropout, softmax

    attn_output_weights = dropout(attn_output_weights, p=dropout_p)
    attn_output_weights = softmax(attn_output_weights, dim=-1, dtype=torch.float64)
    return attn_output_weights


def test_torch_attention_checks_read_the_code_that_runs(monkeypatch):
    checks = source_checks()
    assert checks[DROPOUT_PLACEMENT] and checks[SOFTMAX_DTYPE]
    monkeypatch.setattr(
        F, "multi_head_attention_forward", _dropout_before_a_float64_softmax
    )
    checks = source_checks()
    assert not checks[DROPOUT_PLACEMENT]
    assert not checks[SOFTMAX_DTYPE]


def _attention_output(dropout: float, train: bool, need_weights: bool):
    """Output and weights of a seeded causal self-attention, output bias 0.25."""
    torch.manual_seed(0)
    layer = nn.MultiheadAttention(8, 2, dropout=dropout, batch_first=True)
    with torch.no_grad():
        layer.out_proj.bias.fill_(0.25)
    layer.train(train)
    x = torch.randn(2, 5, 8)
    mask = torch.ones(5, 5, dtype=torch.bool).triu(diagonal=1)
    with torch.no_grad():
        return layer(x, x, x, attn_mask=mask, need_weights=need_weights)


@pytest.mark.parametrize("need_weights", [True, False])
def test_torch_attention_dropout_acts_on_the_softmax_output(need_weights):
    # Dropout 1 zeroes every weight after the softmax, so the attended values are 0
    # and the output is the bias of the output projection. Dropout on the scores
    # would leave a softmax of zeros, equal weights, and an output off the bias.
    reference, _ = _attention_output(0.0, False, need_weights)
    assert torch.equal(_attention_output(1.0, False, need_weights)[0], reference)
    torch.testing.assert_close(_attention_output(0.0, True, need_weights)[0], reference)
    dropped, weights = _attention_output(1.0, True, need_weights)
    assert torch.equal(dropped, torch.full_like(dropped, 0.25))
    if need_weights:
        assert weights.dtype == torch.float32
        assert torch.equal(weights, torch.zeros_like(weights))


def test_sampling_is_reproducible():
    assert sample_initialisations(64) == sample_initialisations(64)


def test_repeated_embedding_id_moves_by_the_root_of_its_count_in_keras():
    moved = embedding_steps()
    assert moved["repeats"] == [1, 2, 4]
    assert moved["torch"] == pytest.approx([-0.1, -0.1, -0.1], abs=1e-6)
    root = math.sqrt(2) * 0.1
    assert moved["keras"] == pytest.approx([-0.1, -root, -0.2], abs=1e-5)
