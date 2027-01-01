import math

import pytest

from keras_torch_parity.defaults import (
    _mask_constants,
    closed_forms,
    embedding_steps,
    keras_optimizer_defaults,
    one_step,
    read_defaults,
    sample_initialisations,
    source_checks,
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
        if math.isfinite(form["bound"]):
            largest = max(abs(measured["min"]), abs(measured["max"]))
            assert largest <= form["bound"] * (1 + 1e-6), name
            assert largest >= form["bound"] * 0.999, name


def test_closed_forms_by_hand():
    # Width 512: torch Linear bound 1/sqrt(512); Keras Dense sqrt(6 / (512 + 2048)).
    forms = closed_forms(512)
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


def test_weight_decay_is_decoupled_scaled_by_the_rate_and_covers_bias_and_kernel():
    # Zero gradient, start 1, lr 0.1: weight 1 - lr * decay with each default decay.
    moved = zero_gradient_step()
    assert moved["torch"] == pytest.approx([1 - 0.1 * 0.01] * 2, abs=1e-6)
    assert moved["keras"] == pytest.approx([1 - 0.1 * 0.004] * 2, abs=1e-6)


def test_mask_constants_of_keras():
    constants = _mask_constants()
    assert constants["keras_softmax_layer"] == -1e9
    assert constants["keras_fused_attention"] == pytest.approx(
        -0.7 * 3.38953e38, rel=1e-6
    )


def test_every_quoted_statement_about_the_source_holds():
    assert all(source_checks().values()), source_checks()


def test_sampling_is_reproducible():
    assert sample_initialisations(64) == sample_initialisations(64)


def test_repeated_embedding_id_moves_by_the_root_of_its_count_in_keras():
    moved = embedding_steps()
    assert moved["repeats"] == [1, 2, 4]
    assert moved["torch"] == pytest.approx([-0.1, -0.1, -0.1], abs=1e-6)
    root = math.sqrt(2) * 0.1
    assert moved["keras"] == pytest.approx([-0.1, -root, -0.2], abs=1e-5)
