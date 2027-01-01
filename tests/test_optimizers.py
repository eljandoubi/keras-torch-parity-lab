import keras
import numpy as np
import pytest
import tensorflow as tf
import torch

LR, BETA_1, BETA_2, DECAY = 0.01, 0.9, 0.999, 0.05


def reference(weights, gradients, epsilon, epsilon_hat_form, decay=DECAY, squares=None):
    """AdamW on dense arrays as in the installed sources; squares feed the moment."""
    w = np.array(weights, dtype=np.float64)
    m = np.zeros_like(w)
    v = np.zeros_like(w)
    squares = squares or [g * g for g in gradients]
    for t, (g, square) in enumerate(zip(gradients, squares, strict=True), start=1):
        w = w * (1 - LR * decay)
        m = BETA_1 * m + (1 - BETA_1) * g
        v = BETA_2 * v + (1 - BETA_2) * square
        if epsilon_hat_form:
            step = LR * np.sqrt(1 - BETA_2**t) / (1 - BETA_1**t)
            w = w - step * m / (np.sqrt(v) + epsilon)
        else:
            denominator = np.sqrt(v / (1 - BETA_2**t)) + epsilon
            w = w - LR / (1 - BETA_1**t) * m / denominator
    return w


GRADIENTS = [
    np.array([[0.5, -0.2], [0.0, 0.0], [0.0, 0.0]]),
    np.array([[0.0, 0.0], [0.3, 0.1], [0.0, 0.0]]),
    np.array([[0.2, 0.4], [0.0, 0.0], [-0.6, 0.1]]),
    np.array([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]]),
]
START = np.array([[1.0, -1.0], [0.5, 2.0], [-0.3, 0.8]])


@pytest.mark.parametrize("epsilon", [1e-8, 0.05])
def test_torch_adamw_follows_its_reference(epsilon):
    param = torch.nn.Parameter(torch.tensor(START, dtype=torch.float64))
    optimizer = torch.optim.AdamW(
        [param], lr=LR, betas=(BETA_1, BETA_2), eps=epsilon, weight_decay=DECAY
    )
    for g in GRADIENTS:
        param.grad = torch.tensor(g, dtype=torch.float64)
        optimizer.step()
    expected = reference(START, GRADIENTS, epsilon, epsilon_hat_form=False)
    np.testing.assert_allclose(param.detach().numpy(), expected, rtol=1e-9, atol=1e-12)


def as_slices(g, repeated):
    """g as a tf.IndexedSlices; repeated gives each row as two half slices."""
    # A token that occurs twice in a batch gives two slices of one row, as an
    # Embedding does; added up, the slices give back g.
    rows = np.flatnonzero(np.abs(g).sum(axis=1))
    values = g[rows]
    if repeated:
        rows = np.concatenate([rows, rows])
        values = np.concatenate([values / 2, values / 2])
    return tf.IndexedSlices(
        tf.constant(values, tf.float32),
        tf.constant(rows, tf.int64),
        tf.constant(g.shape, tf.int64),
    )


def keras_after(layout, epsilon, densify=False):
    variable = keras.Variable(START.astype("float32"))
    optimizer = keras.optimizers.AdamW(
        learning_rate=LR,
        beta_1=BETA_1,
        beta_2=BETA_2,
        epsilon=epsilon,
        weight_decay=DECAY,
    )
    for g in GRADIENTS:
        grad = tf.constant(g, tf.float32)
        if layout != "dense":
            grad = as_slices(g, repeated=layout == "repeated rows")
        if densify:
            grad = tf.convert_to_tensor(grad)
        optimizer.apply([grad], [variable])
    return variable.numpy()


@pytest.mark.parametrize("epsilon", [1e-8, 0.05])
@pytest.mark.parametrize("layout", ["dense", "rows"])
def test_keras_adamw_follows_its_reference(epsilon, layout):
    expected = reference(START, GRADIENTS, epsilon, epsilon_hat_form=True)
    np.testing.assert_allclose(
        keras_after(layout, epsilon), expected, rtol=2e-5, atol=2e-6
    )


@pytest.mark.parametrize("epsilon", [1e-8, 0.05])
def test_keras_builds_the_second_moment_from_the_square_of_each_slice(epsilon):
    # Two half slices of g give (g / 2) ** 2 twice, which is g * g / 2, not g * g.
    halves = [g * g / 2 for g in GRADIENTS]
    expected = reference(START, GRADIENTS, epsilon, True, squares=halves)
    np.testing.assert_allclose(
        keras_after("repeated rows", epsilon), expected, rtol=2e-5, atol=2e-6
    )


def test_repeated_rows_move_farther_than_the_dense_update():
    dense = reference(START, GRADIENTS, 1e-8, epsilon_hat_form=True)
    repeated = keras_after("repeated rows", 1e-8)
    assert np.abs(repeated - dense).max() > 1e-3
    assert np.abs(repeated - START).sum() > np.abs(dense - START).sum()


@pytest.mark.parametrize("epsilon", [1e-8, 0.05])
def test_a_dense_gradient_gives_back_the_dense_update(epsilon):
    expected = reference(START, GRADIENTS, epsilon, epsilon_hat_form=True)
    dense = keras_after("repeated rows", epsilon, densify=True)
    np.testing.assert_allclose(dense, expected, rtol=2e-5, atol=2e-6)
