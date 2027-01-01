import keras
import numpy as np
import pytest
import tensorflow as tf
import torch

LR, BETA_1, BETA_2, DECAY = 0.01, 0.9, 0.999, 0.05


def reference(weights, gradients, epsilon, epsilon_hat_form, decay=DECAY):
    """AdamW on dense arrays, following the update lines of the installed sources."""
    w = np.array(weights, dtype=np.float64)
    m = np.zeros_like(w)
    v = np.zeros_like(w)
    for t, g in enumerate(gradients, start=1):
        w = w * (1 - LR * decay)
        m = BETA_1 * m + (1 - BETA_1) * g
        v = BETA_2 * v + (1 - BETA_2) * g * g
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


@pytest.mark.parametrize("epsilon", [1e-8, 0.05])
@pytest.mark.parametrize("as_rows", [False, True])
def test_keras_adamw_follows_its_reference(epsilon, as_rows):
    # With as_rows the gradient is a tf.IndexedSlices, as an Embedding makes it.
    variable = keras.Variable(START.astype("float32"))
    optimizer = keras.optimizers.AdamW(
        learning_rate=LR,
        beta_1=BETA_1,
        beta_2=BETA_2,
        epsilon=epsilon,
        weight_decay=DECAY,
    )
    for g in GRADIENTS:
        if as_rows:
            rows = np.flatnonzero(np.abs(g).sum(axis=1))
            grad = tf.IndexedSlices(
                tf.constant(g[rows], tf.float32),
                tf.constant(rows, tf.int64),
                tf.constant(g.shape, tf.int64),
            )
        else:
            grad = tf.constant(g, tf.float32)
        optimizer.apply([grad], [variable])
    expected = reference(START, GRADIENTS, epsilon, epsilon_hat_form=True)
    np.testing.assert_allclose(variable.numpy(), expected, rtol=2e-5, atol=2e-6)
