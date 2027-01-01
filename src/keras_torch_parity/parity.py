"""Forward and gradient comparison between the PyTorch and the Keras model."""

import math
from dataclasses import dataclass, replace

import keras
import numpy as np
import tensorflow as tf
import torch

from . import mapping
from .spec import ModelSpec
from .tf_model import TfDecoder, TfOptions, signature_default
from .tf_model import next_symbol_loss as tf_loss
from .torch_model import TorchDecoder
from .torch_model import next_symbol_loss as torch_loss

LOGIT_TOLERANCE = 1e-4
GRADIENT_TOLERANCE = 1e-3


@dataclass(frozen=True)
class Parity:
    """Largest logit and gradient differences between the two models on one batch."""

    max_abs_logit_difference: float
    max_relative_gradient_difference: float
    worst_parameter: str
    torch_loss: float
    tf_loss: float


def torch_arrays(model: TorchDecoder) -> dict[str, np.ndarray]:
    return {n: p.detach().cpu().numpy().copy() for n, p in model.named_parameters()}


def copy_weights(torch_model: TorchDecoder, tf_model: TfDecoder) -> None:
    """Copy every PyTorch parameter into the Keras model through the mapping table."""
    arrays = mapping.to_tf(torch_arrays(torch_model), tf_model.spec, tf_model.variant)
    for name, variable in tf_model.named_weights().items():
        variable.assign(arrays[name])


def torch_logits(model: TorchDecoder, inputs: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        return model(torch.as_tensor(inputs, dtype=torch.long)).numpy()


def tf_logits(model: TfDecoder, inputs: np.ndarray) -> np.ndarray:
    return model(tf.constant(inputs, tf.int32)).numpy()


def torch_loss_and_grads(
    model: TorchDecoder, tokens: np.ndarray, pad_id: int
) -> tuple[float, dict[str, np.ndarray]]:
    inputs = torch.as_tensor(tokens[:, :-1], dtype=torch.long)
    targets = torch.as_tensor(tokens[:, 1:], dtype=torch.long)
    model.zero_grad()
    loss = torch_loss(model(inputs), targets, pad_id)
    loss.backward()
    grads = {n: p.grad.numpy().copy() for n, p in model.named_parameters()}
    return loss.item(), grads


def tf_loss_and_grads(
    model: TfDecoder, tokens: np.ndarray, pad_id: int
) -> tuple[float, dict[str, np.ndarray]]:
    inputs = tf.constant(tokens[:, :-1], tf.int32)
    targets = tf.constant(tokens[:, 1:], tf.int32)
    named = model.named_weights()
    with tf.GradientTape() as tape:
        loss = tf_loss(model(inputs), targets, pad_id)
    grads = tape.gradient(loss, list(named.values()))
    dense = [tf.convert_to_tensor(g).numpy() for g in grads]
    return float(loss), dict(zip(named, dense, strict=True))


def relative_difference(value: np.ndarray, reference: np.ndarray) -> float:
    """max|value - reference| / max|reference|, or 0 when both are zero everywhere."""
    gap = float(np.abs(value - reference).max())
    scale = float(np.abs(reference).max())
    if scale == 0.0:
        return 0.0 if gap == 0.0 else math.inf
    return gap / scale


def compare(
    torch_model: TorchDecoder, tf_model: TfDecoder, tokens: np.ndarray, pad_id: int
) -> Parity:
    """Logits and gradients of both models on one batch of padded sequences."""
    inputs = tokens[:, :-1]
    logit_gap = np.abs(torch_logits(torch_model, inputs) - tf_logits(tf_model, inputs))
    torch_value, torch_grads = torch_loss_and_grads(torch_model, tokens, pad_id)
    tf_value, tf_grads = tf_loss_and_grads(tf_model, tokens, pad_id)
    back = mapping.to_torch(tf_grads, tf_model.spec, tf_model.variant)
    relative = {n: relative_difference(back[n], torch_grads[n]) for n in torch_grads}
    worst = max(relative, key=relative.get)
    return Parity(
        max_abs_logit_difference=float(logit_gap.max()),
        max_relative_gradient_difference=relative[worst],
        worst_parameter=worst,
        torch_loss=torch_value,
        tf_loss=tf_value,
    )


def single_setting_changes(spec: ModelSpec, aligned: TfOptions) -> dict[str, TfOptions]:
    """Aligned options with exactly one setting moved, for the cause search."""
    eps = signature_default(keras.layers.LayerNormalization.__init__, "epsilon")
    return {
        "layer_norm_eps": replace(aligned, layer_norm_eps=eps),
        "gelu_tanh": replace(aligned, gelu_approximate=True),
        "attention_scale": replace(
            aligned, attention_scale=1 / math.sqrt(spec.d_model)
        ),
        "mask_value": replace(aligned, mask_value=-1e9),
        "softmax_float64": replace(aligned, softmax_dtype="float64"),
    }
