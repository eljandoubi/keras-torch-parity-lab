"""Read, from the installed libraries, the defaults that matter for this model."""

import importlib
import inspect
import math
import re
from typing import Any

import keras
import numpy as np
import tensorflow as tf
import torch
import torch.nn.functional as F
from torch import nn

from .tf_model import signature_default

PROBE_WIDTH = 512
PROBE_VOCAB = 2000


def torch_optimizer_defaults() -> dict[str, Any]:
    """Every constructor default of torch.optim.AdamW."""
    parameters = inspect.signature(torch.optim.AdamW.__init__).parameters
    return {k: v.default for k, v in parameters.items() if v.default is not v.empty}


def keras_optimizer_defaults() -> dict[str, Any]:
    """Every constructor default of keras.optimizers.AdamW."""
    parameters = inspect.signature(keras.optimizers.AdamW.__init__).parameters
    return {k: v.default for k, v in parameters.items() if v.default is not v.empty}


def _stats(values: np.ndarray) -> dict[str, float]:
    flat = np.asarray(values).ravel()
    return {
        "min": float(flat.min()),
        "max": float(flat.max()),
        "std": float(flat.std()),
    }


def sample_initialisations(width: int = PROBE_WIDTH) -> dict[str, dict[str, float]]:
    """Statistics of freshly initialised weights on layers wide enough to measure."""
    torch.manual_seed(0)
    keras.utils.set_random_seed(0)
    heads = 8
    linear = nn.Linear(width, 4 * width)
    attention = nn.MultiheadAttention(width, heads, batch_first=True)
    dense = keras.layers.Dense(4 * width)
    dense.build((None, width))
    mha = keras.layers.MultiHeadAttention(num_heads=heads, key_dim=width // heads)
    mha(keras.ops.zeros((1, 2, width)), keras.ops.zeros((1, 2, width)))
    kernels = [mha.query_dense, mha.key_dense, mha.value_dense, mha.output_dense]
    biases = [layer.bias.numpy() for layer in kernels]
    embedding = keras.layers.Embedding(PROBE_VOCAB, width)
    embedding.build((None,))
    attention_biases = [attention.in_proj_bias, attention.out_proj.bias]
    return {
        "torch.linear.kernel": _stats(linear.weight.detach().numpy()),
        "torch.linear.bias": _stats(linear.bias.detach().numpy()),
        "torch.attention.in_proj": _stats(attention.in_proj_weight.detach().numpy()),
        "torch.attention.out_proj": _stats(attention.out_proj.weight.detach().numpy()),
        "torch.attention.bias": _stats(
            np.concatenate([b.detach().numpy() for b in attention_biases])
        ),
        "torch.embedding": _stats(
            nn.Embedding(PROBE_VOCAB, width).weight.detach().numpy()
        ),
        "keras.dense.kernel": _stats(dense.kernel.numpy()),
        "keras.dense.bias": _stats(dense.bias.numpy()),
        "keras.attention.kernel": _stats(
            np.concatenate([layer.kernel.numpy().ravel() for layer in kernels])
        ),
        "keras.attention.bias": _stats(np.concatenate([b.ravel() for b in biases])),
        "keras.embedding": _stats(embedding.embeddings.numpy()),
    }


def closed_forms(width: int = PROBE_WIDTH) -> dict[str, dict[str, float]]:
    """Bound and standard deviation implied by the source for each sampled tensor."""
    fan_out = 4 * width
    embedding = keras.layers.Embedding(PROBE_VOCAB, width).embeddings_initializer
    keras_embedding_bound = float(embedding.get_config()["maxval"])

    def uniform(bound: float) -> dict[str, float]:
        return {"bound": bound, "std": bound / math.sqrt(3)}

    return {
        "torch.linear.kernel": uniform(1 / math.sqrt(width)),
        "torch.linear.bias": uniform(1 / math.sqrt(width)),
        "torch.attention.in_proj": uniform(math.sqrt(6 / (width + 3 * width))),
        "torch.attention.out_proj": uniform(1 / math.sqrt(width)),
        "torch.attention.bias": {"bound": 0.0, "std": 0.0},
        "torch.embedding": {"bound": math.inf, "std": 1.0},
        "keras.dense.kernel": uniform(math.sqrt(6 / (width + fan_out))),
        "keras.dense.bias": {"bound": 0.0, "std": 0.0},
        "keras.attention.kernel": uniform(math.sqrt(6 / (width + width))),
        "keras.attention.bias": {"bound": 0.0, "std": 0.0},
        "keras.embedding": uniform(keras_embedding_bound),
    }


def one_step(
    weight_decay: float | None = None, epsilon: float = 0.5
) -> dict[str, float]:
    """Weight after one step from 2.0 with gradient 1.0 (None: default decay)."""
    lr, start, grad = 0.1, 2.0, 1.0
    torch_kwargs: dict[str, Any] = {"lr": lr, "eps": epsilon}
    keras_kwargs: dict[str, Any] = {"learning_rate": lr, "epsilon": epsilon}
    if weight_decay is not None:
        torch_kwargs["weight_decay"] = keras_kwargs["weight_decay"] = weight_decay
    param = nn.Parameter(torch.tensor([start]))
    param.grad = torch.tensor([grad])
    torch.optim.AdamW([param], **torch_kwargs).step()
    variable = keras.Variable([start])
    keras.optimizers.AdamW(**keras_kwargs).apply([tf.constant([grad])], [variable])
    return {"torch": float(param.item()), "keras": float(variable.numpy()[0])}


def zero_gradient_step(width: int = 3) -> dict[str, list[float]]:
    """Each library's own decay on a bias and a kernel when the gradient is zero."""
    lr = 0.1
    dense = keras.layers.Dense(width)
    dense.build((None, width))
    linear = nn.Linear(width, width)
    with torch.no_grad():
        linear.weight.fill_(1.0)
        linear.bias.fill_(1.0)
    for variable in dense.trainable_variables:
        variable.assign(np.ones(variable.shape, dtype="float32"))
    for p in linear.parameters():
        p.grad = torch.zeros_like(p)
    torch.optim.AdamW(linear.parameters(), lr=lr).step()
    optimizer = keras.optimizers.AdamW(learning_rate=lr)
    zeros = [tf.zeros(v.shape) for v in dense.trainable_variables]
    optimizer.apply(zeros, dense.trainable_variables)
    return {
        "torch": [float(p.detach().mean()) for p in (linear.weight, linear.bias)],
        "keras": [float(v.numpy().mean()) for v in (dense.kernel, dense.bias)],
    }


def embedding_steps(repeats: tuple[int, ...] = (1, 2, 4)) -> dict[str, list[Any]]:
    """Embedding weight after one Adam step from zero, when its id occurs n times."""
    lr, eps = 0.1, 1e-8
    moved: dict[str, list[Any]] = {"repeats": list(repeats), "torch": [], "keras": []}
    for n in repeats:
        layer = nn.Embedding(2, 1)
        with torch.no_grad():
            layer.weight.zero_()
        layer(torch.zeros(n, dtype=torch.long)).sum().backward()
        torch.optim.Adam(layer.parameters(), lr=lr, eps=eps).step()
        moved["torch"].append(float(layer.weight.detach()[0, 0]))
        embedding = keras.layers.Embedding(2, 1, embeddings_initializer="zeros")
        embedding.build((None,))
        variables = embedding.trainable_variables
        with tf.GradientTape() as tape:
            loss = tf.reduce_sum(embedding(tf.zeros(n, tf.int32)))
        grads = tape.gradient(loss, variables)
        keras.optimizers.Adam(learning_rate=lr, epsilon=eps).apply(grads, variables)
        moved["keras"].append(float(embedding.embeddings.numpy()[0, 0]))
    return moved


def _mask_constants() -> dict[str, float | None]:
    from keras.src.backend.tensorflow.ops.nn import _get_large_negative
    from keras.src.layers.activations.softmax import _large_negative_number

    return {
        "keras_softmax_layer": float(_large_negative_number("float32")),
        "keras_fused_attention": float(_get_large_negative("float32")),
    }


def source_checks() -> dict[str, bool]:
    """Statements about the installed source that the table quotes."""
    from keras.src.backend.tensorflow import optimizer as keras_tf_optimizer
    from keras.src.backend.tensorflow import sparse as keras_tf_sparse
    from keras.src.backend.tensorflow.ops import nn as keras_tf_nn
    from keras.src.backend.tensorflow.ops import numpy as keras_tf_numpy

    attention_source = inspect.getsource(
        keras.layers.MultiHeadAttention._compute_attention
    )
    adam_step = inspect.getsource(keras.optimizers.Adam.update_step)
    torch_adam_module = importlib.import_module("torch.optim.adam")
    torch_adam = inspect.getsource(torch_adam_module._single_tensor_adam)
    sparse_source = inspect.getsource(keras_tf_sparse.elementwise_unary)
    return {
        "torch Embedding returns a dense gradient unless sparse=True is passed": (
            signature_default(nn.Embedding.__init__, "sparse") is False
        ),
        "keras square is applied to the values of each IndexedSlices slice": (
            re.search(
                r"@sparse\.elementwise_unary\s+def square\(",
                inspect.getsource(keras_tf_numpy),
            )
            is not None
            and "isinstance(x, tf.IndexedSlices)" in sparse_source
            and "func(x.values" in sparse_source
        ),
        "keras Adam squares the gradient as it is given, before any sum of slices": (
            "numpy.square(gradient)" in adam_step
        ),
        "torch Linear kernel is kaiming_uniform_ with a=sqrt(5)": (
            "init.kaiming_uniform_(self.weight, a=math.sqrt(5))"
            in inspect.getsource(nn.Linear.reset_parameters)
        ),
        "torch Linear bias is uniform in 1/sqrt(fan_in)": (
            "bound = 1 / math.sqrt(fan_in)"
            in inspect.getsource(nn.Linear.reset_parameters)
        ),
        "torch attention input projection is xavier_uniform_": (
            "xavier_uniform_(self.in_proj_weight)"
            in inspect.getsource(nn.MultiheadAttention._reset_parameters)
        ),
        "torch attention biases are zero": (
            "constant_(self.in_proj_bias, 0.0)"
            in inspect.getsource(nn.MultiheadAttention._reset_parameters)
            and "constant_(self.out_proj.bias, 0.0)"
            in inspect.getsource(nn.MultiheadAttention._reset_parameters)
        ),
        "torch Embedding is normal_ with mean 0 and std 1": (
            "init.normal_(self.weight)"
            in inspect.getsource(nn.Embedding.reset_parameters)
        ),
        "keras GlorotUniform limit is sqrt(6 / (fan_in + fan_out))": (
            "sqrt(6 / (fan_in + fan_out))"
            in inspect.getdoc(keras.initializers.GlorotUniform)
        ),
        "torch epsilon is added after the second moment bias correction": (
            "denom = (exp_avg_sq.sqrt() / bias_correction2_sqrt).add_(eps)"
            in torch_adam
        ),
        "keras epsilon is added to sqrt(v) before the step size correction": (
            "sqrt(1 - beta_2_power)" in adam_step
            and "numpy.sqrt(v), self.epsilon" in adam_step
        ),
        "torch weight decay multiplies the weight by 1 - lr * weight_decay": (
            "param.mul_(1 - lr * weight_decay)" in torch_adam
        ),
        "keras weight decay subtracts variable * wd * lr before the update": (
            "variable.assign_sub(variable * wd * lr)"
            in inspect.getsource(keras_tf_optimizer.TFOptimizer._apply_weight_decay)
        ),
        "torch attention mask becomes minus infinity": (
            'float("-inf")' in inspect.getsource(F._canonical_mask)
        ),
        "torch applies attention dropout to the softmax output": (
            "attn_weight = torch.dropout(attn_weight, dropout_p, train=True)"
            in inspect.getsource(F)
        ),
        "keras applies attention dropout after the softmax": (
            0
            <= attention_source.find("_masked_softmax(")
            < attention_source.find("self._dropout_layer(")
        ),
        "keras fused attention softmax runs in at least float32": (
            'result_type(padded_logits.dtype, "float32")'
            in inspect.getsource(keras_tf_nn._dot_product_attention_xla)
        ),
    }


def _text(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


def _row(row_id, item, torch_value, keras_value, same, stage="") -> dict[str, Any]:
    return {
        "id": row_id,
        "item": item,
        "torch": _text(torch_value),
        "keras": _text(keras_value),
        "same": bool(same),
        "stage": stage,
    }


def read_defaults() -> dict[str, Any]:
    """The defaults table with the measurements and source checks behind it."""
    t_opt, k_opt = torch_optimizer_defaults(), keras_optimizer_defaults()
    t_eps = signature_default(nn.LayerNorm.__init__, "eps")
    k_eps = signature_default(keras.layers.LayerNormalization.__init__, "epsilon")
    t_gelu = signature_default(nn.GELU.__init__, "approximate")
    k_gelu = signature_default(keras.activations.gelu, "approximate")
    t_drop = signature_default(nn.MultiheadAttention.__init__, "dropout")
    k_drop = signature_default(keras.layers.MultiHeadAttention.__init__, "dropout")
    constants = _mask_constants()
    fused, layer = constants["keras_fused_attention"], constants["keras_softmax_layer"]
    step = one_step()
    embedding = embedding_steps()
    embedding_same = all(
        abs(a - b) < 1e-4
        for a, b in zip(embedding["torch"], embedding["keras"], strict=True)
    )
    rows = [
        _row("D1", "LayerNorm epsilon", t_eps, k_eps, t_eps == k_eps, "K1"),
        _row(
            "D2",
            "Dense or Linear kernel",
            "U(-b, b), b = 1/sqrt(fan_in)",
            "U(-b, b), b = sqrt(6/(fan_in+fan_out))",
            False,
            "K2",
        ),
        _row(
            "D3",
            "Dense or Linear bias",
            "U(-b, b), b = 1/sqrt(fan_in)",
            "zeros",
            False,
            "K2",
        ),
        _row(
            "D4",
            "Attention projections",
            "in U(-b, b), b = sqrt(6/(4d)); out U(-b, b), b = 1/sqrt(d); biases 0",
            "all four U(-b, b), b = sqrt(6/(2d)); biases 0",
            False,
            "K2",
        ),
        _row("D5", "Embedding", "normal, mean 0, std 1", "U(-0.05, 0.05)", False, "K3"),
        _row(
            "D6",
            "Output layer",
            "as Linear, b = 1/sqrt(d)",
            "as Dense, b = sqrt(6/(d+vocab))",
            False,
            "K4",
        ),
        _row(
            "D7",
            "Adam epsilon",
            t_opt["eps"],
            k_opt["epsilon"],
            t_opt["eps"] == k_opt["epsilon"],
            "K5",
        ),
        _row(
            "D8",
            "Adam betas",
            t_opt["betas"],
            (k_opt["beta_1"], k_opt["beta_2"]),
            tuple(t_opt["betas"]) == (k_opt["beta_1"], k_opt["beta_2"]),
        ),
        _row(
            "D9",
            "Where epsilon enters",
            "added after the bias correction of v",
            "added to sqrt(v) before the step size correction",
            False,
        ),
        _row(
            "D10",
            "AdamW weight decay",
            t_opt["weight_decay"],
            k_opt["weight_decay"],
            t_opt["weight_decay"] == k_opt["weight_decay"],
            "K6",
        ),
        _row("D11", "Decay decoupled from the gradient", "yes", "yes", True),
        _row("D12", "Decay scaled by the learning rate", "yes", "yes", True),
        _row("D13", "Variables that decay", "all parameters", "all variables", True),
        _row(
            "D14",
            "GELU form",
            "exact (erf)",
            "exact (erf)",
            t_gelu == "none" and k_gelu is False,
        ),
        _row("D15", "Attention dropout rate", t_drop, k_drop, t_drop == k_drop),
        _row(
            "D16",
            "Attention dropout placement",
            "on the softmax output",
            "on the softmax output",
            True,
        ),
        _row(
            "D17",
            "Attention mask constant",
            "-inf",
            f"{fused:.4e} fused, {layer:g} Softmax layer",
            False,
        ),
        _row(
            "D18",
            "Softmax precision for float32 scores",
            "float32",
            "float32",
            True,
        ),
        _row(
            "D19",
            "Learning rate",
            t_opt["lr"],
            k_opt["learning_rate"],
            t_opt["lr"] == k_opt["learning_rate"],
        ),
        _row(
            "D20",
            "First Adam step of an embedding row whose id occurs n times in a batch",
            "lr, whatever n",
            "lr times sqrt(n)",
            embedding_same,
            "K7",
        ),
    ]
    return {
        "rows": rows,
        "initialisation_samples": sample_initialisations(),
        "initialisation_closed_forms": closed_forms(),
        "one_adam_step_from_2_with_gradient_1_lr_0.1_eps_0.5": step,
        "embedding_adam_step_from_zero_lr_0.1_ids_1_2_4": embedding,
        "zero_gradient_step_kernel_bias_mean": zero_gradient_step(),
        "source_checks": source_checks(),
    }
