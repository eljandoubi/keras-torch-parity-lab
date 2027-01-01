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
PROBE_LR = 0.1
TORCH_GELU = {"none": "exact (erf)", "tanh": "tanh"}
KERAS_GELU = {False: "exact (erf)", True: "tanh"}


def torch_optimizer_defaults() -> dict[str, Any]:
    """Every constructor default of torch.optim.AdamW."""
    parameters = inspect.signature(torch.optim.AdamW.__init__).parameters
    return {k: v.default for k, v in parameters.items() if v.default is not v.empty}


def keras_optimizer_defaults() -> dict[str, Any]:
    """Every constructor default of keras.optimizers.AdamW."""
    parameters = inspect.signature(keras.optimizers.AdamW.__init__).parameters
    return {k: v.default for k, v in parameters.items() if v.default is not v.empty}


def _init_call(method: Any, tensor: str) -> str:
    """First torch init call on one tensor in a method, written name(arguments)."""
    pattern = rf"(\w+_)\({re.escape(tensor)}(?:, (.*))?\)$"
    found = re.search(pattern, inspect.getsource(method), re.MULTILINE)
    if found is None:
        raise ValueError(f"no init call on {tensor} in {method.__qualname__}")
    return f"{found[1]}({found[2] or ''})"


def torch_initialisers() -> dict[str, str]:
    """Init call on each torch tensor of the table, read from the reset methods."""
    linear = nn.Linear.reset_parameters
    attention = nn.MultiheadAttention._reset_parameters
    return {
        "linear.kernel": _init_call(linear, "self.weight"),
        "linear.bias": _init_call(linear, "self.bias"),
        "attention.in_proj": _init_call(attention, "self.in_proj_weight"),
        "attention.bias": _init_call(attention, "self.in_proj_bias"),
        "embedding": _init_call(nn.Embedding.reset_parameters, "self.weight"),
    }


def keras_initialisers() -> dict[str, str]:
    """Default initialiser of each Keras tensor of the table, from the signatures."""
    dense = keras.layers.Dense.__init__
    attention = keras.layers.MultiHeadAttention.__init__
    embedding = keras.layers.Embedding.__init__
    return {
        "dense.kernel": signature_default(dense, "kernel_initializer"),
        "dense.bias": signature_default(dense, "bias_initializer"),
        "attention.kernel": signature_default(attention, "kernel_initializer"),
        "attention.bias": signature_default(attention, "bias_initializer"),
        "embedding": signature_default(embedding, "embeddings_initializer"),
    }


def _derived(form: str, found: str, derived_for: str) -> str:
    """A closed form with the initialiser it was derived for, refused for another."""
    if found != derived_for:
        raise ValueError(f"{form} holds for {derived_for}, the default is {found}")
    name = found.split("(")[0]
    return form if form == name else f"{form} ({name})"


def initialisation_cells(checks: dict[str, bool]) -> dict[str, tuple[str, str]]:
    """PyTorch and Keras cells of rows D2 to D6, refused if a source check fails."""
    t, k = torch_initialisers(), keras_initialisers()
    kaiming = "kaiming_uniform_(a=math.sqrt(5))"
    fan_in = "U(-b, b), b = 1/sqrt(fan_in)"
    glorot = "U(-b, b), b = sqrt(6/(fan_in+fan_out))"
    in_proj = _derived(
        "U(-b, b), b = sqrt(6/(4d))", t["attention.in_proj"], "xavier_uniform_()"
    )
    t_zero = _derived("0", t["attention.bias"], "constant_(0.0)")
    k_kernel = _derived(
        "U(-b, b), b = sqrt(6/(2d))", k["attention.kernel"], "glorot_uniform"
    )
    k_zero = _derived("zeros", k["attention.bias"], "zeros")
    mean = signature_default(nn.init.normal_, "mean")
    std = signature_default(nn.init.normal_, "std")
    layer = keras.layers.Embedding(PROBE_VOCAB, PROBE_WIDTH)
    bounds = layer.embeddings_initializer.get_config()
    linear = "torch Linear kernel is kaiming_uniform_ with a=sqrt(5)"
    limit = "keras GlorotUniform limit is sqrt(6 / (fan_in + fan_out))"
    return {
        "D2": (
            _quoted(_derived(fan_in, t["linear.kernel"], kaiming), checks, linear),
            _quoted(
                _derived(glorot, k["dense.kernel"], "glorot_uniform"), checks, limit
            ),
        ),
        "D3": (
            _quoted(
                _derived(fan_in, t["linear.bias"], "uniform_(-bound, bound)"),
                checks,
                "torch Linear bias is uniform in 1/sqrt(fan_in)",
            ),
            _derived("zeros", k["dense.bias"], "zeros"),
        ),
        "D4": (
            _quoted(
                f"in {in_proj}; out as Linear, b = 1/sqrt(d); biases {t_zero}",
                checks,
                "torch attention input projection is xavier_uniform_",
                linear,
                "torch attention biases are zero",
            ),
            _quoted(f"all four {k_kernel}; biases {k_zero}", checks, limit),
        ),
        "D5": (
            _quoted(
                _derived(
                    f"normal, mean {mean:g}, std {std:g}", t["embedding"], "normal_()"
                ),
                checks,
                "torch Embedding is normal_ with mean 0 and std 1",
            ),
            f"U({bounds['minval']:g}, {bounds['maxval']:g}) ({k['embedding']})",
        ),
        "D6": (
            _quoted(
                _derived("as Linear, b = 1/sqrt(d)", t["linear.kernel"], kaiming),
                checks,
                linear,
            ),
            _quoted(
                _derived(
                    "as Dense, b = sqrt(6/(d+vocab))",
                    k["dense.kernel"],
                    "glorot_uniform",
                ),
                checks,
                limit,
            ),
        ),
    }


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


def closed_forms(width: int = PROBE_WIDTH) -> dict[str, dict[str, float | None]]:
    """Bound (None if unbounded) and std implied by the source for each tensor."""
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
        "torch.embedding": {"bound": None, "std": 1.0},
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


def zero_gradient_step(width: int = 3) -> dict[str, dict[str, float]]:
    """Mean of each kind of weight after one AdamW step from 1 with a zero gradient."""
    kinds = ("kernel", "bias", "LayerNorm scale", "LayerNorm offset", "embedding")
    t_linear, t_norm = nn.Linear(width, width), nn.LayerNorm(width)
    t_embedding = nn.Embedding(width, width)
    k_dense, k_norm = keras.layers.Dense(width), keras.layers.LayerNormalization()
    k_embedding = keras.layers.Embedding(width, width)
    k_dense.build((None, width))
    k_norm.build((None, width))
    k_embedding.build((None,))
    params = (t_linear.weight, t_linear.bias, t_norm.weight, t_norm.bias)
    params += (t_embedding.weight,)
    variables = (k_dense.kernel, k_dense.bias, k_norm.gamma, k_norm.beta)
    variables += (k_embedding.embeddings,)
    with torch.no_grad():
        for p in params:
            p.fill_(1.0)
            p.grad = torch.zeros_like(p)
    torch.optim.AdamW(params, lr=PROBE_LR).step()
    for variable in variables:
        variable.assign(np.ones(variable.shape, dtype="float32"))
    zeros = [tf.zeros(v.shape) for v in variables]
    keras.optimizers.AdamW(learning_rate=PROBE_LR).apply(zeros, list(variables))
    return {
        "torch": {
            k: float(p.detach().mean()) for k, p in zip(kinds, params, strict=True)
        },
        "keras": {
            k: float(v.numpy().mean()) for k, v in zip(kinds, variables, strict=True)
        },
    }


def _decayed(means: dict[str, float]) -> str:
    """The kinds of weight that a zero-gradient AdamW step moved below their start."""
    moved = [kind for kind, value in means.items() if value < 1.0]
    return ", ".join(moved) if moved else "none"


def embedding_steps(repeats: tuple[int, ...] = (1, 2, 4)) -> dict[str, list[Any]]:
    """Embedding weight after one Adam step from zero, when its id occurs n times."""
    lr, eps = PROBE_LR, 1e-8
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


def _growth(steps: list[float], repeats: list[int], lr: float) -> str:
    """How the first Adam step of an embedding row grows with the count n of its id."""
    if all(abs(abs(s) - lr) < 1e-4 for s in steps):
        return "lr, whatever n"
    pairs = zip(steps, repeats, strict=True)
    if all(abs(abs(s) - lr * math.sqrt(n)) < 1e-4 for s, n in pairs):
        return "lr times sqrt(n)"
    return "steps " + ", ".join(f"{s:.4f}" for s in steps)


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
    torch_attention = inspect.getsource(F.multi_head_attention_forward)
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
            0
            <= torch_attention.find("= softmax(attn_output_weights, dim=-1)")
            < torch_attention.find("= dropout(attn_output_weights, p=dropout_p)")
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
        "torch attention softmax has no dtype, so it keeps the dtype of the scores": (
            "= softmax(attn_output_weights, dim=-1)" in torch_attention
        ),
    }


def _quoted(text: str, checks: dict[str, bool], *statements: str) -> str:
    """Cell text that rests on statements about the source, refused if one is false."""
    for statement in statements:
        if not checks[statement]:
            raise ValueError(f"the installed source no longer shows that {statement}")
    return text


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


def _compared(row_id, item, cells: tuple[str, str], stage="") -> dict[str, Any]:
    """A row whose two cells were read or derived from each library."""
    return _row(row_id, item, *cells, cells[0] == cells[1], stage)


def read_defaults() -> dict[str, Any]:
    """The defaults table with the measurements and source checks behind it."""
    t_opt, k_opt = torch_optimizer_defaults(), keras_optimizer_defaults()
    checks = source_checks()
    cells = initialisation_cells(checks)
    t_eps = signature_default(nn.LayerNorm.__init__, "eps")
    k_eps = signature_default(keras.layers.LayerNormalization.__init__, "epsilon")
    t_gelu = TORCH_GELU[signature_default(nn.GELU.__init__, "approximate")]
    k_gelu = KERAS_GELU[signature_default(keras.activations.gelu, "approximate")]
    ops_gelu = KERAS_GELU[signature_default(keras.ops.gelu, "approximate")]
    t_drop = signature_default(nn.MultiheadAttention.__init__, "dropout")
    k_drop = signature_default(keras.layers.MultiHeadAttention.__init__, "dropout")
    constants = _mask_constants()
    fused, layer = constants["keras_fused_attention"], constants["keras_softmax_layer"]
    step = one_step()
    embedding = embedding_steps()
    zero = zero_gradient_step()
    t_decay = _quoted(
        "yes",
        checks,
        "torch weight decay multiplies the weight by 1 - lr * weight_decay",
    )
    k_decay = _quoted(
        "yes",
        checks,
        "keras weight decay subtracts variable * wd * lr before the update",
    )
    t_epsilon = _quoted(
        "added after the bias correction of v",
        checks,
        "torch epsilon is added after the second moment bias correction",
    )
    k_epsilon = _quoted(
        "added to sqrt(v) before the step size correction",
        checks,
        "keras epsilon is added to sqrt(v) before the step size correction",
    )
    t_placement = _quoted(
        "on the softmax output",
        checks,
        "torch applies attention dropout to the softmax output",
    )
    k_placement = _quoted(
        "on the softmax output",
        checks,
        "keras applies attention dropout after the softmax",
    )
    t_softmax = _quoted(
        "float32",
        checks,
        "torch attention softmax has no dtype, so it keeps the dtype of the scores",
    )
    k_softmax = _quoted(
        "float32", checks, "keras fused attention softmax runs in at least float32"
    )
    t_mask = _quoted("-inf", checks, "torch attention mask becomes minus infinity")
    repeats = embedding["repeats"]
    t_growth = _quoted(
        _growth(embedding["torch"], repeats, PROBE_LR),
        checks,
        "torch Embedding returns a dense gradient unless sparse=True is passed",
    )
    k_growth = _quoted(
        _growth(embedding["keras"], repeats, PROBE_LR),
        checks,
        "keras square is applied to the values of each IndexedSlices slice",
        "keras Adam squares the gradient as it is given, before any sum of slices",
    )
    rows = [
        _row("D1", "LayerNorm epsilon", t_eps, k_eps, t_eps == k_eps, "K1"),
        _compared("D2", "Dense or Linear kernel", cells["D2"], "K2"),
        _compared("D3", "Dense or Linear bias", cells["D3"], "K2"),
        _compared("D4", "Attention projections", cells["D4"], "K2"),
        _compared("D5", "Embedding", cells["D5"], "K3"),
        _compared("D6", "Output layer", cells["D6"], "K4"),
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
        _compared("D9", "Where epsilon enters", (t_epsilon, k_epsilon)),
        _row(
            "D10",
            "AdamW weight decay",
            t_opt["weight_decay"],
            k_opt["weight_decay"],
            t_opt["weight_decay"] == k_opt["weight_decay"],
            "K6",
        ),
        _compared("D11", "Decay decoupled from the gradient", (t_decay, k_decay)),
        _compared("D12", "Decay scaled by the learning rate", (t_decay, k_decay)),
        _compared(
            "D13",
            "Variables that decay",
            (_decayed(zero["torch"]), _decayed(zero["keras"])),
        ),
        _row(
            "D14",
            "GELU form of nn.GELU and keras.activations.gelu",
            t_gelu,
            f"{k_gelu}; {ops_gelu} in keras.ops.gelu",
            t_gelu == k_gelu,
        ),
        _row("D15", "Attention dropout rate", t_drop, k_drop, t_drop == k_drop),
        _compared("D16", "Attention dropout placement", (t_placement, k_placement)),
        _compared(
            "D17",
            "Attention mask constant",
            (t_mask, f"{fused:.4e} fused, {layer:g} Softmax layer"),
        ),
        _compared(
            "D18", "Softmax precision for float32 scores", (t_softmax, k_softmax)
        ),
        _row(
            "D19",
            "Learning rate",
            t_opt["lr"],
            k_opt["learning_rate"],
            t_opt["lr"] == k_opt["learning_rate"],
        ),
        _compared(
            "D20",
            "First Adam step of an embedding row whose id occurs n times in a batch",
            (t_growth, k_growth),
            "K7",
        ),
    ]
    return {
        "rows": rows,
        "initialisation_samples": sample_initialisations(),
        "initialisation_closed_forms": closed_forms(),
        "one_adam_step_from_2_with_gradient_1_lr_0.1_eps_0.5": step,
        "embedding_adam_step_from_zero_lr_0.1_ids_1_2_4": embedding,
        "zero_gradient_step_mean_by_weight": zero,
        "source_checks": checks,
    }
