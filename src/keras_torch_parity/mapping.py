"""Name, shape and transpose table that carries PyTorch weights into Keras."""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from .spec import ModelSpec

KINDS = ("same", "transpose", "heads_in", "heads_bias", "heads_out")


@dataclass(frozen=True)
class Row:
    """A PyTorch tensor, or a slice of its first axis, and the Keras weight it feeds."""

    torch_name: str
    tf_name: str
    kind: str
    tf_shape: tuple[int, ...]
    span: tuple[int, int] | None = None

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"unknown kind {self.kind!r}")


def torch_shapes(spec: ModelSpec) -> dict[str, tuple[int, ...]]:
    """Shapes of the PyTorch parameters, written out by hand."""
    d, f = spec.d_model, spec.mlp_width
    shapes = {
        "tok_emb.weight": (spec.vocab_size, d),
        "pos_emb.weight": (spec.context, d),
    }
    for i in range(spec.n_layer):
        p = f"blocks.{i}"
        shapes |= {
            f"{p}.ln1.weight": (d,),
            f"{p}.ln1.bias": (d,),
            f"{p}.attn.in_proj_weight": (3 * d, d),
            f"{p}.attn.in_proj_bias": (3 * d,),
            f"{p}.attn.out_proj.weight": (d, d),
            f"{p}.attn.out_proj.bias": (d,),
            f"{p}.ln2.weight": (d,),
            f"{p}.ln2.bias": (d,),
            f"{p}.fc1.weight": (f, d),
            f"{p}.fc1.bias": (f,),
            f"{p}.fc2.weight": (d, f),
            f"{p}.fc2.bias": (d,),
        }
    shapes |= {
        "ln_f.weight": (d,),
        "ln_f.bias": (d,),
        "head.weight": (spec.vocab_size, d),
        "head.bias": (spec.vocab_size,),
    }
    return shapes


def mapping_table(spec: ModelSpec, variant: str) -> list[Row]:
    """Rows in the order of the PyTorch parameters; variant is scratch or builtin."""
    if variant not in ("scratch", "builtin"):
        raise ValueError(f"unknown variant {variant!r}")
    d, h, hd, f = spec.d_model, spec.n_head, spec.head_dim, spec.mlp_width
    if variant == "scratch":
        qkv_kernel = ("transpose", (d, d))
        qkv_bias = ("same", (d,))
        out_kernel = ("transpose", (d, d))
    else:
        qkv_kernel = ("heads_in", (d, h, hd))
        qkv_bias = ("heads_bias", (h, hd))
        out_kernel = ("heads_out", (h, hd, d))
    rows = [
        Row("tok_emb.weight", "tok_emb.embeddings", "same", (spec.vocab_size, d)),
        Row("pos_emb.weight", "pos_emb.embeddings", "same", (spec.context, d)),
    ]
    for i in range(spec.n_layer):
        p = f"blocks.{i}"
        rows += [
            Row(f"{p}.ln1.weight", f"{p}.ln1.gamma", "same", (d,)),
            Row(f"{p}.ln1.bias", f"{p}.ln1.beta", "same", (d,)),
        ]
        for j, name in enumerate(("query", "key", "value")):
            span = (j * d, (j + 1) * d)
            rows += [
                Row(
                    f"{p}.attn.in_proj_weight",
                    f"{p}.attn.{name}.kernel",
                    *qkv_kernel,
                    span,
                ),
                Row(f"{p}.attn.in_proj_bias", f"{p}.attn.{name}.bias", *qkv_bias, span),
            ]
        rows += [
            Row(f"{p}.attn.out_proj.weight", f"{p}.attn.output.kernel", *out_kernel),
            Row(f"{p}.attn.out_proj.bias", f"{p}.attn.output.bias", "same", (d,)),
            Row(f"{p}.ln2.weight", f"{p}.ln2.gamma", "same", (d,)),
            Row(f"{p}.ln2.bias", f"{p}.ln2.beta", "same", (d,)),
            Row(f"{p}.fc1.weight", f"{p}.fc1.kernel", "transpose", (d, f)),
            Row(f"{p}.fc1.bias", f"{p}.fc1.bias", "same", (f,)),
            Row(f"{p}.fc2.weight", f"{p}.fc2.kernel", "transpose", (f, d)),
            Row(f"{p}.fc2.bias", f"{p}.fc2.bias", "same", (d,)),
        ]
    rows += [
        Row("ln_f.weight", "ln_f.gamma", "same", (d,)),
        Row("ln_f.bias", "ln_f.beta", "same", (d,)),
        Row("head.weight", "head.kernel", "transpose", (d, spec.vocab_size)),
        Row("head.bias", "head.bias", "same", (spec.vocab_size,)),
    ]
    return rows


def _forward(kind: str, x: np.ndarray, spec: ModelSpec) -> np.ndarray:
    h, hd = spec.n_head, spec.head_dim
    if kind == "same":
        return x
    if kind == "transpose":
        return x.T
    if kind == "heads_in":
        return x.T.reshape(spec.d_model, h, hd)
    if kind == "heads_bias":
        return x.reshape(h, hd)
    if kind == "heads_out":
        return x.T.reshape(h, hd, spec.d_model)
    raise ValueError(f"unknown kind {kind!r}")


def _inverse(kind: str, x: np.ndarray, spec: ModelSpec) -> np.ndarray:
    d = spec.d_model
    if kind == "same":
        return x
    if kind == "transpose":
        return x.T
    if kind in ("heads_in", "heads_out"):
        return x.reshape(d, d).T
    if kind == "heads_bias":
        return x.reshape(d)
    raise ValueError(f"unknown kind {kind!r}")


def to_tf(
    torch_arrays: Mapping[str, np.ndarray], spec: ModelSpec, variant: str
) -> dict[str, np.ndarray]:
    """PyTorch arrays in, Keras-layout arrays out, keyed by Keras weight name."""
    out = {}
    for row in mapping_table(spec, variant):
        x = np.asarray(torch_arrays[row.torch_name])
        if row.span is not None:
            x = x[row.span[0] : row.span[1]]
        y = np.ascontiguousarray(_forward(row.kind, x, spec))
        if y.shape != row.tf_shape:
            raise ValueError(f"{row.tf_name}: got {y.shape}, table says {row.tf_shape}")
        out[row.tf_name] = y
    return out


def to_torch(
    tf_arrays: Mapping[str, np.ndarray], spec: ModelSpec, variant: str
) -> dict[str, np.ndarray]:
    """Keras-layout arrays in, PyTorch-layout arrays out (inverse of to_tf)."""
    out = {
        name: np.zeros(shape, dtype=np.float32)
        for name, shape in torch_shapes(spec).items()
    }
    for row in mapping_table(spec, variant):
        x = np.asarray(tf_arrays[row.tf_name])
        y = _inverse(row.kind, x, spec)
        if row.span is None:
            out[row.torch_name][...] = y
        else:
            out[row.torch_name][row.span[0] : row.span[1]] = y
    return out
