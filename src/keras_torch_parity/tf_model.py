"""Keras 3 implementation of the decoder on the TensorFlow backend."""

import inspect
import math
from dataclasses import dataclass, replace
from typing import Any

import keras
import tensorflow as tf

from .spec import ModelSpec

VARIANTS = ("scratch", "builtin")
INIT_STYLES = ("keras", "torch")


def signature_default(function: Any, name: str) -> Any:
    """Default of one argument, read from the signature of an installed callable."""
    return inspect.signature(function).parameters[name].default


def configure_threads(intra: int = 4, inter: int = 2) -> None:
    """Limit the TensorFlow thread pools; must run before the first operation."""
    tf.config.threading.set_intra_op_parallelism_threads(intra)
    tf.config.threading.set_inter_op_parallelism_threads(inter)


@dataclass(frozen=True)
class TfOptions:
    """Settings of the TensorFlow side that the spec or a library default can fill."""

    layer_norm_eps: float
    gelu_approximate: bool
    attention_scale: float
    mask_value: float
    softmax_dtype: str = "float32"
    block_init: str = "keras"
    embedding_init: str = "keras"
    head_init: str = "keras"

    @classmethod
    def aligned(cls, spec: ModelSpec) -> "TfOptions":
        """Every numeric choice taken from the spec, Keras initialisers."""
        return cls(
            layer_norm_eps=spec.layer_norm_eps,
            gelu_approximate=spec.gelu_approximate,
            attention_scale=spec.attention_scale,
            mask_value=spec.mask_value,
        )

    @classmethod
    def library_defaults(cls, spec: ModelSpec) -> "TfOptions":
        """LayerNorm epsilon and GELU form left at what Keras uses."""
        eps = signature_default(keras.layers.LayerNormalization.__init__, "epsilon")
        approximate = signature_default(keras.activations.gelu, "approximate")
        return replace(
            cls.aligned(spec), layer_norm_eps=eps, gelu_approximate=approximate
        )

    def __post_init__(self) -> None:
        for style in (self.block_init, self.embedding_init, self.head_init):
            if style not in INIT_STYLES:
                raise ValueError(f"unknown initialisation style {style!r}")


def _uniform(bound: float) -> keras.initializers.Initializer:
    return keras.initializers.RandomUniform(minval=-bound, maxval=bound)


def dense_initialisers(kind: str, fan_in: int, style: str, d_model: int) -> dict:
    """Dense constructor arguments that mimic a torch layer: linear, qkv or attn_out."""
    if kind not in ("linear", "qkv", "attn_out"):
        raise ValueError(f"unknown layer kind {kind!r}")
    if style == "keras":
        return {}
    if kind == "qkv":
        bound = math.sqrt(6 / (d_model + 3 * d_model))
        return {"kernel_initializer": _uniform(bound), "bias_initializer": "zeros"}
    if kind == "attn_out":
        bound = 1 / math.sqrt(d_model)
        return {"kernel_initializer": _uniform(bound), "bias_initializer": "zeros"}
    bound = 1 / math.sqrt(fan_in)
    return {"kernel_initializer": _uniform(bound), "bias_initializer": _uniform(bound)}


def embedding_initialiser(style: str) -> dict:
    """Constructor arguments that give an Embedding the initial weights of torch."""
    if style == "keras":
        return {}
    return {"embeddings_initializer": keras.initializers.RandomNormal(0.0, 1.0)}


class ScratchAttention(keras.layers.Layer):
    """Causal multi-head self-attention written with TensorFlow operations."""

    def __init__(self, spec: ModelSpec, options: TfOptions, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        d, style = spec.d_model, options.block_init
        self.n_head, self.head_dim = spec.n_head, spec.head_dim
        self.scale = options.attention_scale
        self.mask_value = options.mask_value
        self.softmax_dtype = options.softmax_dtype
        # A seeded initialiser repeats its values, so each layer gets its own.
        for name in ("query", "key", "value"):
            layer = keras.layers.Dense(
                d, name=name, **dense_initialisers("qkv", d, style, d)
            )
            setattr(self, name, layer)
        out = dense_initialisers("attn_out", d, style, d)
        self.output_proj = keras.layers.Dense(d, name="output", **out)

    def _split_heads(self, x: tf.Tensor) -> tf.Tensor:
        batch, length = tf.shape(x)[0], tf.shape(x)[1]
        x = tf.reshape(x, (batch, length, self.n_head, self.head_dim))
        return tf.transpose(x, (0, 2, 1, 3))

    def call(self, x: tf.Tensor) -> tf.Tensor:
        batch, length = tf.shape(x)[0], tf.shape(x)[1]
        q = self._split_heads(self.query(x))
        k = self._split_heads(self.key(x))
        v = self._split_heads(self.value(x))
        scores = tf.matmul(q, k, transpose_b=True) * self.scale
        allowed = tf.linalg.band_part(tf.ones((length, length), tf.bool), -1, 0)
        scores = tf.where(allowed, scores, tf.cast(self.mask_value, scores.dtype))
        probs = tf.nn.softmax(tf.cast(scores, self.softmax_dtype), axis=-1)
        context = tf.matmul(tf.cast(probs, x.dtype), v)
        context = tf.reshape(
            tf.transpose(context, (0, 2, 1, 3)),
            (batch, length, self.n_head * self.head_dim),
        )
        return self.output_proj(context)


class BuiltinAttention(keras.layers.Layer):
    """Causal self-attention with keras.layers.MultiHeadAttention."""

    def __init__(self, spec: ModelSpec, options: TfOptions, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        if options.block_init != "keras":
            raise ValueError("the builtin variant keeps the Keras initialisers")
        self.mha = keras.layers.MultiHeadAttention(
            num_heads=spec.n_head, key_dim=spec.head_dim, name="mha"
        )

    def call(self, x: tf.Tensor) -> tf.Tensor:
        return self.mha(x, x, use_causal_mask=True)


class Block(keras.layers.Layer):
    """Pre-normalisation block: attention then MLP, each with a residual."""

    def __init__(
        self, spec: ModelSpec, variant: str, options: TfOptions, **kwargs: Any
    ) -> None:
        super().__init__(**kwargs)
        d, style = spec.d_model, options.block_init
        self.gelu_approximate = options.gelu_approximate
        self.ln1 = keras.layers.LayerNormalization(epsilon=options.layer_norm_eps)
        attention = ScratchAttention if variant == "scratch" else BuiltinAttention
        self.attn = attention(spec, options, name="attn")
        self.ln2 = keras.layers.LayerNormalization(epsilon=options.layer_norm_eps)
        up = dense_initialisers("linear", d, style, d)
        down = dense_initialisers("linear", spec.mlp_width, style, d)
        self.fc1 = keras.layers.Dense(spec.mlp_width, name="fc1", **up)
        self.fc2 = keras.layers.Dense(d, name="fc2", **down)

    def call(self, x: tf.Tensor) -> tf.Tensor:
        x = x + self.attn(self.ln1(x))
        hidden = keras.activations.gelu(
            self.fc1(self.ln2(x)), approximate=self.gelu_approximate
        )
        return x + self.fc2(hidden)


class TfDecoder(keras.Model):
    """Token and position embeddings, blocks, final LayerNorm, output projection."""

    def __init__(
        self,
        spec: ModelSpec,
        variant: str = "scratch",
        options: TfOptions | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}")
        options = options or TfOptions.aligned(spec)
        self.spec, self.variant, self.options = spec, variant, options
        self.tok_emb = keras.layers.Embedding(
            spec.vocab_size,
            spec.d_model,
            name="tok_emb",
            **embedding_initialiser(options.embedding_init),
        )
        self.pos_emb = keras.layers.Embedding(
            spec.context,
            spec.d_model,
            name="pos_emb",
            **embedding_initialiser(options.embedding_init),
        )
        self.blocks = [
            Block(spec, variant, options, name=f"block_{i}")
            for i in range(spec.n_layer)
        ]
        self.ln_f = keras.layers.LayerNormalization(epsilon=options.layer_norm_eps)
        head = dense_initialisers(
            "linear", spec.d_model, options.head_init, spec.d_model
        )
        self.head = keras.layers.Dense(spec.vocab_size, name="head", **head)
        self(tf.zeros((1, 2), tf.int32))

    def call(self, tokens: tf.Tensor) -> tf.Tensor:
        length = tf.shape(tokens)[1]
        x = self.tok_emb(tokens) + self.pos_emb(tf.range(length))
        for block in self.blocks:
            x = block(x)
        return self.head(self.ln_f(x))

    def named_weights(self) -> dict[str, keras.Variable]:
        """Every weight under a stable name, in the order of the PyTorch model."""
        weights: dict[str, keras.Variable] = {
            "tok_emb.embeddings": self.tok_emb.embeddings,
            "pos_emb.embeddings": self.pos_emb.embeddings,
        }
        for i, block in enumerate(self.blocks):
            prefix = f"blocks.{i}"
            weights[f"{prefix}.ln1.gamma"] = block.ln1.gamma
            weights[f"{prefix}.ln1.beta"] = block.ln1.beta
            if self.variant == "scratch":
                projections = {
                    "query": block.attn.query,
                    "key": block.attn.key,
                    "value": block.attn.value,
                    "output": block.attn.output_proj,
                }
            else:
                mha = block.attn.mha
                projections = {
                    "query": mha.query_dense,
                    "key": mha.key_dense,
                    "value": mha.value_dense,
                    "output": mha.output_dense,
                }
            for name, layer in projections.items():
                weights[f"{prefix}.attn.{name}.kernel"] = layer.kernel
                weights[f"{prefix}.attn.{name}.bias"] = layer.bias
            weights[f"{prefix}.ln2.gamma"] = block.ln2.gamma
            weights[f"{prefix}.ln2.beta"] = block.ln2.beta
            weights[f"{prefix}.fc1.kernel"] = block.fc1.kernel
            weights[f"{prefix}.fc1.bias"] = block.fc1.bias
            weights[f"{prefix}.fc2.kernel"] = block.fc2.kernel
            weights[f"{prefix}.fc2.bias"] = block.fc2.bias
        weights["ln_f.gamma"] = self.ln_f.gamma
        weights["ln_f.beta"] = self.ln_f.beta
        weights["head.kernel"] = self.head.kernel
        weights["head.bias"] = self.head.bias
        return weights


def next_symbol_loss(
    logits: tf.Tensor, targets: tf.Tensor, pad_id: int, reduction: str = "mean"
) -> tf.Tensor:
    """Cross entropy in nats over the target symbols that are not padding."""
    if reduction not in ("mean", "sum"):
        raise ValueError(f"reduction must be 'mean' or 'sum', got {reduction!r}")
    per_symbol = tf.nn.sparse_softmax_cross_entropy_with_logits(
        labels=targets, logits=logits
    )
    keep = tf.cast(targets != pad_id, per_symbol.dtype)
    total = tf.reduce_sum(per_symbol * keep)
    if reduction == "sum":
        return total
    return total / tf.reduce_sum(keep)
