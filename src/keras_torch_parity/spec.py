"""Architecture and numeric choices that both implementations read."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    """Decoder-only Transformer with pre-normalisation and learned positions."""

    vocab_size: int
    n_layer: int = 4
    d_model: int = 128
    n_head: int = 4
    context: int = 64
    mlp_ratio: int = 4
    layer_norm_eps: float = 1e-5
    gelu_approximate: bool = False
    mask_value: float = float("-inf")

    def __post_init__(self) -> None:
        if self.d_model % self.n_head:
            raise ValueError("d_model must be a multiple of n_head")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_head

    @property
    def mlp_width(self) -> int:
        return self.mlp_ratio * self.d_model

    @property
    def attention_scale(self) -> float:
        return self.head_dim**-0.5

    def parameter_count(self) -> int:
        """Number of scalars in the model, from the layer shapes."""
        d, v = self.d_model, self.vocab_size
        embeddings = v * d + self.context * d
        layer_norms = 2 * (2 * d)
        attention = 4 * (d * d + d)
        mlp = d * self.mlp_width + self.mlp_width + self.mlp_width * d + d
        block = layer_norms + attention + mlp
        head = 2 * d + d * v + v
        return embeddings + self.n_layer * block + head
