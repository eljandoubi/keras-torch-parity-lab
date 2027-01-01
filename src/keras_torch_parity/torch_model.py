"""PyTorch implementation of the decoder, built from torch.nn primitives."""

import torch
import torch.nn.functional as F
from torch import nn

from .spec import ModelSpec


class Block(nn.Module):
    """Pre-normalisation block: attention then MLP, each with a residual."""

    def __init__(self, spec: ModelSpec) -> None:
        super().__init__()
        d = spec.d_model
        self.ln1 = nn.LayerNorm(d, eps=spec.layer_norm_eps)
        self.attn = nn.MultiheadAttention(d, spec.n_head, batch_first=True)
        self.ln2 = nn.LayerNorm(d, eps=spec.layer_norm_eps)
        self.fc1 = nn.Linear(d, spec.mlp_width)
        self.act = nn.GELU(approximate="tanh" if spec.gelu_approximate else "none")
        self.fc2 = nn.Linear(spec.mlp_width, d)

    def forward(self, x: torch.Tensor, causal_mask: torch.Tensor) -> torch.Tensor:
        h = self.ln1(x)
        attended, _ = self.attn(h, h, h, attn_mask=causal_mask, need_weights=False)
        x = x + attended
        return x + self.fc2(self.act(self.fc1(self.ln2(x))))


class TorchDecoder(nn.Module):
    """Token and position embeddings, blocks, final LayerNorm, output projection."""

    def __init__(self, spec: ModelSpec) -> None:
        super().__init__()
        self.spec = spec
        self.tok_emb = nn.Embedding(spec.vocab_size, spec.d_model)
        self.pos_emb = nn.Embedding(spec.context, spec.d_model)
        self.blocks = nn.ModuleList([Block(spec) for _ in range(spec.n_layer)])
        self.ln_f = nn.LayerNorm(spec.d_model, eps=spec.layer_norm_eps)
        self.head = nn.Linear(spec.d_model, spec.vocab_size)
        future = torch.triu(torch.ones(spec.context, spec.context, dtype=torch.bool), 1)
        self.register_buffer("future", future, persistent=False)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        length = tokens.shape[1]
        positions = torch.arange(length, device=tokens.device)
        x = self.tok_emb(tokens) + self.pos_emb(positions)
        mask = self.future[:length, :length]
        for block in self.blocks:
            x = block(x, mask)
        return self.head(self.ln_f(x))


def next_symbol_loss(
    logits: torch.Tensor, targets: torch.Tensor, pad_id: int, reduction: str = "mean"
) -> torch.Tensor:
    """Cross entropy in nats over the target symbols that are not padding."""
    if reduction not in ("mean", "sum"):
        raise ValueError(f"reduction must be 'mean' or 'sum', got {reduction!r}")
    flat_logits = logits.reshape(-1, logits.shape[-1])
    return F.cross_entropy(
        flat_logits, targets.reshape(-1), ignore_index=pad_id, reduction=reduction
    )
