import inspect
import math

import pytest
import torch
from torch import nn

from keras_torch_parity.spec import ModelSpec
from keras_torch_parity.torch_model import TorchDecoder, next_symbol_loss


def test_spec_values_are_the_torch_defaults():
    spec = ModelSpec(vocab_size=5)
    eps = inspect.signature(nn.LayerNorm.__init__).parameters["eps"].default
    approximate = inspect.signature(nn.GELU.__init__).parameters["approximate"].default
    assert spec.layer_norm_eps == eps
    assert approximate == "none" and not spec.gelu_approximate


def test_parameter_count_matches_the_spec(tiny_spec):
    model = TorchDecoder(tiny_spec)
    assert sum(p.numel() for p in model.parameters()) == tiny_spec.parameter_count()


def test_parameter_names_of_one_block():
    spec = ModelSpec(vocab_size=5, n_layer=1, d_model=8, n_head=2, context=4)
    names = {name for name, _ in TorchDecoder(spec).named_parameters()}
    assert names == {
        "tok_emb.weight",
        "pos_emb.weight",
        "blocks.0.ln1.weight",
        "blocks.0.ln1.bias",
        "blocks.0.attn.in_proj_weight",
        "blocks.0.attn.in_proj_bias",
        "blocks.0.attn.out_proj.weight",
        "blocks.0.attn.out_proj.bias",
        "blocks.0.ln2.weight",
        "blocks.0.ln2.bias",
        "blocks.0.fc1.weight",
        "blocks.0.fc1.bias",
        "blocks.0.fc2.weight",
        "blocks.0.fc2.bias",
        "ln_f.weight",
        "ln_f.bias",
        "head.weight",
        "head.bias",
    }


def test_logits_shape(tiny_spec):
    tokens = torch.randint(0, tiny_spec.vocab_size, (3, 9))
    assert TorchDecoder(tiny_spec)(tokens).shape == (3, 9, tiny_spec.vocab_size)


def test_future_tokens_do_not_change_past_logits(tiny_spec):
    torch.manual_seed(0)
    model = TorchDecoder(tiny_spec).eval()
    tokens = torch.randint(0, tiny_spec.vocab_size, (2, 12))
    changed = tokens.clone()
    changed[:, 7:] = (changed[:, 7:] + 1) % tiny_spec.vocab_size
    with torch.no_grad():
        before, after = model(tokens), model(changed)
    assert (before[:, :7] - after[:, :7]).abs().max() < 1e-6
    assert (before[:, 7:] - after[:, 7:]).abs().max() > 1e-4


def test_loss_is_ln_of_vocabulary_for_equal_logits():
    logits = torch.zeros(1, 3, 4)  # uniform over 4 symbols
    targets = torch.tensor([[2, 3, 0]])  # the last target is padding (id 0)
    mean = next_symbol_loss(logits, targets, pad_id=0)
    total = next_symbol_loss(logits, targets, pad_id=0, reduction="sum")
    assert mean.item() == pytest.approx(math.log(4))
    assert total.item() == pytest.approx(2 * math.log(4))


def test_the_loss_refuses_a_reduction_other_than_mean_or_sum():
    # F.cross_entropy itself accepts "none" and returns one loss per symbol.
    logits, targets = torch.zeros(1, 3, 4), torch.tensor([[2, 3, 0]])
    with pytest.raises(ValueError, match="reduction"):
        next_symbol_loss(logits, targets, pad_id=0, reduction="none")
