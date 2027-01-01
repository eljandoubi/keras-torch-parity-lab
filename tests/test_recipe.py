from dataclasses import fields

import keras
import numpy as np
import pytest
import torch
from torch import nn

from keras_torch_parity.data import Split
from keras_torch_parity.recipe import (
    Stage,
    keras_stages,
    recipe_data,
    train_keras,
    train_torch,
)
from keras_torch_parity.results import expected_fields, reuse_run, write_json
from keras_torch_parity.spec import ModelSpec
from keras_torch_parity.stages import KERAS_STAGES, LEARNING_RATE
from keras_torch_parity.tf_model import TfDecoder, TfOptions, signature_default

SYMBOLS = ["[C]", "[N]", "[O]", "[=C]", "[Ring1]", "[Branch1]"]
CONTEXT, BATCH, STEPS = 16, 8, 12


def tiny_data():
    rng = np.random.default_rng(0)
    strings = [
        "".join(rng.choice(SYMBOLS, size=int(rng.integers(3, CONTEXT - 3))))
        for _ in range(96 + 24)
    ]
    return recipe_data(Split(strings[:96], strings[96:], {}), CONTEXT)


@pytest.fixture(scope="module")
def data():
    return tiny_data()


@pytest.fixture(scope="module")
def spec(data):
    return ModelSpec(
        vocab_size=data.vocab.size, n_layer=2, d_model=32, n_head=4, context=CONTEXT
    )


@pytest.fixture(scope="module")
def runs(spec, data):
    """Each run twice where a repeat is compared, all with the same small settings."""
    stages = keras_stages(spec)
    eval_steps = (0, STEPS)
    common = {"steps": STEPS, "eval_steps": eval_steps, "batch_size": BATCH}
    return {
        "T0": train_torch(spec, data, 0, **common),
        "T1": train_torch(spec, data, 1, **common),
        "K0": train_keras(spec, data, stages["K0"], 0, **common),
        "K0again": train_keras(spec, data, stages["K0"], 0, **common),
        "KC": train_keras(spec, data, stages["KC"], 0, **common),
    }


def changed(a: Stage, b: Stage) -> set[str]:
    """Names of the fields, options included, in which two stages differ."""
    names = set()
    for field in fields(Stage):
        if field.name == "name":
            continue
        left, right = getattr(a, field.name), getattr(b, field.name)
        if field.name == "options":
            for inner in fields(TfOptions):
                if getattr(left, inner.name) != getattr(right, inner.name):
                    names.add(inner.name)
        elif left != right:
            names.add(field.name)
    return names


def test_each_stage_changes_exactly_one_thing(spec):
    stages = keras_stages(spec)
    assert tuple(stages) == KERAS_STAGES
    expected = {
        "K1": "layer_norm_eps",
        "K2": "block_init",
        "K3": "embedding_init",
        "K4": "head_init",
        "K5": "adam_epsilon",
        "K6": "weight_decay",
        "K7": "dense_gradients",
        "KC": "torch_weights",
    }
    names = list(stages)
    for before, after in zip(names, names[1:], strict=False):
        assert changed(stages[before], stages[after]) == {expected[after]}


def test_first_stage_keeps_every_keras_default(spec):
    k0 = keras_stages(spec)["K0"]
    assert k0.options == TfOptions.library_defaults(spec)
    assert k0.adam_epsilon == 1e-7
    assert k0.weight_decay == 0.004
    assert not k0.torch_weights


def test_last_stage_holds_the_torch_values(spec):
    k7 = keras_stages(spec)["K7"]
    assert k7.options.layer_norm_eps == signature_default(nn.LayerNorm.__init__, "eps")
    assert k7.options.layer_norm_eps == 1e-5
    assert k7.options.block_init == "torch"
    assert k7.options.embedding_init == "torch"
    assert k7.options.head_init == "torch"
    assert k7.adam_epsilon == signature_default(torch.optim.AdamW.__init__, "eps")
    assert k7.weight_decay == signature_default(
        torch.optim.AdamW.__init__, "weight_decay"
    )
    assert k7.dense_gradients


def test_learning_rate_is_the_default_of_both_libraries():
    assert LEARNING_RATE == signature_default(torch.optim.AdamW.__init__, "lr")
    assert LEARNING_RATE == signature_default(
        keras.optimizers.AdamW.__init__, "learning_rate"
    )


def test_trainable_variables_are_the_named_weights(spec):
    model = TfDecoder(spec, "scratch")
    trained = {id(v) for v in model.trainable_variables}
    assert trained == {id(v) for v in model.named_weights().values()}
    assert len(model.trainable_variables) == len(model.named_weights())


def test_records_have_the_agreed_fields(runs):
    record = runs["T0"]
    for key in ("framework", "stage", "seed", "steps", "batch_digest", "versions"):
        assert key in record
    assert record["val_steps"] == [0, STEPS]
    assert len(record["train_loss"]) == STEPS
    assert len(record["batch_digest"]) == 64
    assert runs["K0"]["framework"] == "keras"
    assert runs["K0"]["stage"] == "K0"


def test_same_seed_means_same_batches_in_both_frameworks(runs):
    assert runs["T0"]["batch_digest"] == runs["K0"]["batch_digest"]
    assert runs["T0"]["batch_digest"] == runs["KC"]["batch_digest"]
    assert runs["T0"]["batch_digest"] != runs["T1"]["batch_digest"]


def test_initial_loss_is_a_little_above_ln_of_the_vocabulary(runs, data):
    # Unit-variance inputs to the output layer make logits of variance 0.3 to 1.5.
    for key in ("T0", "K0"):
        excess = runs[key]["val_loss"][0] - np.log(data.vocab.size)
        assert 0.0 < excess < 1.2, key


def test_training_lowers_the_validation_loss(runs):
    for key in ("T0", "K0", "KC"):
        assert runs[key]["val_loss"][-1] < runs[key]["val_loss"][0], key


def test_a_keras_stage_is_repeatable(runs):
    first, second = runs["K0"], runs["K0again"]
    assert first["val_loss"][0] == pytest.approx(second["val_loss"][0], abs=1e-6)
    np.testing.assert_allclose(first["train_loss"], second["train_loss"], atol=1e-5)


def test_seeds_give_different_initial_losses(runs):
    assert runs["T0"]["val_loss"][0] != runs["T1"]["val_loss"][0]


def test_a_run_file_is_kept_only_for_its_own_framework_stage_and_seed(runs, tmp_path):
    path = tmp_path / "K0_seed0.json"
    write_json(path, runs["K0"])
    assert reuse_run(path, expected_fields("keras", "K0", 0, STEPS, (0, STEPS)), False)
    write_json(path, runs["T0"])
    with pytest.raises(ValueError, match="framework, stage"):
        reuse_run(path, expected_fields("keras", "K0", 0, STEPS, (0, STEPS)), False)
    with pytest.raises(ValueError, match="seed"):
        reuse_run(path, expected_fields("torch", "T", 1, STEPS, (0, STEPS)), False)


def test_kc_follows_the_torch_run_when_the_weights_are_copied(runs):
    t, kc = runs["T0"], runs["KC"]
    assert kc["val_loss"][0] == pytest.approx(t["val_loss"][0], abs=1e-4)
    np.testing.assert_allclose(kc["train_loss"], t["train_loss"], atol=2e-3)
    assert kc["val_loss"][-1] == pytest.approx(t["val_loss"][-1], abs=2e-3)
