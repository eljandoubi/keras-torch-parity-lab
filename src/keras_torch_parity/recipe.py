"""P3: the stages of the recipe ablation and the two training loops."""

import hashlib
import time
from collections.abc import Sequence
from dataclasses import dataclass, replace
from itertools import islice
from typing import Any

import keras
import numpy as np
import tensorflow as tf
import torch

from .data import PAD, Split, Vocabulary
from .parity import copy_weights
from .pipelines import tf_dataset, torch_loader
from .results import library_versions, load_average
from .spec import ModelSpec
from .stages import (
    BATCH_SIZE,
    EVAL_BATCH,
    EVAL_STEPS,
    KERAS_STAGES,
    LEARNING_RATE,
    STEPS,
    TORCH_STAGE,
)
from .tf_model import TfDecoder, TfOptions, signature_default
from .tf_model import next_symbol_loss as tf_loss
from .torch_model import TorchDecoder
from .torch_model import next_symbol_loss as torch_loss


@dataclass(frozen=True)
class Stage:
    """One Keras configuration of the ablation."""

    name: str
    options: TfOptions
    adam_epsilon: float
    weight_decay: float
    torch_weights: bool = False
    dense_gradients: bool = False


def keras_stages(spec: ModelSpec) -> dict[str, Stage]:
    """K0 with every Keras default, K1 to K7 one cumulative change each, then KC."""
    keras_adam = keras.optimizers.AdamW.__init__
    torch_adam = torch.optim.AdamW.__init__
    k0 = Stage(
        "K0",
        TfOptions.library_defaults(spec),
        signature_default(keras_adam, "epsilon"),
        signature_default(keras_adam, "weight_decay"),
    )
    k1 = replace(
        k0, name="K1", options=replace(k0.options, layer_norm_eps=spec.layer_norm_eps)
    )
    k2 = replace(k1, name="K2", options=replace(k1.options, block_init="torch"))
    k3 = replace(k2, name="K3", options=replace(k2.options, embedding_init="torch"))
    k4 = replace(k3, name="K4", options=replace(k3.options, head_init="torch"))
    k5 = replace(k4, name="K5", adam_epsilon=signature_default(torch_adam, "eps"))
    k6 = replace(
        k5, name="K6", weight_decay=signature_default(torch_adam, "weight_decay")
    )
    k7 = replace(k6, name="K7", dense_gradients=True)
    kc = replace(k7, name="KC", torch_weights=True)
    stages = {s.name: s for s in (k0, k1, k2, k3, k4, k5, k6, k7, kc)}
    assert tuple(stages) == KERAS_STAGES
    return stages


@dataclass(frozen=True)
class RecipeData:
    """Training strings, the vocabulary they define and the validation rows."""

    train: list[str]
    vocab: Vocabulary
    val_rows: np.ndarray


def recipe_data(split: Split, context: int) -> RecipeData:
    """Vocabulary from the training strings; validation rows of context + 1 ids."""
    vocab = Vocabulary.from_strings(split.train)
    val_rows = vocab.encode_all(split.val, context + 1).astype(np.int64)
    return RecipeData(list(split.train), vocab, val_rows)


def _update_digest(digest: Any, batch: np.ndarray) -> None:
    digest.update(np.ascontiguousarray(batch, dtype=np.int32).tobytes())


def _record(
    framework: str,
    stage: str,
    seed: int,
    steps: int,
    val_loss: dict[int, float],
    train_loss: list[float],
    digest: Any,
    started: float,
    load_start: list[float],
) -> dict[str, Any]:
    return {
        "framework": framework,
        "stage": stage,
        "seed": seed,
        "steps": steps,
        "val_steps": list(val_loss),
        "val_loss": list(val_loss.values()),
        "train_loss": train_loss,
        "batch_digest": digest.hexdigest(),
        "seconds": round(time.perf_counter() - started, 1),
        "load_average_start": load_start,
        "load_average_end": load_average(),
        "versions": library_versions(),
    }


def torch_validation(model: TorchDecoder, rows: np.ndarray) -> float:
    """Summed cross entropy over every validation target, per non-padding target."""
    total, count = 0.0, 0
    with torch.no_grad():
        for start in range(0, len(rows), EVAL_BATCH):
            chunk = torch.as_tensor(rows[start : start + EVAL_BATCH], dtype=torch.long)
            targets = chunk[:, 1:]
            total += torch_loss(model(chunk[:, :-1]), targets, PAD, "sum").item()
            count += int((targets != PAD).sum())
    return total / count


def train_torch(
    spec: ModelSpec,
    data: RecipeData,
    seed: int,
    steps: int = STEPS,
    eval_steps: Sequence[int] = EVAL_STEPS,
    batch_size: int = BATCH_SIZE,
) -> dict[str, Any]:
    """Stage T: the PyTorch model with its own defaults and the shared batch order."""
    load_start, started = load_average(), time.perf_counter()
    torch.manual_seed(seed)
    model = TorchDecoder(spec)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    loader = torch_loader(data.train, data.vocab, spec.context + 1, batch_size, seed)
    digest, train_loss, val_loss = hashlib.sha256(), [], {}
    if 0 in eval_steps:
        val_loss[0] = torch_validation(model, data.val_rows)
    for step, batch in enumerate(islice(loader, steps), start=1):
        _update_digest(digest, batch.numpy())
        rows = batch.long()
        loss = torch_loss(model(rows[:, :-1]), rows[:, 1:], PAD)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        train_loss.append(loss.item())
        if step in eval_steps:
            val_loss[step] = torch_validation(model, data.val_rows)
    return _record(
        "torch",
        TORCH_STAGE,
        seed,
        steps,
        val_loss,
        train_loss,
        digest,
        started,
        load_start,
    )


def train_keras(
    spec: ModelSpec,
    data: RecipeData,
    stage: Stage,
    seed: int,
    steps: int = STEPS,
    eval_steps: Sequence[int] = EVAL_STEPS,
    batch_size: int = BATCH_SIZE,
) -> dict[str, Any]:
    """One Keras stage: the scratch variant, a tf.function step and tf.data batches."""
    load_start, started = load_average(), time.perf_counter()
    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)
    model = TfDecoder(spec, "scratch", stage.options)
    if stage.torch_weights:
        torch.manual_seed(seed)
        copy_weights(TorchDecoder(spec), model)
    optimizer = keras.optimizers.AdamW(
        learning_rate=LEARNING_RATE,
        weight_decay=stage.weight_decay,
        epsilon=stage.adam_epsilon,
    )
    variables = model.trainable_variables
    optimizer.build(variables)

    @tf.function
    def train_step(rows: tf.Tensor) -> tf.Tensor:
        with tf.GradientTape() as tape:
            loss = tf_loss(model(rows[:, :-1]), rows[:, 1:], PAD)
        grads = tape.gradient(loss, variables)
        if stage.dense_gradients:
            grads = [tf.convert_to_tensor(grad) for grad in grads]
        optimizer.apply(grads, variables)
        return loss

    @tf.function(reduce_retracing=True)
    def validation_sums(rows: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        targets = rows[:, 1:]
        total = tf_loss(model(rows[:, :-1]), targets, PAD, "sum")
        return total, tf.reduce_sum(tf.cast(targets != PAD, tf.float32))

    def validate() -> float:
        total = count = 0.0
        for start in range(0, len(data.val_rows), EVAL_BATCH):
            chunk = tf.constant(data.val_rows[start : start + EVAL_BATCH], tf.int32)
            part, size = validation_sums(chunk)
            total, count = total + float(part), count + float(size)
        return total / count

    dataset = tf_dataset(data.train, data.vocab, spec.context + 1, batch_size, seed)
    digest, train_loss, val_loss = hashlib.sha256(), [], {}
    if 0 in eval_steps:
        val_loss[0] = validate()
    for step, batch in enumerate(dataset.take(steps), start=1):
        _update_digest(digest, batch.numpy())
        train_loss.append(float(train_step(batch)))
        if step in eval_steps:
            val_loss[step] = validate()
    return _record(
        "keras",
        stage.name,
        seed,
        steps,
        val_loss,
        train_loss,
        digest,
        started,
        load_start,
    )
