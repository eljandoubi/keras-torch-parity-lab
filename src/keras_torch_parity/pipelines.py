"""A PyTorch DataLoader and a tf.data pipeline that yield the same batches."""

from collections.abc import Sequence

import numpy as np
import tensorflow as tf
import torch
from torch.utils.data import DataLoader, Dataset, RandomSampler, Sampler

from .data import BOS, EOS, PAD, UNK, Vocabulary, epoch_permutation


class EncodedRows(Dataset):
    """Tokenises and pads one molecule per access, in Python."""

    def __init__(self, strings: Sequence[str], vocab: Vocabulary, length: int) -> None:
        self.strings, self.vocab, self.length = list(strings), vocab, length

    def __len__(self) -> int:
        return len(self.strings)

    def __getitem__(self, index: int) -> np.ndarray:
        return self.vocab.encode(self.strings[index], self.length)[0]


class SeededOrder(Sampler[int]):
    """Yields the permutation of epoch 0, then epoch 1, at each new pass."""

    def __init__(self, n: int, seed: int) -> None:
        super().__init__()
        self.n, self.seed, self.epoch = n, seed, 0

    def __iter__(self):
        order = epoch_permutation(self.n, self.seed, self.epoch)
        self.epoch += 1
        return iter(order.tolist())

    def __len__(self) -> int:
        return self.n


def torch_loader(
    strings: Sequence[str], vocab: Vocabulary, length: int, batch_size: int, seed: int
) -> DataLoader:
    """DataLoader over the seeded order that drops the last incomplete batch."""
    return DataLoader(
        EncodedRows(strings, vocab, length),
        batch_size=batch_size,
        sampler=SeededOrder(len(strings), seed),
        drop_last=True,
    )


def tf_lookup_table(vocab: Vocabulary) -> tf.lookup.StaticHashTable:
    ids = vocab.ids()
    initializer = tf.lookup.KeyValueTensorInitializer(
        tf.constant(list(ids), tf.string), tf.constant(list(ids.values()), tf.int32)
    )
    return tf.lookup.StaticHashTable(initializer, default_value=UNK)


def tf_encode(strings: tf.Tensor, table: tf.lookup.StaticHashTable, length: int):
    """Tokenise SELFIES strings with TensorFlow string operations and pad them."""
    spaced = tf.strings.regex_replace(strings, r"\]", "] ")
    spaced = tf.strings.regex_replace(spaced, r"\.", " . ")
    ids = tf.ragged.map_flat_values(table.lookup, tf.strings.split(spaced))
    count = tf.shape(strings)[0]
    begin = tf.RaggedTensor.from_tensor(tf.fill([count, 1], BOS))
    end = tf.RaggedTensor.from_tensor(tf.fill([count, 1], EOS))
    rows = tf.concat([begin, ids, end], axis=1)
    tf.debugging.assert_less_equal(rows.row_lengths(), tf.constant(length, tf.int64))
    return rows.to_tensor(default_value=PAD, shape=[None, length])


def tf_dataset(
    strings: Sequence[str],
    vocab: Vocabulary,
    length: int,
    batch_size: int,
    seed: int,
    epochs: int = 1,
) -> tf.data.Dataset:
    """Tokenise and pad once, then per epoch shuffle, batch and prefetch."""
    encoded = tf_encode(tf.constant(list(strings)), tf_lookup_table(vocab), length)
    dataset = None
    for epoch in range(epochs):
        order = epoch_permutation(len(strings), seed, epoch)
        part = tf.data.Dataset.from_tensor_slices(tf.gather(encoded, order))
        part = part.batch(batch_size, drop_remainder=True)
        dataset = part if dataset is None else dataset.concatenate(part)
    return dataset.prefetch(1)


def native_orders(n: int, seed: int) -> dict[str, np.ndarray]:
    """The order each library's own shuffle gives for one seed, for comparison only."""
    dataset = tf.data.Dataset.range(n).shuffle(n, seed=seed)
    generator = torch.Generator().manual_seed(seed)
    return {
        "tf.data shuffle": np.array(list(dataset.as_numpy_iterator())),
        "torch RandomSampler": np.array(
            list(RandomSampler(range(n), generator=generator))
        ),
        "numpy permutation": epoch_permutation(n, seed, 0),
    }
