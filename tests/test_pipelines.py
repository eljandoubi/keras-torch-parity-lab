import numpy as np
import pytest

from keras_torch_parity.data import Vocabulary, epoch_permutation
from keras_torch_parity.pipelines import (
    batch_agreement,
    native_orders,
    order_agreement,
    reference_batches,
    tf_dataset,
    torch_loader,
)

CORPUS = ["[C][O]", "[C][N][O]", "[N]", "[C].[O]", "[O][N][C][C]", "[C][Br]", "[N][N]"]
LENGTH = 7


def _vocab() -> Vocabulary:
    # "[Br]" is left out on purpose so that it must map to the unknown symbol.
    return Vocabulary.from_strings([s for s in CORPUS if "Br" not in s])


def _expected_batches(batch_size: int, seed: int, epochs: int) -> list[np.ndarray]:
    """Batches from the seeded permutation and the per-row Python encoder."""
    rows = np.stack([_vocab().encode(text, LENGTH)[0] for text in CORPUS])
    batches = []
    for epoch in range(epochs):
        order = epoch_permutation(len(CORPUS), seed, epoch)
        for start in range(0, len(CORPUS) - batch_size + 1, batch_size):
            batches.append(rows[order[start : start + batch_size]])
    return batches


def test_symbol_ids_by_hand():
    # Sorted symbols are ".", "[C]", "[N]", "[O]" with ids 4 to 7; begin 1, end 2.
    vocab = _vocab()
    assert vocab.ids() == {".": 4, "[C]": 5, "[N]": 6, "[O]": 7}
    assert vocab.encode("[C].[O]", LENGTH)[0].tolist() == [1, 5, 4, 7, 2, 0, 0]
    assert vocab.encode("[C][Br]", LENGTH)[0].tolist() == [1, 5, 3, 2, 0, 0, 0]


@pytest.mark.parametrize("seed", [0, 1])
def test_both_pipelines_match_the_expected_batches(seed):
    expected = _expected_batches(batch_size=3, seed=seed, epochs=2)
    assert len(expected) == 4  # 7 rows give 2 full batches of 3 per epoch
    loader = torch_loader(CORPUS, _vocab(), LENGTH, batch_size=3, seed=seed)
    from_torch = [b.numpy() for epoch in range(2) for b in loader]
    dataset = tf_dataset(CORPUS, _vocab(), LENGTH, batch_size=3, seed=seed, epochs=2)
    from_tf = [b.numpy() for b in dataset]
    assert len(from_torch) == len(from_tf) == 4
    for torch_batch, tf_batch, want in zip(from_torch, from_tf, expected, strict=True):
        np.testing.assert_array_equal(torch_batch, want)
        np.testing.assert_array_equal(tf_batch, want)


@pytest.mark.parametrize("epochs", [0, -1])
def test_fewer_than_one_epoch_is_refused(epochs):
    with pytest.raises(ValueError, match="epochs"):
        tf_dataset(CORPUS, _vocab(), LENGTH, batch_size=3, seed=0, epochs=epochs)


def test_a_row_longer_than_the_length_is_refused():
    with pytest.raises(Exception, match="(?i)condition|less"):
        list(tf_dataset(["[C][C][C][C][C][C]"], _vocab(), 5, batch_size=1, seed=0))


def test_native_shuffles_are_permutations_and_differ_from_the_shared_order():
    orders = native_orders(50, seed=3)
    for name, order in orders.items():
        assert sorted(order.tolist()) == list(range(50)), name
    shared = orders["numpy permutation"]
    assert not np.array_equal(orders["tf.data shuffle"], shared)
    assert not np.array_equal(orders["torch RandomSampler"], shared)
    assert not np.array_equal(orders["tf.data shuffle"], orders["torch RandomSampler"])


def test_reference_batches_match_the_hand_expectation():
    rows = np.stack([_vocab().encode(text, LENGTH)[0] for text in CORPUS])
    order = epoch_permutation(len(CORPUS), 1, 0)
    first = reference_batches(CORPUS, _vocab(), LENGTH, batch_size=3, seed=1, epochs=2)
    assert len(first) == 4
    np.testing.assert_array_equal(first[0], rows[order[:3]])
    np.testing.assert_array_equal(first[1], rows[order[3:6]])


def test_batch_agreement_counts_every_batch_of_two_epochs():
    counts = batch_agreement(CORPUS, _vocab(), LENGTH, batch_size=3, seed=2, epochs=2)
    assert counts == {
        "reference_batches": 4,
        "torch_batches": 4,
        "tf_batches": 4,
        "torch_equal_reference": 4,
        "tf_equal_reference": 4,
        "torch_equal_tf": 4,
    }


def test_order_agreement_names_every_pair_and_counts_by_hand():
    shared = order_agreement(50, seed=3, batch_size=10)
    assert len(shared) == 3
    for counts in shared.values():
        assert 0 <= counts["equal_positions"] <= 50
        assert 0 <= counts["first_batch_common_rows"] <= 10
    same = order_agreement(1, seed=0, batch_size=10)
    for counts in same.values():
        assert counts == {"equal_positions": 1, "first_batch_common_rows": 1}
