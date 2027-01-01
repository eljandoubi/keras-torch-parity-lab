import numpy as np
import pytest
import selfies

from keras_torch_parity.data import (
    BOS,
    EOS,
    PAD,
    UNK,
    Vocabulary,
    build_split,
    epoch_permutation,
    load_split,
    read_smiles,
    save_split,
    selfies_symbols,
)


def test_symbols_of_a_selfies_string_by_hand():
    assert selfies_symbols("[C][=C][Ring1][=Branch1]") == [
        "[C]",
        "[=C]",
        "[Ring1]",
        "[=Branch1]",
    ]
    assert selfies_symbols("[C].[Cl]") == ["[C]", ".", "[Cl]"]


@pytest.mark.parametrize(
    "smiles", ["CCO", "c1ccccc1", "CC(=O)Nc1ccc(O)cc1", "C[C@@H](N)C(=O)O"]
)
def test_symbols_agree_with_the_selfies_library(smiles):
    text = selfies.encoder(smiles)
    assert selfies_symbols(text) == list(selfies.split_selfies(text))


def test_documented_encoding_of_ethanol():
    # The SELFIES documentation gives [C][C][O] for CCO.
    assert selfies.encoder("CCO") == "[C][C][O]"


def test_vocabulary_is_sorted_and_starts_after_the_four_specials():
    vocab = Vocabulary.from_strings(["[O][C]", "[C][N]"])
    assert vocab.symbols == ("[C]", "[N]", "[O]")
    assert vocab.size == 4 + 3
    assert vocab.ids() == {"[C]": 4, "[N]": 5, "[O]": 6}


def test_encoded_row_has_begin_symbols_end_and_padding():
    vocab = Vocabulary.from_strings(["[C][N]"])
    row, unknown = vocab.encode("[C][O][N]", length=7)
    assert row.tolist() == [BOS, 4, UNK, 5, EOS, PAD, PAD]
    assert unknown == 1


def test_a_row_that_does_not_fit_is_refused():
    vocab = Vocabulary.from_strings(["[C]"])
    with pytest.raises(ValueError):
        vocab.encode("[C][C][C]", length=4)  # needs 3 + 2 = 5 positions


def test_reader_strips_the_newline_inside_the_quotes(tmp_path):
    path = tmp_path / "table.csv"
    path.write_text('smiles,logP\n"CCO\n",0.1\n"CCN\n",0.2\n')
    assert read_smiles(path) == ["CCO", "CCN"]


def test_split_follows_the_seeded_order_and_skips_what_does_not_fit():
    smiles = ["C" * n for n in (3, 4, 5, 6, 7, 8)]
    smiles[2] = "C" * 70  # 70 symbols: too long for 65 with begin and end
    smiles[4] = "C("  # not a valid SMILES
    order = np.random.default_rng(0).permutation(len(smiles))
    expected = [i for i in order if i not in (2, 4)][:3]
    split = build_split(smiles, seed=0, n_train=2, n_val=1)
    as_symbols = [selfies.encoder(smiles[i]) for i in expected]
    assert split.train == as_symbols[:2]
    assert split.val == as_symbols[2:]
    counts = split.counts
    assert counts["kept"] == 3
    assert (
        counts["visited"]
        == counts["kept"] + counts["too_long"] + counts["conversion_failed"]
    )
    skipped_on_the_way = [i for i in order[: counts["visited"]] if i in (2, 4)]
    assert counts["too_long"] == int(2 in skipped_on_the_way)
    assert counts["conversion_failed"] == int(4 in skipped_on_the_way)


def test_split_needs_enough_molecules():
    with pytest.raises(ValueError):
        build_split(["CC", "CCC"], n_train=2, n_val=1)


def test_split_round_trips_through_json(tmp_path):
    split = build_split(["CC", "CCC", "CCCC"], n_train=2, n_val=1)
    save_split(split, tmp_path / "nested" / "split.json")
    assert load_split(tmp_path / "nested" / "split.json") == split


def test_epoch_permutations_are_reproducible_and_differ_by_epoch_and_seed():
    first = epoch_permutation(50, seed=1, epoch=0)
    assert sorted(first.tolist()) == list(range(50))
    np.testing.assert_array_equal(first, epoch_permutation(50, seed=1, epoch=0))
    assert not np.array_equal(first, epoch_permutation(50, seed=1, epoch=1))
    assert not np.array_equal(first, epoch_permutation(50, seed=2, epoch=0))
