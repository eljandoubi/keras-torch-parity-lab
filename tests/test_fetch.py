import pytest

from keras_torch_parity.fetch import fetch, sha256_of

# NIST test vector: SHA-256 of the three bytes "abc".
ABC_SHA256 = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_sha256_of_the_nist_vector(tmp_path):
    path = tmp_path / "abc.txt"
    path.write_bytes(b"abc")
    assert sha256_of(path) == ABC_SHA256


def test_fetch_keeps_a_file_with_the_right_hash(tmp_path):
    source = tmp_path / "source.txt"
    source.write_bytes(b"abc")
    destination = tmp_path / "out" / "copy.txt"
    assert fetch(source.as_uri(), destination, ABC_SHA256, size=3) == destination
    assert destination.read_bytes() == b"abc"
    assert not list(destination.parent.glob("*.part"))


def test_fetch_refuses_a_wrong_hash_and_leaves_no_file(tmp_path):
    source = tmp_path / "source.txt"
    source.write_bytes(b"abd")
    destination = tmp_path / "copy.txt"
    with pytest.raises(ValueError, match="sha256"):
        fetch(source.as_uri(), destination, ABC_SHA256)
    assert not destination.exists()
    assert not list(tmp_path.glob("*.part"))


def test_fetch_refuses_a_wrong_size(tmp_path):
    source = tmp_path / "source.txt"
    source.write_bytes(b"abc")
    with pytest.raises(ValueError, match="bytes"):
        fetch(source.as_uri(), tmp_path / "copy.txt", ABC_SHA256, size=4)
