from pathlib import Path

import pytest

from keras_torch_parity.results import read_json, write_json


def test_write_json_sorts_the_keys_and_ends_with_a_newline(tmp_path):
    path = write_json(tmp_path / "new" / "a.json", {"b": 1, "a": [1, 2]})
    assert path.read_text() == '{\n  "a": [\n    1,\n    2\n  ],\n  "b": 1\n}\n'


def test_a_write_cut_half_way_leaves_the_previous_file_whole(tmp_path, monkeypatch):
    path = write_json(tmp_path / "T_seed0.json", {"seed": 0, "steps": 200})
    original = Path.write_text

    def cut(self, text, *args, **kwargs):
        original(self, text[: len(text) // 2], *args, **kwargs)
        raise OSError("killed during the write")

    monkeypatch.setattr(Path, "write_text", cut)
    with pytest.raises(OSError, match="killed"):
        write_json(path, {"seed": 0, "steps": 50})
    monkeypatch.undo()
    assert read_json(path) == {"seed": 0, "steps": 200}
    assert [p.name for p in tmp_path.iterdir()] == ["T_seed0.json"]
