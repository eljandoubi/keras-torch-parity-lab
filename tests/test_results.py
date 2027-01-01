import json
import math
import os
from pathlib import Path

import pytest

from keras_torch_parity.results import (
    read_json,
    reuse_run,
    shared_settings,
    temporary_name,
    write_json,
)

SETTINGS = {"steps": 200, "val_steps": [0, 100, 200], "versions": {"torch": "2.16.0"}}
RESULTS = Path(__file__).resolve().parents[1] / "results"


def refuse_constant(name: str) -> None:
    raise ValueError(f"{name} is not strict JSON")


@pytest.mark.parametrize("value", [math.inf, -math.inf, math.nan])
def test_write_json_refuses_numbers_that_strict_json_cannot_hold(tmp_path, value):
    with pytest.raises(ValueError):
        write_json(tmp_path / "a.json", {"bound": value})
    assert not list(tmp_path.iterdir())


def test_every_result_file_is_strict_json():
    paths = sorted(RESULTS.rglob("*.json"))
    # Six summary files and the 30 run files of P3.
    assert len(paths) == 36
    for path in paths:
        json.loads(path.read_text(), parse_constant=refuse_constant)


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


def test_each_write_gets_a_temporary_name_of_its_own(tmp_path):
    path = tmp_path / "recipe.json"
    first, second = temporary_name(path), temporary_name(path)
    assert first != second
    for name in (first, second):
        assert name.parent == tmp_path
        assert name.name.startswith(f"recipe.json.{os.getpid()}-")
        assert name.suffix == ".part"


def test_a_write_leaves_the_partial_file_of_another_writer_alone(tmp_path):
    path = tmp_path / "recipe.json"
    other = tmp_path / "recipe.json.part"
    other.write_text("another writer")
    write_json(path, {"a": 1})
    assert other.read_text() == "another writer"
    assert read_json(path) == {"a": 1}


def test_a_run_file_is_kept_only_when_made_with_the_same_settings(tmp_path):
    path = tmp_path / "K7_seed0.json"
    assert not reuse_run(path, SETTINGS, overwrite=False)
    write_json(path, {**SETTINGS, "seed": 0})
    assert reuse_run(path, SETTINGS, overwrite=False)
    assert not reuse_run(path, SETTINGS, overwrite=True)
    write_json(path, {**SETTINGS, "steps": 50})
    with pytest.raises(ValueError, match="steps"):
        reuse_run(path, SETTINGS, overwrite=False)
    assert not reuse_run(path, SETTINGS, overwrite=True)


def test_a_truncated_run_file_is_not_taken_for_a_finished_run(tmp_path):
    path = tmp_path / "K7_seed0.json"
    path.write_text('{\n  "steps": 200,\n  "val_st')
    with pytest.raises(ValueError, match="cut short"):
        reuse_run(path, SETTINGS, overwrite=False)
    assert not reuse_run(path, SETTINGS, overwrite=True)


@pytest.mark.parametrize("text", ["null", "[]", "123"])
def test_a_run_file_that_is_not_a_json_object_is_refused(tmp_path, text):
    path = tmp_path / "K7_seed0.json"
    path.write_text(text)
    with pytest.raises(ValueError, match="does not hold a run"):
        reuse_run(path, SETTINGS, overwrite=False)


def test_the_runs_of_a_summary_share_steps_evaluation_steps_and_versions():
    run = {**SETTINGS, "stage": "T", "seed": 0}
    assert shared_settings([run, {**run, "seed": 1}]) == SETTINGS
    for changed in (
        {"steps": 50},
        {"val_steps": [0, 50]},
        {"versions": {"torch": "9"}},
    ):
        with pytest.raises(ValueError, match="disagree"):
            shared_settings([run, {**run, **changed}])
