import importlib.util
import json
import sys
from pathlib import Path

import pytest

from keras_torch_parity import defaults
from keras_torch_parity.results import read_runs
from keras_torch_parity.stages import ALL_STAGES, KERAS_STAGES, SEEDS, stages_to_run

ROOT = Path(__file__).resolve().parents[1]
RUN = {"framework": "torch", "stage": "T", "seed": 0, "steps": 200}


def load_script(name: str):
    """The module of scripts/<name>.py, imported without running main."""
    path = ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_each_framework_trains_only_its_own_stages():
    assert stages_to_run("torch", None) == ["T"]
    assert stages_to_run("keras", []) == list(KERAS_STAGES)
    assert stages_to_run("keras", ["K7", "KC"]) == ["K7", "KC"]
    with pytest.raises(ValueError, match="K0"):
        stages_to_run("torch", ["K0"])
    with pytest.raises(ValueError, match="not T"):
        stages_to_run("keras", ["K1", "T"])


def test_run_recipe_refuses_a_keras_stage_for_torch_before_it_trains(
    tmp_path, monkeypatch, capsys
):
    script = load_script("run_recipe")
    argv = ["run_recipe.py", "torch", "--stages", "K0", "--seeds", "0"]
    argv += ["--steps", "1", "--out", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as stop:
        script.main()
    assert stop.value.code == 2
    assert "K0" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("script_name", ["summarise_recipe", "make_figures"])
@pytest.mark.parametrize(
    ("name", "text", "message"),
    [
        ("T_seed0.json", '{"stage": "T", "se', "is cut short"),
        ("T_seed0.json", "[]", "does not hold a run"),
        ("T_seed3.json", json.dumps({**RUN, "seed": 3}), "seed 3"),
        ("K9_seed0.json", json.dumps({**RUN, "stage": "K9"}), "stage 'K9'"),
        ("K0_seed0.json", json.dumps(RUN), "stage 'T'"),
    ],
)
def test_a_script_that_reads_the_runs_stops_on_a_file_it_cannot_use(
    tmp_path, monkeypatch, script_name, name, text, message
):
    script = load_script(script_name)
    runs = tmp_path / "results" / "runs"
    runs.mkdir(parents=True)
    (runs / name).write_text(text)
    monkeypatch.setattr(script, "ROOT", tmp_path)
    with pytest.raises(SystemExit) as stop:
        script.main()
    assert name in str(stop.value.code)
    assert message in str(stop.value.code)


def test_defaults_table_stops_on_a_false_statement_and_writes_nothing(
    tmp_path, monkeypatch
):
    script = load_script("defaults_table")
    statement = "torch Linear bias is uniform in 1/sqrt(fan_in)"
    checks = {**defaults.source_checks(), statement: False}
    monkeypatch.setattr(defaults, "source_checks", lambda: checks)
    monkeypatch.setattr(script, "ROOT", tmp_path)
    with pytest.raises(SystemExit) as stop:
        script.main()
    assert statement in str(stop.value.code)
    assert not list(tmp_path.iterdir())


def test_the_committed_run_files_are_read_whole():
    runs = read_runs(ROOT / "results" / "runs", ALL_STAGES, SEEDS)
    assert {stage: sorted(runs[stage]) for stage in runs} == {
        stage: [0, 1, 2] for stage in ALL_STAGES
    }
