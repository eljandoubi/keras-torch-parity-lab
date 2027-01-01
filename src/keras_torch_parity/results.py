"""Small helpers that write and read the files under results/."""

import json
import os
import uuid
from collections.abc import Mapping, Sequence
from importlib import metadata
from pathlib import Path
from typing import Any

PACKAGES = ("torch", "tensorflow", "keras", "numpy", "selfies", "pandas", "matplotlib")
RUN_SETTINGS = ("steps", "val_steps", "versions")


def library_versions() -> dict[str, str]:
    """Installed version of every library the numbers depend on."""
    found = {}
    for name in PACKAGES:
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            found[name] = metadata.version(f"{name}-cpu")
    return found


def temporary_name(path: Path) -> Path:
    """Name of a temporary file next to path, with the pid and a random part."""
    return path.with_name(f"{path.name}.{os.getpid()}-{uuid.uuid4().hex}.part")


def replace_text(path: Path, text: str) -> None:
    """Write text to a file next to path, then move it over path in one step."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = temporary_name(path)
    try:
        partial.write_text(text)
        os.replace(partial, path)
    finally:
        partial.unlink(missing_ok=True)


def write_json(path: Path, payload: Any) -> Path:
    """Write payload as sorted, indented JSON and return the path."""
    text = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False)
    replace_text(path, text + "\n")
    return path


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def expected_fields(
    framework: str, stage: str, seed: int, steps: int, val_steps: Sequence[int]
) -> dict[str, Any]:
    """Fields that a run file must hold to stand for this run and its settings."""
    return {
        "framework": framework,
        "stage": stage,
        "seed": seed,
        "steps": steps,
        "val_steps": list(val_steps),
        "versions": library_versions(),
    }


def _read_run(path: Path) -> dict[str, Any]:
    """The object in a run file; ValueError if it is cut short or not an object."""
    try:
        run = read_json(path)
    except json.JSONDecodeError as error:
        raise ValueError(f"{path} is cut short ({error})") from error
    if not isinstance(run, dict):
        raise ValueError(f"{path} does not hold a run")
    return run


def reuse_run(path: Path, expected: Mapping[str, Any], overwrite: bool) -> bool:
    """Whether to keep the run file at path; ValueError if it is stale or cut short."""
    if overwrite or not path.exists():
        return False
    run = _read_run(path)
    differ = [key for key, value in expected.items() if run.get(key) != value]
    if differ:
        raise ValueError(f"{path} was made with other {', '.join(differ)}")
    return True


def read_runs(
    folder: Path, stages: Sequence[str], seeds: Sequence[int]
) -> dict[str, dict[int, dict]]:
    """Run files of folder by stage and seed; ValueError if one is bad or missing."""
    runs: dict[str, dict[int, dict]] = {stage: {} for stage in stages}
    for path in sorted(folder.glob("*.json")):
        run = _read_run(path)
        stage, seed = run.get("stage"), run.get("seed")
        if (
            path.name != f"{stage}_seed{seed}.json"
            or stage not in runs
            or seed not in seeds
        ):
            raise ValueError(f"{path} holds stage {stage!r} and seed {seed!r}")
        runs[stage][seed] = run
    missing = [f"{s}_seed{n}" for s in stages for n in seeds if n not in runs[s]]
    if missing:
        raise ValueError(f"missing runs: {', '.join(missing)}")
    return runs


def shared_settings(runs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Steps, evaluation steps and versions that every run has; ValueError if not."""
    differ = [
        key
        for key in RUN_SETTINGS
        if len({json.dumps(run[key], sort_keys=True) for run in runs}) > 1
    ]
    if differ:
        raise ValueError(f"the run files disagree on {', '.join(differ)}")
    return {key: runs[0][key] for key in RUN_SETTINGS}


def load_average() -> list[float]:
    """One, five and fifteen minute load averages as plain floats."""
    return [round(value, 2) for value in os.getloadavg()]
