"""Small helpers that write and read the files under results/."""

import json
import os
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


def replace_text(path: Path, text: str) -> None:
    """Write text to a file next to path, then move it over path in one step."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    try:
        partial.write_text(text)
        os.replace(partial, path)
    finally:
        partial.unlink(missing_ok=True)


def write_json(path: Path, payload: Any) -> Path:
    """Write payload as sorted, indented JSON and return the path."""
    replace_text(path, json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return path


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def reuse_run(path: Path, expected: Mapping[str, Any], overwrite: bool) -> bool:
    """Whether to keep the run file at path; ValueError if it is stale or cut short."""
    if overwrite or not path.exists():
        return False
    try:
        run = read_json(path)
    except json.JSONDecodeError as error:
        raise ValueError(f"{path} is cut short ({error})") from error
    differ = [key for key, value in expected.items() if run.get(key) != value]
    if differ:
        raise ValueError(f"{path} was made with other {', '.join(differ)}")
    return True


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
