"""Small helpers that write and read the files under results/."""

import json
import os
from importlib import metadata
from pathlib import Path
from typing import Any

PACKAGES = ("torch", "tensorflow", "keras", "numpy", "selfies", "pandas", "matplotlib")


def library_versions() -> dict[str, str]:
    """Installed version of every library the numbers depend on."""
    found = {}
    for name in PACKAGES:
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            found[name] = metadata.version(f"{name}-cpu")
    return found


def write_json(path: Path, payload: Any) -> Path:
    """Write payload as sorted, indented JSON and return the path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return path


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def load_average() -> list[float]:
    """One, five and fifteen minute load averages as plain floats."""
    return [round(value, 2) for value in os.getloadavg()]
