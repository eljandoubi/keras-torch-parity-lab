import re
import tomllib
from importlib import metadata
from pathlib import Path

from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.version import Version

ROOT = Path(__file__).resolve().parents[1]
PROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]


def pins() -> list[Requirement]:
    lines = (ROOT / "constraints.txt").read_text().splitlines()
    return [Requirement(line) for line in lines if line.strip()]


def ci_pythons() -> list[str]:
    workflow = (ROOT / ".github" / "workflows" / "ci.yml").read_text()
    matrix = re.search(r"python-version: \[(.*)\]", workflow)[1]
    return re.findall(r'"(\d+\.\d+)"', matrix)


def test_the_ci_starts_at_the_lowest_python_the_package_accepts():
    supported = SpecifierSet(PROJECT["requires-python"])
    lowest = next(s.version for s in supported if s.operator == ">=")
    assert min(ci_pythons(), key=Version) == lowest
    assert all(version in supported for version in ci_pythons())


def test_every_installed_pin_accepts_each_python_of_the_ci():
    # numpy 2.5.5 declares Requires-Python >=3.12 in its metadata.
    checked = []
    for pin in pins():
        if pin.marker is not None and not pin.marker.evaluate():
            continue
        try:
            found = metadata.metadata(pin.name)
        except metadata.PackageNotFoundError:
            continue
        if not pin.specifier.contains(found["Version"]):
            continue
        accepted = SpecifierSet(found.get("Requires-Python") or "")
        checked.append(pin.name)
        for version in ci_pythons():
            assert version in accepted, (pin.name, version, str(accepted))
    assert "numpy" in checked


def test_each_dependency_with_a_platform_marker_has_a_pin_for_that_platform():
    pinned = {(pin.name, str(pin.marker)) for pin in pins()}
    for dependency in map(Requirement, PROJECT["dependencies"]):
        if dependency.marker is not None:
            assert (dependency.name, str(dependency.marker)) in pinned, dependency
