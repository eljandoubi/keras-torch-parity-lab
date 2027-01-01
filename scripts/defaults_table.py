"""P2: write the table of library defaults, read from the installed code."""

from pathlib import Path

from keras_torch_parity.defaults import read_defaults
from keras_torch_parity.results import library_versions, write_json

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    try:
        payload = read_defaults()
    except ValueError as error:
        raise SystemExit(str(error)) from error
    payload["versions"] = library_versions()
    print(write_json(ROOT / "results" / "defaults.json", payload))


if __name__ == "__main__":
    main()
