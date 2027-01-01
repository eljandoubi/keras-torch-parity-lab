"""Print every README table from the files under results/."""

from pathlib import Path

from keras_torch_parity.tables import all_tables

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    for name, text in all_tables(ROOT / "results").items():
        print(f"### {name}\n\n{text}\n")


if __name__ == "__main__":
    main()
