"""P3 support: write results/init_check.json, stage K7 against PyTorch at step 0."""

from pathlib import Path

from keras_torch_parity.initcheck import initial_weight_check
from keras_torch_parity.recipe import keras_stages
from keras_torch_parity.results import read_json, write_json
from keras_torch_parity.spec import ModelSpec
from keras_torch_parity.stages import SEEDS

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    data = read_json(ROOT / "results" / "data_summary.json")
    spec = ModelSpec(vocab_size=data["vocabulary_size"])
    stage = keras_stages(spec)["K7"]
    check = initial_weight_check(spec, stage.options, SEEDS)
    check["stage"] = stage.name
    print(write_json(ROOT / "results" / "init_check.json", check))


if __name__ == "__main__":
    main()
