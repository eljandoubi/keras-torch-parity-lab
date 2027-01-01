"""Draw the three README figures into results/figures."""

from pathlib import Path

from keras_torch_parity.figures import parity_causes, stage_finals, training_curves
from keras_torch_parity.results import read_json, read_runs
from keras_torch_parity.stages import ALL_STAGES, SEEDS

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    results = ROOT / "results"
    try:
        runs = read_runs(results / "runs", ALL_STAGES, SEEDS)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    figures = results / "figures"
    print(training_curves(runs, figures / "p3_training_loss.png"))
    print(stage_finals(read_json(results / "recipe.json"), figures / "p3_stages.png"))
    print(parity_causes(read_json(results / "parity.json"), figures / "p1_causes.png"))


if __name__ == "__main__":
    main()
