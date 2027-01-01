"""Draw the three README figures into results/figures."""

from pathlib import Path

from keras_torch_parity.figures import parity_causes, stage_finals, training_curves
from keras_torch_parity.results import read_json
from keras_torch_parity.stages import ALL_STAGES

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    results = ROOT / "results"
    runs: dict[str, dict[int, dict]] = {stage: {} for stage in ALL_STAGES}
    for path in sorted((results / "runs").glob("*.json")):
        run = read_json(path)
        runs[run["stage"]][run["seed"]] = run
    figures = results / "figures"
    print(training_curves(runs, figures / "p3_training_loss.png"))
    print(stage_finals(read_json(results / "recipe.json"), figures / "p3_stages.png"))
    print(parity_causes(read_json(results / "parity.json"), figures / "p1_causes.png"))


if __name__ == "__main__":
    main()
