"""P3: read every run file under results/runs and write results/recipe.json."""

from pathlib import Path

from keras_torch_parity.results import read_json, write_json
from keras_torch_parity.spec import ModelSpec
from keras_torch_parity.stages import ALL_STAGES, BATCH_SIZE, SEEDS, STEPS
from keras_torch_parity.stats import summarise

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    runs: dict[str, dict[int, dict]] = {stage: {} for stage in ALL_STAGES}
    for path in sorted((ROOT / "results" / "runs").glob("*.json")):
        run = read_json(path)
        runs[run["stage"]][run["seed"]] = run
    missing = [f"{s}_seed{n}" for s in ALL_STAGES for n in SEEDS if n not in runs[s]]
    if missing:
        raise SystemExit(f"missing runs: {', '.join(missing)}")
    summary = summarise(runs)
    summary["run_log"] = [
        {
            "stage": stage,
            "seed": seed,
            "framework": run["framework"],
            "seconds": run["seconds"],
            "load_average_start": run["load_average_start"],
            "load_average_end": run["load_average_end"],
            "batch_digest": run["batch_digest"],
        }
        for stage in ALL_STAGES
        for seed, run in sorted(runs[stage].items())
    ]
    data = read_json(ROOT / "results" / "data_summary.json")
    summary["setup"] = {
        "parameters": ModelSpec(vocab_size=data["vocabulary_size"]).parameter_count(),
        "batch_size": BATCH_SIZE,
        "steps_per_run": STEPS,
        "train_molecules": data["train_molecules"],
        "validation_molecules": data["val_molecules"],
    }
    summary["versions"] = runs["T"][0]["versions"]
    print(write_json(ROOT / "results" / "recipe.json", summary))


if __name__ == "__main__":
    main()
