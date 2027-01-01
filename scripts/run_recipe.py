"""P3: train stage T with PyTorch or stages K0 to KC with Keras, one file per run."""

import argparse
from pathlib import Path

import torch

from keras_torch_parity.data import load_split
from keras_torch_parity.recipe import (
    keras_stages,
    recipe_data,
    train_keras,
    train_torch,
)
from keras_torch_parity.results import library_versions, reuse_run, write_json
from keras_torch_parity.spec import ModelSpec
from keras_torch_parity.stages import (
    EVAL_STEPS,
    KERAS_STAGES,
    SEEDS,
    STEPS,
    TORCH_STAGE,
)
from keras_torch_parity.tf_model import configure_threads

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("framework", choices=("torch", "keras"))
    parser.add_argument("--stages", nargs="*")
    parser.add_argument("--seeds", nargs="*", type=int, default=list(SEEDS))
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "runs")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    configure_threads()
    torch.set_num_threads(4)
    split = load_split(ROOT / "data" / "split.json")
    data = recipe_data(split, ModelSpec.context)
    spec = ModelSpec(vocab_size=data.vocab.size)
    eval_steps = tuple(s for s in EVAL_STEPS if s <= args.steps)
    default = [TORCH_STAGE] if args.framework == "torch" else list(KERAS_STAGES)
    names = args.stages or default
    stages = keras_stages(spec)
    expected = {
        "steps": args.steps,
        "val_steps": list(eval_steps),
        "versions": library_versions(),
    }
    for name in names:
        for seed in args.seeds:
            path = args.out / f"{name}_seed{seed}.json"
            try:
                keep = reuse_run(path, expected, args.overwrite)
            except ValueError as error:
                raise SystemExit(f"{error}; pass --overwrite to redo it") from error
            if keep:
                print(f"{name} seed {seed}: already there", flush=True)
                continue
            if args.framework == "torch":
                run = train_torch(spec, data, seed, args.steps, eval_steps)
            else:
                run = train_keras(
                    spec, data, stages[name], seed, args.steps, eval_steps
                )
            write_json(path, run)
            print(
                f"{name} seed {seed}: val {run['val_loss'][-1]:.4f} in "
                f"{run['seconds']} s, load {run['load_average_end'][0]}",
                flush=True,
            )


if __name__ == "__main__":
    main()
