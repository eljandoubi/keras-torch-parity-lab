"""Names, constants and one-line descriptions of the stages of P3."""

from collections.abc import Sequence

LEARNING_RATE = 1e-3
BATCH_SIZE = 64
STEPS = 200
EVAL_STEPS = (0, 50, 100, 150, 200)
EVAL_BATCH = 100
SEEDS = (0, 1, 2)

TORCH_STAGE = "T"
KERAS_STAGES = ("K0", "K1", "K2", "K3", "K4", "K5", "K6", "K7", "KC")
ALL_STAGES = (TORCH_STAGE, *KERAS_STAGES)
FRAMEWORK_STAGES = {"torch": (TORCH_STAGE,), "keras": KERAS_STAGES}

CHANGES = {
    "T": "PyTorch with its own defaults",
    "K0": "Keras with its own defaults",
    "K1": "LayerNorm epsilon",
    "K2": "Dense and attention initialisation",
    "K3": "embedding initialisation",
    "K4": "output layer initialisation",
    "K5": "Adam epsilon",
    "K6": "AdamW weight decay",
    "K7": "embedding gradient made dense",
    "KC": "PyTorch initial weights copied in",
}


def stages_to_run(framework: str, names: Sequence[str] | None) -> list[str]:
    """The stages named, or all of the framework; ValueError for another stage."""
    allowed = FRAMEWORK_STAGES[framework]
    wrong = [name for name in names or () if name not in allowed]
    if wrong:
        raise ValueError(
            f"{framework} trains stages {', '.join(allowed)}, not {', '.join(wrong)}"
        )
    return list(names or allowed)
