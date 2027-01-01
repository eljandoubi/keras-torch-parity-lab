"""Names of the stages of the recipe ablation (P3) and what each one changes."""

TORCH_STAGE = "T"
KERAS_STAGES = ("K0", "K1", "K2", "K3", "K4", "K5", "K6", "KC")
ALL_STAGES = (TORCH_STAGE, *KERAS_STAGES)

CHANGES = {
    "T": "PyTorch with its own defaults",
    "K0": "Keras with its own defaults",
    "K1": "LayerNorm epsilon",
    "K2": "Dense and attention initialisation",
    "K3": "embedding initialisation",
    "K4": "output layer initialisation",
    "K5": "Adam epsilon",
    "K6": "AdamW weight decay",
    "KC": "PyTorch initial weights copied in",
}
