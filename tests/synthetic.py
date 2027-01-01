"""Run records with round numbers, so that tables and statistics check by hand."""

from keras_torch_parity.stages import ALL_STAGES

STEPS = [0, 50, 100, 150, 200]
# Final validation loss of each stage for seeds 0, 1, 2. The means are 1.1 for T,
# 1.6, 1.4, 1.3, 1.3, 1.25, 1.25 and 1.15 for K0 to K6 and T has sample std 0.1.
FINAL = {
    "T": [1.0, 1.1, 1.2],
    "K0": [1.5, 1.6, 1.7],
    "K1": [1.3, 1.4, 1.5],
    "K2": [1.2, 1.3, 1.4],
    "K3": [1.2, 1.3, 1.4],
    "K4": [1.15, 1.25, 1.35],
    "K5": [1.15, 1.25, 1.35],
    "K6": [1.05, 1.15, 1.25],
    "KC": [1.02, 1.07, 1.25],
}


def make_runs(k6_offset_at_100=0.3, wrong_digest=None):
    """Curves that end at FINAL and sit 0.3 above it at step 100, 0.1 at step 150."""
    runs = {}
    for stage in ALL_STAGES:
        runs[stage] = {}
        for seed in range(3):
            end = FINAL[stage][seed]
            at_100 = k6_offset_at_100 if stage == "K6" else 0.3
            digest = "other" if (stage, seed) == wrong_digest else f"digest{seed}"
            runs[stage][seed] = {
                "val_steps": STEPS,
                "val_loss": [4.0, 3.0, end + at_100, end + 0.1, end],
                "train_loss": [4.0 - 0.01 * i for i in range(20)],
                "batch_digest": digest,
                "framework": "torch" if stage == "T" else "keras",
                "stage": stage,
                "seed": seed,
                "seconds": 10.0,
                "load_average_start": [1.0, 1.0, 1.0],
                "load_average_end": [1.0, 1.0, 1.0],
            }
    return runs
