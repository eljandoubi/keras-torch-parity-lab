"""Run records with round numbers, so that tables and statistics check by hand."""

from keras_torch_parity.stages import ALL_STAGES

STEPS = [0, 50, 100, 150, 200]
# Final validation loss of each stage for seeds 0, 1, 2. The means are 1.1 for T,
# then 1.6, 1.4, 1.3, 1.3, 1.25, 1.25, 1.2 and 1.15 for K0 to K7. T has sample std 0.1.
FINAL = {
    "T": [1.0, 1.1, 1.2],
    "K0": [1.5, 1.6, 1.7],
    "K1": [1.3, 1.4, 1.5],
    "K2": [1.2, 1.3, 1.4],
    "K3": [1.2, 1.3, 1.4],
    "K4": [1.15, 1.25, 1.35],
    "K5": [1.15, 1.25, 1.35],
    "K6": [1.1, 1.2, 1.3],
    "K7": [1.05, 1.15, 1.25],
    "KC": [1.02, 1.07, 1.25],
}


def parity_rows():
    """Rows of results/parity.json with round numbers for two seeds."""

    def row(seed, variant, build, logit, gradient):
        return {
            "seed": seed,
            "variant": variant,
            "build": build,
            "max_abs_logit_difference": logit,
            "max_relative_gradient_difference": gradient,
            "logit_within_tolerance": logit <= 1e-4,
            "gradient_within_tolerance": gradient <= 1e-3,
        }

    rows = []
    for seed, scale in ((0, 1.0), (1, 2.0)):
        for variant in ("scratch", "builtin"):
            rows.append(row(seed, variant, "aligned", 1e-6 * scale, 2e-6 * scale))
            rows.append(row(seed, variant, "library_defaults", 8e-4 * scale, 6e-4))
        rows.append(row(seed, "scratch", "change:layer_norm_eps", 8e-4 * scale, 6e-4))
        rows.append(row(seed, "scratch", "change:gelu_tanh", 1.5e-4, 2e-4))
        rows.append(row(seed, "scratch", "change:attention_scale", 0.1, 0.2))
        rows.append(row(seed, "scratch", "change:mask_value", 1e-6, 2e-6))
        rows.append(row(seed, "scratch", "change:softmax_float64", 1.4e-6, 2e-6))
    return {"rows": rows, "tolerances": {"logit": 1e-4, "gradient": 1e-3}}


def make_runs(k7_offset_at_100=0.3, wrong_digest=None):
    """Curves that end at FINAL and sit 0.3 above it at step 100, 0.1 at step 150."""
    runs = {}
    for stage in ALL_STAGES:
        runs[stage] = {}
        for seed in range(3):
            end = FINAL[stage][seed]
            at_100 = k7_offset_at_100 if stage == "K7" else 0.3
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
