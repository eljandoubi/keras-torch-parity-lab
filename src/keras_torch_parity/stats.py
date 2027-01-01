"""Summary of the recipe ablation: spread, bootstrap intervals and shares removed."""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from .stages import ALL_STAGES, KERAS_STAGES, TORCH_STAGE

RESAMPLES = 10_000
CHECK_STEPS = (100, 150, 200)
CHAIN = ("K0", "K1", "K2", "K3", "K4", "K5", "K6", "K7")


def bootstrap_interval(
    values: Sequence[float], resamples: int = RESAMPLES
) -> tuple[float, float]:
    """95 percent percentile interval of the mean, seed 0, resampling the values."""
    data = np.asarray(values, dtype=float)
    picks = np.random.default_rng(0).integers(0, len(data), (resamples, len(data)))
    low, high = np.percentile(data[picks].mean(axis=1), [2.5, 97.5])
    return float(low), float(high)


def describe(values: Sequence[float]) -> dict[str, float]:
    """Mean, sample standard deviation, extremes and bootstrap interval of the mean."""
    data = np.asarray(values, dtype=float)
    low, high = bootstrap_interval(data)
    return {
        "mean": float(data.mean()),
        "std": float(data.std(ddof=1)),
        "min": float(data.min()),
        "max": float(data.max()),
        "ci_low": low,
        "ci_high": high,
    }


def summarise(runs: Mapping[str, Mapping[int, Mapping[str, Any]]]) -> dict[str, Any]:
    """All figures of P3 from the run records, stage then seed."""
    seeds = sorted(runs[TORCH_STAGE])
    steps = list(runs[TORCH_STAGE][seeds[0]]["val_steps"])
    curves = {
        stage: np.array([runs[stage][seed]["val_loss"] for seed in seeds])
        for stage in ALL_STAGES
    }
    spread = curves[TORCH_STAGE].std(axis=0, ddof=1)
    yardstick = float(spread[-1])
    final = {stage: curve[:, -1] for stage, curve in curves.items()}
    gap = float(final["K0"].mean() - final[TORCH_STAGE].mean())
    stages = {}
    for stage in ALL_STAGES:
        entry: dict[str, Any] = {
            "final": describe(final[stage]),
            "final_by_seed": [float(x) for x in final[stage]],
            "mean_curve": [float(x) for x in curves[stage].mean(axis=0)],
            "minus_torch": describe(final[stage] - final[TORCH_STAGE]),
        }
        if stage in CHAIN[1:]:
            before = CHAIN[CHAIN.index(stage) - 1]
            entry["change_from_previous"] = describe(final[stage] - final[before])
            entry["share_removed"] = float(
                (final[before].mean() - final[stage].mean()) / gap
            )
        distance = np.abs(curves[stage].mean(axis=0) - curves[TORCH_STAGE].mean(axis=0))
        entry["inside_spread"] = {
            str(t): bool(distance[steps.index(t)] <= spread[steps.index(t)])
            for t in CHECK_STEPS
        }
        stages[stage] = entry
    kc_gap = final["KC"] - final[TORCH_STAGE]
    train_gap = [
        float(
            np.abs(
                np.array(runs["KC"][seed]["train_loss"])
                - np.array(runs[TORCH_STAGE][seed]["train_loss"])
            ).max()
        )
        for seed in seeds
    ]
    digests = {
        str(seed): len({runs[stage][seed]["batch_digest"] for stage in ALL_STAGES}) == 1
        for seed in seeds
    }
    verdict = {
        "gap_exceeds_yardstick": gap > yardstick,
        "k7_inside_spread": all(stages["K7"]["inside_spread"].values()),
        "kc_within_yardstick_for_every_seed": bool(np.all(np.abs(kc_gap) <= yardstick)),
    }
    verdict["defaults_explain_the_difference"] = all(verdict.values())
    return {
        "seeds": seeds,
        "steps": steps,
        "spread_by_step": [float(x) for x in spread],
        "yardstick": yardstick,
        "gap": gap,
        "gap_over_yardstick": gap / yardstick,
        "share_left_after_k7": float(
            (final["K7"].mean() - final[TORCH_STAGE].mean()) / gap
        ),
        "stages": stages,
        "kc_minus_torch_by_seed": [float(x) for x in kc_gap],
        "kc_train_loss_max_difference_by_seed": train_gap,
        "batch_digests_equal_by_seed": digests,
        "verdict": verdict,
        "resamples": RESAMPLES,
        "keras_stages": list(KERAS_STAGES),
    }
