"""The three figures of the README, drawn from the results files."""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from .stages import ALL_STAGES
from .tables import CAUSE_LABELS

CURVE_STAGES = ("T", "K0", "K7", "KC")
SMOOTHING = 10


def _new() -> tuple[Figure, Axes]:
    figure = Figure(figsize=(6.4, 3.6))
    return figure, figure.subplots()


def _save(figure: Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(path, dpi=110)
    return path


def _moving_average(values: Sequence[float], width: int) -> np.ndarray:
    kernel = np.ones(width) / width
    return np.convolve(np.asarray(values, dtype=float), kernel, mode="valid")


def training_curves(
    runs: Mapping[str, Mapping[int, Mapping[str, Any]]], path: Path
) -> Path:
    """Mean training loss over the seeds, smoothed over ten steps, for four stages."""
    figure, axis = _new()
    for stage in CURVE_STAGES:
        curves = [run["train_loss"] for run in runs[stage].values()]
        mean = _moving_average(np.mean(curves, axis=0), SMOOTHING)
        axis.plot(np.arange(SMOOTHING, SMOOTHING + len(mean)), mean, label=stage)
    axis.set_xlabel("step")
    axis.set_ylabel("training loss, nats per symbol")
    axis.set_yscale("log")
    axis.legend()
    return _save(figure, path)


def stage_finals(recipe: Mapping[str, Any], path: Path) -> Path:
    """Final validation loss of each seed per stage, with the spread of stage T."""
    figure, axis = _new()
    torch_final = recipe["stages"]["T"]["final"]
    axis.axhspan(
        torch_final["mean"] - recipe["yardstick"],
        torch_final["mean"] + recipe["yardstick"],
        color="0.85",
        label="T mean plus or minus s(200)",
    )
    for x, stage in enumerate(ALL_STAGES):
        entry = recipe["stages"][stage]
        axis.scatter([x] * len(entry["final_by_seed"]), entry["final_by_seed"], s=14)
        axis.plot([x - 0.25, x + 0.25], [entry["final"]["mean"]] * 2, color="black")
    axis.set_xticks(range(len(ALL_STAGES)), ALL_STAGES)
    axis.set_ylabel("validation loss at step 200")
    axis.legend()
    return _save(figure, path)


def parity_causes(parity: Mapping[str, Any], path: Path) -> Path:
    """Largest logit difference of the aligned build and of each single change."""

    def largest(build: str, variant: str | None = None) -> float:
        return max(
            r["max_abs_logit_difference"]
            for r in parity["rows"]
            if r["build"] == build and variant in (None, r["variant"])
        )

    labels = ["aligned", *CAUSE_LABELS.values()]
    values = [largest("aligned", "scratch")]
    values += [largest(f"change:{key}") for key in CAUSE_LABELS]
    figure, axis = _new()
    axis.barh(labels, values)
    axis.axvline(parity["tolerances"]["logit"], color="black", linestyle="--")
    axis.set_xscale("log")
    axis.set_xlabel("largest logit difference, dashed line is the 1e-4 tolerance")
    return _save(figure, path)
