"""Markdown tables of the README, written from the files under results/."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .results import read_json
from .stages import ALL_STAGES, CHANGES
from .stats import CHAIN

CAUSE_LABELS = {
    "layer_norm_eps": "LayerNorm epsilon 1e-3",
    "gelu_tanh": "tanh GELU",
    "attention_scale": "attention scale 1/sqrt(128)",
    "mask_value": "mask constant -1e9",
    "softmax_float64": "softmax in float64",
}
BUILD_LABELS = {"aligned": "aligned", "library_defaults": "Keras LayerNorm epsilon"}


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def _sci(value: float) -> str:
    return f"{value:.1e}"


def _yes(flag: bool) -> str:
    return "yes" if flag else "no"


def parity_table(parity: dict[str, Any]) -> str:
    """Largest logit and gradient differences of each build over the three seeds."""
    rows = []
    for build in ("aligned", "library_defaults"):
        for variant in ("scratch", "builtin"):
            picked = [
                r
                for r in parity["rows"]
                if (r["build"], r["variant"]) == (build, variant)
            ]
            rows.append(
                [
                    BUILD_LABELS[build],
                    f"`{variant}`",
                    _sci(max(r["max_abs_logit_difference"] for r in picked)),
                    _yes(all(r["logit_within_tolerance"] for r in picked)),
                    _sci(max(r["max_relative_gradient_difference"] for r in picked)),
                    _yes(all(r["gradient_within_tolerance"] for r in picked)),
                ]
            )
    header = ["Build", "Variant", "Logits", "Within 1e-4", "Gradients", "Within 1e-3"]
    return _table(header, rows)


def cause_table(parity: dict[str, Any]) -> str:
    """Effect of each single change on the aligned `scratch` build over the seeds."""
    rows = []
    for key, label in CAUSE_LABELS.items():
        picked = [r for r in parity["rows"] if r["build"] == f"change:{key}"]
        logit = max(r["max_abs_logit_difference"] for r in picked)
        rows.append(
            [
                label,
                _sci(logit),
                _sci(max(r["max_relative_gradient_difference"] for r in picked)),
                _yes(logit > parity["tolerances"]["logit"]),
            ]
        )
    header = ["Change", "Logits", "Gradients", "Logits move by more than 1e-4"]
    return _table(header, rows)


def defaults_table(defaults: dict[str, Any]) -> str:
    """One row per default: the value in each library and the stage that aligns it."""
    versions = defaults["versions"]
    header = [
        "Id",
        "Item",
        f"PyTorch {versions['torch']}",
        f"Keras {versions['keras']}",
        "Same",
        "Stage",
    ]
    rows = [
        [
            r["id"],
            r["item"],
            r["torch"],
            r["keras"],
            _yes(r["same"]),
            r["stage"] or "none",
        ]
        for r in defaults["rows"]
    ]
    return _table(header, rows)


def _loss(value: float) -> str:
    return f"{value:.4f}"


def _signed(value: float) -> str:
    return f"{value:+.4f}"


def final_loss_table(recipe: dict[str, Any]) -> str:
    """Validation loss at step 200 for every stage over the three seeds."""
    rows = []
    for stage in ALL_STAGES:
        f = recipe["stages"][stage]["final"]
        rows.append(
            [
                stage,
                CHANGES[stage],
                _loss(f["mean"]),
                _loss(f["std"]),
                _loss(f["min"]),
                _loss(f["max"]),
                f"{_loss(f['ci_low'])} to {_loss(f['ci_high'])}",
            ]
        )
    header = ["Stage", "What it is", "Mean", "Std", "Min", "Max", "95% interval"]
    return _table(header, rows)


def attribution_table(recipe: dict[str, Any]) -> str:
    """Paired change, share of the gap and the inside-the-spread check per stage."""
    rows = []
    for stage in ALL_STAGES:
        entry = recipe["stages"][stage]
        if "change_from_previous" in entry:
            step = entry["change_from_previous"]
            change = (
                f"{_signed(step['mean'])} ({_signed(step['ci_low'])} to "
                f"{_signed(step['ci_high'])})"
            )
            share = f"{entry['share_removed'] * 100:.0f}%"
        else:
            change, share = "none", "none"
        versus = entry["minus_torch"]
        inside = ", ".join(
            _yes(entry["inside_spread"][str(t)]) for t in (100, 150, 200)
        )
        rows.append(
            [
                stage,
                change,
                share,
                "none" if stage == "T" else _signed(versus["mean"]),
                inside,
            ]
        )
    header = [
        "Stage",
        "Paired change from the stage before",
        "Share of the gap",
        "Mean minus T at step 200",
        "Inside the spread at 100, 150, 200",
    ]
    return _table(header, rows)


def pipeline_table(pipe: dict[str, Any]) -> str:
    """Batches of two epochs that each pipeline yields and that equal the reference."""
    rows = [
        [
            str(r["seed"]),
            str(r["reference_batches"]),
            f"{r['tf_equal_reference']} of {r['tf_batches']}",
            f"{r['torch_equal_reference']} of {r['torch_batches']}",
            str(r["torch_equal_tf"]),
        ]
        for r in pipe["pipelines"]["by_seed"]
    ]
    header = [
        "Seed",
        "Reference batches",
        "`tf.data` equal to reference",
        "`DataLoader` equal to reference",
        "Equal to each other",
    ]
    return _table(header, rows)


def shuffle_table(pipe: dict[str, Any]) -> str:
    """Rows in the same place and common rows in the first batch, per shuffle pair."""
    seeds = pipe["pipelines"]["native_shuffles"]
    pairs = list(seeds[0]["pairs"])
    rows = []
    for pair in pairs:
        cells = []
        for entry in seeds:
            counts = entry["pairs"][pair]
            cells.append(
                f"{counts['equal_positions']} / {counts['first_batch_common_rows']}"
            )
        rows.append([pair, *cells])
    header = ["Pair of orders", *[f"Seed {entry['seed']}" for entry in seeds]]
    return _table(header, rows)


def export_sentence(pipe: dict[str, Any]) -> str:
    """One sentence on the reloaded SavedModel against the in-memory model."""
    export = pipe["export"]
    return (
        f"The SavedModel reloaded in a fresh process differs from the in-memory model "
        f"by at most {_sci(export['max_abs_difference'])} on {export['rows']} "
        f"validation sequences (tolerance {_sci(export['tolerance'])})."
    )


def timing_table(pipe: dict[str, Any]) -> str:
    """Median forward time per configuration, relative to PyTorch eager."""
    rows = []
    for key, block in pipe["timings"].items():
        size = key.removeprefix("batch_")
        base = block["measured"]["PyTorch eager"]["median_ms"]
        for name, stats in block["measured"].items():
            rows.append(
                [
                    size,
                    name,
                    f"{stats['median_ms']:.1f}",
                    f"{stats['median_ms'] / base:.2f}",
                    f"{stats['load1_mean']:.1f}",
                ]
            )
        for name, reason in block["unsupported"].items():
            rows.append([size, name, "not run", "none", reason])
    header = ["Batch", "Configuration", "Median ms", "Relative to PyTorch", "Load"]
    return _table(header, rows)


def headlines(parity: dict[str, Any], recipe: dict[str, Any]) -> list[str]:
    """Three plain sentences with the numbers that matter most."""
    aligned = [r for r in parity["rows"] if r["build"] == "aligned"]
    logit = max(r["max_abs_logit_difference"] for r in aligned)
    gradient = max(r["max_relative_gradient_difference"] for r in aligned)
    stages = recipe["stages"]
    removed = sum(stages[s]["share_removed"] for s in CHAIN[1:])
    verdict = recipe["verdict"]["defaults_explain_the_difference"]
    return [
        f"With every numeric choice taken from the spec, the Keras and PyTorch models "
        f"give the same logits to within {_sci(logit)} and the same gradients to "
        f"within {_sci(gradient)} in relative terms.",
        f"With every default left as it is, Keras ends 200 steps at a validation loss "
        f"of {stages['K0']['final']['mean']:.3f} nats per symbol and PyTorch at "
        f"{stages['T']['final']['mean']:.3f}, a gap of {recipe['gap']:.3f} that is "
        f"{recipe['gap_over_yardstick']:.1f} times the spread between PyTorch seeds.",
        f"Setting the listed defaults one at a time removes {removed * 100:.0f}% of "
        f"that gap, and Keras trained from the PyTorch initial weights ends "
        f"{stages['KC']['minus_torch']['mean']:+.3f} from PyTorch, so by the rule of "
        f"the protocol the listed defaults {'do' if verdict else 'do not'} explain "
        f"the difference.",
    ]


def epsilon_sentence(parity: dict[str, Any]) -> str:
    """The logit difference of the builds that keep the Keras LayerNorm epsilon."""
    kept = [r for r in parity["rows"] if r["build"] == "library_defaults"]
    worst = max(r["max_abs_logit_difference"] for r in kept)
    return (
        f"With the Keras LayerNorm epsilon left at its default the logits differ by up "
        f"to {_sci(worst)}, above the tolerance of "
        f"{_sci(parity['tolerances']['logit'])}."
    )


def equality_sentence(pipe: dict[str, Any]) -> str:
    """Batches of two epochs that the two pipelines share, summed over the seeds."""
    seeds = pipe["pipelines"]["by_seed"]
    total = sum(r["reference_batches"] for r in seeds)
    equal = sum(min(r["tf_equal_reference"], r["torch_equal_reference"]) for r in seeds)
    return (
        f"The `tf.data` pipeline and the `DataLoader` gave {equal} of {total} batches "
        f"equal to the reference over {len(seeds)} seeds and two epochs."
    )


def setup_sentence(recipe: dict[str, Any]) -> str:
    """Size of the model and of one run, from the setup block of recipe.json."""
    s = recipe["setup"]
    epochs = s["steps_per_run"] * s["batch_size"] / s["train_molecules"]
    return (
        f"The model has {s['parameters']:,} parameters. A run takes "
        f"{s['steps_per_run']} steps of {s['batch_size']} molecules, which is "
        f"{epochs:.2f} of one epoch over {s['train_molecules']:,} training molecules, "
        f"and is scored on {s['validation_molecules']:,} validation molecules."
    )


def timing_sentence(recipe: dict[str, Any]) -> str:
    """Wall time of the runs and the load of the laptop while they ran."""
    log = recipe["run_log"]
    loads = [r["load_average_start"][0] for r in log]
    loads += [r["load_average_end"][0] for r in log]
    hours = sum(r["seconds"] for r in log) / 3600
    return (
        f"The {len(log)} runs took {hours:.1f} hours in total, on a laptop whose "
        f"one-minute load average was between {min(loads):.0f} and {max(loads):.0f} "
        f"while they ran."
    )


def all_tables(results: Path) -> dict[str, str]:
    """Every table and sentence of the README by name, from the results folder."""
    parity = read_json(results / "parity.json")
    recipe = read_json(results / "recipe.json")
    pipe = read_json(results / "pipeline_export.json")
    lead = dict(enumerate(headlines(parity, recipe), start=1))
    return {
        **{f"headline_{n}": text for n, text in lead.items()},
        "p1_epsilon": epsilon_sentence(parity),
        "p1_parity": parity_table(parity),
        "p1_causes": cause_table(parity),
        "p2_defaults": defaults_table(read_json(results / "defaults.json")),
        "p3_setup": setup_sentence(recipe),
        "p3_timing": timing_sentence(recipe),
        "p3_final": final_loss_table(recipe),
        "p3_attribution": attribution_table(recipe),
        "p4_equality": equality_sentence(pipe),
        "p4_pipelines": pipeline_table(pipe),
        "p4_shuffles": shuffle_table(pipe),
        "p4_export": export_sentence(pipe),
        "p4_timings": timing_table(pipe),
    }
