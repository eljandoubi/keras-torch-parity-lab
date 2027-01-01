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


def _and(items: list[str]) -> str:
    if len(items) == 1:
        return items[0]
    return ", ".join(items[:-1]) + " and " + items[-1]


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


def defaults_sentence(defaults: dict[str, Any]) -> str:
    """How many items of the defaults table differ and how many have a stage."""
    rows = defaults["rows"]
    differ = [r for r in rows if not r["same"]]
    loose = [r["id"] for r in differ if not r["stage"]]
    rest = f", and the others are {_and(loose)}" if loose else ""
    return (
        f"Of the {len(rows)} items, {len(differ)} differ between the two libraries and "
        f"{len(rows) - len(differ)} agree. Of the {len(differ)} that differ, the "
        f"stages of P3 cover {len(differ) - len(loose)}{rest}."
    )


def embedding_sentence(defaults: dict[str, Any]) -> str:
    """First Adam step of an embedding row whose id is repeated, in both libraries."""
    steps = defaults["embedding_adam_step_from_zero_lr_0.1_ids_1_2_4"]
    counts = [str(n) for n in steps["repeats"]]

    def join(values: list[float]) -> str:
        return ", ".join(f"{v:.4f}" for v in values)

    return (
        f"After one Adam step from zero with learning rate 0.1, an embedding row whose "
        f"id occurs {', '.join(counts[:-1])} and {counts[-1]} times in a batch sits at "
        f"{join(steps['torch'])} in PyTorch and at {join(steps['keras'])} in Keras."
    )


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
    if export["max_abs_difference"] == 0:
        gap = "gives exactly the same outputs as the in-memory model"
    else:
        gap = (
            "differs from the in-memory model by at most "
            f"{_sci(export['max_abs_difference'])}"
        )
    return (
        f"The SavedModel reloaded in a fresh process {gap} on {export['rows']} "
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


def conditions_sentence(pipe: dict[str, Any]) -> str:
    """Call counts, machine and thread limits under which the timings were taken."""
    c = pipe["conditions"]
    return (
        f"Each configuration got {c['warmup_calls']} warm-up calls and then "
        f"{c['repeats']} timed calls, on `{c['platform']}` ({c['machine']}, "
        f"{c['cpu_count']} logical CPUs) with TensorFlow held to "
        f"{c['tensorflow_intra_op_threads']} intra-op and "
        f"{c['tensorflow_inter_op_threads']} inter-op threads and PyTorch to "
        f"{c['torch_threads']} threads."
    )


def speed_sentence(pipe: dict[str, Any]) -> str:
    """Keras eager and the fastest TensorFlow configuration against PyTorch eager."""
    parts = []
    for key, block in pipe["timings"].items():
        size = key.removeprefix("batch_")
        measured = block["measured"]
        base = measured["PyTorch eager"]["median_ms"]
        others = [name for name in measured if name != "PyTorch eager"]
        fastest = min(others, key=lambda name: measured[name]["median_ms"])
        parts.append(
            f"at batch size {size}, Keras eager takes "
            f"{measured['Keras eager']['median_ms'] / base:.1f} times as long and the "
            f"fastest TensorFlow configuration, `{fastest}`, "
            f"{measured[fastest]['median_ms'] / base:.2f} times"
        )
    return "Relative to PyTorch eager, " + "; ".join(parts) + "."


def headlines(parity: dict[str, Any], recipe: dict[str, Any]) -> list[str]:
    """Three plain sentences with the numbers that matter most."""
    aligned = [r for r in parity["rows"] if r["build"] == "aligned"]
    logit = max(r["max_abs_logit_difference"] for r in aligned)
    gradient = max(r["max_relative_gradient_difference"] for r in aligned)
    stages = recipe["stages"]
    removed = sum(stages[s]["share_removed"] for s in CHAIN[1:])
    verdict = recipe["verdict"]["defaults_explain_the_difference"]
    kc_worst = max(abs(gap) for gap in recipe["kc_minus_torch_by_seed"])
    keras_spread = stages["K0"]["final"]["std"]
    if recipe["gap"] > keras_spread:
        versus_keras = "and larger than"
    else:
        versus_keras = "but smaller than"
    outside = [str(s) for s, ok in stages["K7"]["inside_spread"].items() if not ok]
    if verdict:
        ending = "so by the protocol's rule the defaults do explain the difference."
    else:
        unit = "step" if len(outside) == 1 else "steps"
        failure = f"fails at {unit} {_and(outside)}" if outside else "is not met"
        ending = (
            f"but the protocol's rule {failure}, so by that rule the defaults do "
            f"not explain the difference."
        )
    return [
        f"With every numeric choice taken from the spec, the Keras and PyTorch models "
        f"give the same logits to within {_sci(logit)} and the same gradients to "
        f"within {_sci(gradient)} in relative terms.",
        f"Left at their defaults, the final validation loss is "
        f"{stages['K0']['final']['mean']:.3f} nats per symbol for Keras and "
        f"{stages['T']['final']['mean']:.3f} for PyTorch, a gap of "
        f"{recipe['gap']:.3f} that is {recipe['gap_over_yardstick']:.1f} times the "
        f"PyTorch seed spread {versus_keras} the Keras one, {keras_spread:.3f}.",
        f"Setting the listed defaults removes {removed * 100:.0f}% of the gap, and "
        f"Keras trained from the PyTorch weights ends within {_sci(kc_worst)} of "
        f"PyTorch, {ending}",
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
        f"The `tf.data` pipeline and the `DataLoader` gave {equal:,} of {total:,} "
        f"batches equal to the reference over {len(seeds)} seeds and two epochs."
    )


def data_sentence(summary: dict[str, Any]) -> str:
    """Rows visited and skipped by the split, and the vocabulary, from data_summary."""
    skipped = summary["visited"] - summary["kept"]
    return (
        f"The split visited {summary['visited']:,} of the {summary['table_rows']:,} "
        f"rows of the table and skipped {skipped} of them, "
        f"{summary['share_skipped'] * 100:.2f}%: {summary['conversion_failed']} "
        f"conversions failed and {summary['too_long']} molecules had more than 65 "
        f"symbols. That gives a vocabulary of {summary['vocabulary_size']} symbols, "
        f"and {summary['unknown_symbols_in_validation']} validation symbols fall "
        f"outside it."
    )


def gap_sentence(recipe: dict[str, Any]) -> str:
    """The paired difference K0 minus T at the last step, with its interval."""
    d = recipe["stages"]["K0"]["minus_torch"]
    return (
        f"Paired by seed, K0 minus T at step {recipe['steps'][-1]} has a mean of "
        f"{d['mean']:+.4f} and a 95% interval from {d['ci_low']:+.4f} to "
        f"{d['ci_high']:+.4f}."
    )


def init_sentence(check: dict[str, Any]) -> str:
    """How close the initial weights of the last Keras stage are to PyTorch's."""
    return (
        f"At step 0, stage {check['stage']} has for each of the "
        f"{check['large_tensors']} tensors of at least {check['min_entries']:,} "
        f"entries a standard deviation within "
        f"{check['worst_large_deviation'] * 100:.1f}% of the PyTorch one, over the "
        f"{len(check['seeds'])} seeds, and its {check['constant_tensors']} constant "
        f"tensors {'equal' if check['constants_equal'] else 'do not equal'} the "
        f"PyTorch ones."
    )


def kc_sentence(recipe: dict[str, Any]) -> str:
    """KC minus T at the last step for each seed, next to the yardstick."""
    gaps = ", ".join(f"{gap:+.1e}" for gap in recipe["kc_minus_torch_by_seed"])
    worst = max(recipe["kc_train_loss_max_difference_by_seed"])
    return (
        f"KC minus T at step 200, seed by seed, is {gaps}; the yardstick is "
        f"{recipe['yardstick']:.4f}. Over all {recipe['steps'][-1]} steps of every "
        f"seed, the training loss of KC differs from that of T by at most "
        f"{_sci(worst)}."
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
    defaults = read_json(results / "defaults.json")
    lead = dict(enumerate(headlines(parity, recipe), start=1))
    return {
        **{f"headline_{n}": text for n, text in lead.items()},
        "p1_epsilon": epsilon_sentence(parity),
        "p1_parity": parity_table(parity),
        "p1_causes": cause_table(parity),
        "p2_summary": defaults_sentence(defaults),
        "p2_embedding": embedding_sentence(defaults),
        "p2_defaults": defaults_table(defaults),
        "p3_data": data_sentence(read_json(results / "data_summary.json")),
        "p3_setup": setup_sentence(recipe),
        "p3_gap": gap_sentence(recipe),
        "p3_kc": kc_sentence(recipe),
        "p3_init": init_sentence(read_json(results / "init_check.json")),
        "p3_timing": timing_sentence(recipe),
        "p3_final": final_loss_table(recipe),
        "p3_attribution": attribution_table(recipe),
        "p4_equality": equality_sentence(pipe),
        "p4_pipelines": pipeline_table(pipe),
        "p4_shuffles": shuffle_table(pipe),
        "p4_export": export_sentence(pipe),
        "p4_conditions": conditions_sentence(pipe),
        "p4_speed": speed_sentence(pipe),
        "p4_timings": timing_table(pipe),
    }
