from synthetic import make_runs

from keras_torch_parity import tables
from keras_torch_parity.stats import summarise


def parity_rows():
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


def test_parity_table_takes_the_largest_over_seeds():
    lines = tables.parity_table(parity_rows()).splitlines()
    assert lines[0] == (
        "| Build | Variant | Logits | Within 1e-4 | Gradients | Within 1e-3 |"
    )
    assert lines[2] == "| aligned | `scratch` | 2.0e-06 | yes | 4.0e-06 | yes |"
    assert lines[5] == (
        "| Keras LayerNorm epsilon | `builtin` | 1.6e-03 | no | 6.0e-04 | yes |"
    )
    assert len(lines) == 6


def test_cause_table_marks_a_change_that_moves_logits_past_the_tolerance():
    lines = tables.cause_table(parity_rows()).splitlines()
    by_label = {line.split(" | ")[0].strip("| "): line for line in lines[2:]}
    assert by_label["LayerNorm epsilon 1e-3"].endswith("| yes |")
    assert by_label["tanh GELU"].endswith("| yes |")
    assert by_label["mask constant -1e9"].endswith("| no |")
    assert by_label["softmax in float64"].endswith("| no |")
    assert len(lines) == 7


def test_defaults_table_shows_versions_and_none_for_no_stage():
    defaults = {
        "versions": {"torch": "9.1.0", "keras": "8.2.0"},
        "rows": [
            {
                "id": "D1",
                "item": "eps",
                "torch": "1e-05",
                "keras": "0.001",
                "same": False,
                "stage": "K1",
            },
            {
                "id": "D2",
                "item": "betas",
                "torch": "(0.9, 0.999)",
                "keras": "(0.9, 0.999)",
                "same": True,
                "stage": "",
            },
        ],
    }
    lines = tables.defaults_table(defaults).splitlines()
    assert lines[0] == "| Id | Item | PyTorch 9.1.0 | Keras 8.2.0 | Same | Stage |"
    assert lines[2] == "| D1 | eps | 1e-05 | 0.001 | no | K1 |"
    assert lines[3] == "| D2 | betas | (0.9, 0.999) | (0.9, 0.999) | yes | none |"


def test_final_loss_table_by_hand():
    lines = tables.final_loss_table(summarise(make_runs())).splitlines()
    assert lines[2] == (
        "| T | PyTorch with its own defaults | 1.1000 | 0.1000 | 1.0000 | 1.2000 "
        "| 1.0000 to 1.2000 |"
    )
    assert lines[3].startswith("| K0 | Keras with its own defaults | 1.6000 | 0.1000 |")


def test_attribution_table_by_hand():
    lines = tables.attribution_table(summarise(make_runs())).splitlines()
    by_stage = {line.split(" | ")[0].strip("| "): line for line in lines[2:]}
    assert by_stage["T"] == "| T | none | none | none | yes, yes, yes |"
    assert by_stage["K1"] == (
        "| K1 | -0.2000 (-0.2000 to -0.2000) | 40% | +0.3000 | no, no, no |"
    )
    assert by_stage["K6"].endswith("| yes, yes, yes |")
    assert by_stage["KC"].startswith("| KC | none | none |")


def pipe():
    counts = {"equal_positions": 0, "first_batch_common_rows": 1}
    return {
        "pipelines": {
            "by_seed": [
                {
                    "seed": 0,
                    "reference_batches": 624,
                    "torch_batches": 624,
                    "tf_batches": 624,
                    "torch_equal_reference": 624,
                    "tf_equal_reference": 624,
                    "torch_equal_tf": 624,
                }
            ],
            "native_shuffles": [
                {"seed": 0, "pairs": {"a vs b": counts}},
                {"seed": 1, "pairs": {"a vs b": {**counts, "equal_positions": 2}}},
            ],
        },
        "export": {"max_abs_difference": 2.4e-7, "rows": 64, "tolerance": 1e-5},
        "timings": {
            "batch_1": {
                "measured": {
                    "PyTorch eager": {"median_ms": 10.0, "load1_mean": 5.0},
                    "Keras eager": {"median_ms": 25.0, "load1_mean": 5.5},
                },
                "unsupported": {"tf.function jit_compile": "RuntimeError: none"},
            }
        },
    }


def test_pipeline_and_shuffle_tables():
    lines = tables.pipeline_table(pipe()).splitlines()
    assert lines[2] == "| 0 | 624 | 624 of 624 | 624 of 624 | 624 |"
    shuffles = tables.shuffle_table(pipe()).splitlines()
    assert shuffles[0] == "| Pair of orders | Seed 0 | Seed 1 |"
    assert shuffles[2] == "| a vs b | 0 / 1 | 2 / 1 |"


def test_export_sentence_and_timing_table():
    assert tables.export_sentence(pipe()) == (
        "The SavedModel reloaded in a fresh process differs from the in-memory "
        "model by at most 2.4e-07 on 64 validation sequences (tolerance 1.0e-05)."
    )
    lines = tables.timing_table(pipe()).splitlines()
    assert lines[2] == "| 1 | PyTorch eager | 10.0 | 1.00 | 5.0 |"
    assert lines[3] == "| 1 | Keras eager | 25.0 | 2.50 | 5.5 |"
    assert (
        lines[4]
        == "| 1 | tf.function jit_compile | not run | none | RuntimeError: none |"
    )
