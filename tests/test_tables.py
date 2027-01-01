import json

from synthetic import make_runs, parity_rows

from keras_torch_parity import tables
from keras_torch_parity.stats import summarise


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
    assert by_stage["K7"].endswith("| yes, yes, yes |")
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
        "conditions": {
            "platform": "Linux-6.1.0-x86_64-with-glibc2.36",
            "machine": "x86_64",
            "cpu_count": 8,
            "tensorflow_intra_op_threads": 4,
            "tensorflow_inter_op_threads": 2,
            "torch_threads": 3,
            "warmup_calls": 3,
            "repeats": 30,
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
    exact = pipe()
    exact["export"]["max_abs_difference"] = 0.0
    assert tables.export_sentence(exact) == (
        "The SavedModel reloaded in a fresh process gives exactly the same outputs "
        "as the in-memory model on 64 validation sequences (tolerance 1.0e-05)."
    )
    lines = tables.timing_table(pipe()).splitlines()
    assert lines[2] == "| 1 | PyTorch eager | 10.0 | 1.00 | 5.0 |"
    assert lines[3] == "| 1 | Keras eager | 25.0 | 2.50 | 5.5 |"
    assert (
        lines[4]
        == "| 1 | tf.function jit_compile | not run | none | RuntimeError: none |"
    )


def test_conditions_sentence_by_hand():
    assert tables.conditions_sentence(pipe()) == (
        "Each configuration got 3 warm-up calls and then 30 timed calls, on "
        "`Linux-6.1.0-x86_64-with-glibc2.36` (x86_64, 8 logical CPUs) with "
        "TensorFlow held to 4 intra-op and 2 inter-op threads and PyTorch to 3 "
        "threads."
    )


def test_speed_sentence_names_the_fastest_tensorflow_configuration():
    payload = pipe()
    payload["timings"]["batch_1"]["measured"]["tf.function"] = {
        "median_ms": 12.0,
        "load1_mean": 5.2,
    }
    assert tables.speed_sentence(payload) == (
        "Relative to PyTorch eager, at batch size 1, Keras eager takes 2.5 times as "
        "long and the fastest TensorFlow configuration, `tf.function`, 1.20 times."
    )


def test_headlines_by_hand():
    first, second, third = tables.headlines(parity_rows(), summarise(make_runs()))
    assert first == (
        "With every numeric choice taken from the spec, the Keras and PyTorch models "
        "give the same logits to within 2.0e-06 and the same gradients to within "
        "4.0e-06 in relative terms."
    )
    assert second == (
        "Left at their defaults, the final validation loss is 1.600 nats per symbol "
        "for Keras and 1.100 for PyTorch, a gap of 0.500 that is 5.0 times the "
        "PyTorch seed spread and larger than the Keras one, 0.100."
    )
    assert third == (
        "Setting the listed defaults removes 90% of the gap, and Keras trained from "
        "the PyTorch weights ends within 5.0e-02 of PyTorch, so by the protocol's "
        "rule the defaults do explain the difference."
    )


def test_headline_says_smaller_when_the_keras_spread_exceeds_the_gap():
    runs = make_runs()
    runs["K0"][0]["val_loss"][-1] = 0.5
    second = tables.headlines(parity_rows(), summarise(runs))[1]
    assert "but smaller than the Keras one, 0." in second


def test_gap_sentence_gives_the_paired_interval_of_k0_minus_t():
    recipe = summarise(make_runs())
    assert tables.gap_sentence(recipe) == (
        "Paired by seed, K0 minus T at step 200 has a mean of +0.5000 and a 95% "
        "interval from +0.5000 to +0.5000."
    )


def test_headline_names_the_failing_step_when_the_rule_fails():
    runs = make_runs(k7_offset_at_100=0.5)
    assert tables.headlines(parity_rows(), summarise(runs))[2].endswith(
        "but the protocol's rule fails at step 100, so by that rule the defaults "
        "do not explain the difference."
    )


def test_and_joins_one_two_and_three_items():
    assert tables._and(["100"]) == "100"
    assert tables._and(["100", "150"]) == "100 and 150"
    assert tables._and(["100", "150", "200"]) == "100, 150 and 200"


def test_epsilon_and_equality_sentences():
    assert tables.epsilon_sentence(parity_rows()) == (
        "With the Keras LayerNorm epsilon left at its default the logits differ by up "
        "to 1.6e-03, above the tolerance of 1.0e-04."
    )
    assert tables.equality_sentence(pipe()) == (
        "The `tf.data` pipeline and the `DataLoader` gave 624 of 624 batches equal to "
        "the reference over 1 seeds and two epochs."
    )


def recipe_with_setup():
    recipe = summarise(make_runs())
    recipe["setup"] = {
        "parameters": 822353,
        "batch_size": 64,
        "steps_per_run": 200,
        "train_molecules": 20000,
        "validation_molecules": 2000,
    }
    run = {"seconds": 1800.0, "load_average_start": [10.4, 1, 1]}
    run["load_average_end"] = [20.6, 1, 1]
    recipe["run_log"] = [run, run]
    return recipe


DATA_SUMMARY = {
    "visited": 22024,
    "kept": 22000,
    "table_rows": 249455,
    "share_skipped": 24 / 22024,
    "conversion_failed": 0,
    "too_long": 24,
    "vocabulary_size": 81,
    "unknown_symbols_in_validation": 0,
}


def test_data_sentence_by_hand():
    assert tables.data_sentence(DATA_SUMMARY) == (
        "The split visited 22,024 of the 249,455 rows of the table and skipped 24 of "
        "them, 0.11%: 0 conversions failed and 24 molecules had more than 65 symbols. "
        "That gives a vocabulary of 81 symbols, and 0 validation symbols fall "
        "outside it."
    )


INIT_CHECK = {
    "stage": "K7",
    "seeds": [0, 1, 2],
    "min_entries": 8000,
    "large_tensors": 23,
    "worst_large_deviation": 0.0184,
    "constant_tensors": 30,
    "constants_equal": True,
}


def test_init_sentence_by_hand():
    assert tables.init_sentence(INIT_CHECK) == (
        "At step 0, stage K7 has for each of the 23 tensors of at least 8,000 "
        "entries a standard deviation within 1.8% of the PyTorch one, over the 3 "
        "seeds, and its 30 constant tensors equal the PyTorch ones."
    )
    unequal = dict(INIT_CHECK, constants_equal=False)
    assert tables.init_sentence(unequal).endswith("do not equal the PyTorch ones.")


def test_kc_sentence_by_hand():
    runs = make_runs()
    runs["KC"][1]["train_loss"][5] += 0.002
    assert tables.kc_sentence(summarise(runs)) == (
        "KC minus T at step 200, seed by seed, is +2.0e-02, -3.0e-02, +5.0e-02; the "
        "yardstick is 0.1000. Over all 200 steps of every seed, the training loss "
        "of KC differs from that of T by at most 2.0e-03."
    )


def test_setup_and_timing_sentences():
    recipe = recipe_with_setup()
    assert tables.setup_sentence(recipe) == (
        "The model has 822,353 parameters. A run takes 200 steps of 64 molecules, "
        "which is 0.64 of one epoch over 20,000 training molecules, and is scored "
        "on 2,000 validation molecules."
    )
    assert tables.timing_sentence(recipe) == (
        "The 2 runs took 1.0 hours in total, on a laptop whose one-minute load "
        "average was between 10 and 21 while they ran."
    )


def defaults_payload():
    def row(row_id, same, stage):
        return {
            "id": row_id,
            "item": "x",
            "torch": "a",
            "keras": "b",
            "same": same,
            "stage": stage,
        }

    return {
        "versions": {"torch": "9.1.0", "keras": "8.2.0"},
        "rows": [row("D1", False, "K1"), row("D8", True, ""), row("D9", False, "")],
        "embedding_adam_step_from_zero_lr_0.1_ids_1_2_4": {
            "repeats": [1, 2, 4],
            "torch": [-0.1, -0.1, -0.1],
            "keras": [-0.1, -0.14142, -0.2],
        },
    }


def test_defaults_sentences_by_hand():
    assert tables.defaults_sentence(defaults_payload()) == (
        "Of the 3 items, 2 differ between the two libraries and 1 agree. Of the 2 "
        "that differ, the stages of P3 cover 1, and the others are D9."
    )
    assert tables.embedding_sentence(defaults_payload()) == (
        "After one Adam step from zero with learning rate 0.1, an embedding row whose "
        "id occurs 1, 2 and 4 times in a batch sits at -0.1000, -0.1000, -0.1000 in "
        "PyTorch and at -0.1000, -0.1414, -0.2000 in Keras."
    )


def test_all_tables_reads_the_result_files(tmp_path):
    files = {
        "parity.json": parity_rows(),
        "recipe.json": recipe_with_setup(),
        "pipeline_export.json": pipe(),
        "defaults.json": defaults_payload(),
        "data_summary.json": DATA_SUMMARY,
        "init_check.json": INIT_CHECK,
    }
    for name, payload in files.items():
        (tmp_path / name).write_text(json.dumps(payload))
    found = tables.all_tables(tmp_path)
    assert list(found)[:3] == ["headline_1", "headline_2", "headline_3"]
    assert {
        "p1_parity",
        "p1_causes",
        "p2_summary",
        "p2_embedding",
        "p2_defaults",
        "p3_setup",
        "p3_timing",
        "p3_final",
        "p3_attribution",
    } <= set(found)
    assert {"p4_equality", "p4_pipelines", "p4_shuffles", "p4_export"} <= set(found)
    assert found["p4_conditions"] == tables.conditions_sentence(pipe())
    assert found["p1_parity"] == tables.parity_table(parity_rows())
