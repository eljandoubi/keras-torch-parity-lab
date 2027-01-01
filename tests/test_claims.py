"""README sentences that are not generated but state a result, checked on results/."""

from dataclasses import replace
from pathlib import Path

from keras_torch_parity.parity import single_setting_changes
from keras_torch_parity.recipe import keras_stages
from keras_torch_parity.results import read_json
from keras_torch_parity.spec import ModelSpec
from keras_torch_parity.tf_model import TfOptions

RESULTS = Path(__file__).resolve().parents[1] / "results"
README = (RESULTS.parent / "README.md").read_text()
PARITY = read_json(RESULTS / "parity.json")
RECIPE = read_json(RESULTS / "recipe.json")
STAGES = RECIPE["stages"]
YARDSTICK = RECIPE["yardstick"]


def logit_max(build: str, variant: str = "scratch") -> float:
    rows = [r for r in PARITY["rows"] if r["build"] == build]
    return max(r["max_abs_logit_difference"] for r in rows if r["variant"] == variant)


def mean(stage: str) -> float:
    return STAGES[stage]["final"]["mean"]


def test_aligned_builds_pass_both_tolerances_for_both_variants():
    rows = [r for r in PARITY["rows"] if r["build"] == "aligned"]
    assert len(rows) == 6
    assert all(r["logit_within_tolerance"] for r in rows)
    assert all(r["gradient_within_tolerance"] for r in rows)


def test_the_library_default_build_is_the_aligned_build_with_the_keras_epsilon():
    spec = ModelSpec(vocab_size=11)
    aligned = TfOptions.aligned(spec)
    library = TfOptions.library_defaults(spec)
    assert library != aligned
    assert library == single_setting_changes(spec, aligned)["layer_norm_eps"]


def test_the_single_changes_sort_as_the_cause_paragraph_says():
    tolerance = PARITY["tolerances"]["logit"]
    changes = ["attention_scale", "gelu_tanh", "layer_norm_eps", "mask_value"]
    changes.append("softmax_float64")
    largest = {name: logit_max(f"change:{name}") for name in changes}
    assert max(largest, key=lambda name: largest[name]) == "attention_scale"
    assert largest["gelu_tanh"] > tolerance
    assert largest["mask_value"] < tolerance
    assert largest["softmax_float64"] < tolerance


def test_the_gelu_the_models_call_is_exact_and_keras_ops_defaults_to_tanh():
    rows = {row["id"]: row for row in read_json(RESULTS / "defaults.json")["rows"]}
    assert rows["D14"]["same"] and rows["D14"]["torch"] == "exact (erf)"
    assert rows["D14"]["keras"] == "exact (erf); tanh in keras.ops.gelu"


def test_there_are_ten_stages_and_their_batches_are_equal_for_every_seed():
    assert len(STAGES) == 10
    assert all(RECIPE["batch_digests_equal_by_seed"].values())


def test_the_k0_gap_passes_the_yardstick_but_its_interval_contains_zero():
    paired = STAGES["K0"]["minus_torch"]
    assert RECIPE["gap"] > YARDSTICK
    assert paired["ci_low"] < 0 < paired["ci_high"]
    assert min(STAGES["K0"]["final_by_seed"]) < min(STAGES["T"]["final_by_seed"])


def test_keras_defaults_spread_more_and_the_torch_initialisers_do_not():
    torch_std = STAGES["T"]["final"]["std"]
    for stage in ("K0", "K1", "K2"):
        assert STAGES[stage]["final"]["std"] > 5 * torch_std
    for stage in ("K4", "K5", "K6", "K7"):
        assert STAGES[stage]["final"]["std"] < 2 * torch_std


def test_k2_and_k3_cancel_and_k4_closes_most_of_what_is_left():
    assert STAGES["K2"]["change_from_previous"]["mean"] > 0
    assert STAGES["K3"]["change_from_previous"]["mean"] < 0
    assert abs(mean("K3") - mean("K1")) < YARDSTICK
    assert mean("K3") - mean("K4") > 0.5 * (mean("K3") - mean("T"))


def test_k5_k6_and_k7_each_move_the_mean_by_less_than_the_yardstick():
    for stage in ("K5", "K6", "K7"):
        assert abs(STAGES[stage]["change_from_previous"]["mean"]) < YARDSTICK


def test_k1_has_a_positive_share_and_an_interval_that_contains_zero():
    change = STAGES["K1"]["change_from_previous"]
    assert STAGES["K1"]["share_removed"] > 0
    assert change["ci_low"] < 0 < change["ci_high"]


def test_the_rule_fails_at_step_100_only_where_the_torch_seeds_are_closest():
    inside = STAGES["K7"]["inside_spread"]
    assert inside == {"100": False, "150": True, "200": True}
    spread = RECIPE["spread_by_step"]
    steps = RECIPE["steps"]
    assert steps[spread.index(min(spread))] == 100
    assert RECIPE["verdict"]["defaults_explain_the_difference"] is False


def test_kc_differs_from_k7_only_in_the_copied_initial_weights():
    stages = keras_stages(ModelSpec(vocab_size=11))
    assert replace(stages["KC"], name="K7", torch_weights=False) == stages["K7"]


def test_the_initial_weights_of_k7_match_the_torch_statistics():
    check = read_json(RESULTS / "init_check.json")
    assert check["stage"] == "K7"
    assert check["worst_large_deviation"] < 0.03
    assert check["constants_equal"]


def test_the_limits_give_the_conditions_of_the_timings():
    c = read_json(RESULTS / "pipeline_export.json")["conditions"]
    limits = README.split("\n## Limits\n")[1]
    bullet = next(line for line in limits.splitlines() if "timings" in line)
    assert f"({c['machine']}, {c['cpu_count']} logical CPUs)" in bullet
    threads = f"{c['tensorflow_intra_op_threads']} intra-op and "
    threads += f"{c['tensorflow_inter_op_threads']} inter-op threads"
    assert threads in bullet
    assert f"PyTorch to {c['torch_threads']} threads" in bullet
    calls = f"{c['warmup_calls']} warm-up calls and {c['repeats']} timed calls"
    assert calls in bullet
