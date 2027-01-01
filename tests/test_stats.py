import math

import pytest
from synthetic import FINAL, make_runs

from keras_torch_parity.stats import bootstrap_interval, describe, summarise


def test_describe_by_hand():
    result = describe([1.0, 2.0, 6.0])
    assert result["mean"] == 3.0
    assert result["std"] == pytest.approx(math.sqrt(7))
    assert (result["min"], result["max"]) == (1.0, 6.0)


def test_three_values_give_an_interval_equal_to_their_range():
    assert bootstrap_interval([0.3, 1.7, 0.9]) == (0.3, 1.7)
    assert bootstrap_interval([2.0, 2.0, 2.0]) == (2.0, 2.0)


def test_many_values_give_an_interval_inside_the_range():
    low, high = bootstrap_interval([float(x) for x in range(20)])
    assert 0 < low < 9.5 < high < 19


def test_the_interval_does_not_depend_on_the_call():
    assert bootstrap_interval([0.1, 0.4, 0.2]) == bootstrap_interval([0.1, 0.4, 0.2])


def test_yardstick_gap_and_shares_by_hand():
    summary = summarise(make_runs())
    assert summary["yardstick"] == pytest.approx(0.1)
    assert summary["gap"] == pytest.approx(0.5)
    assert summary["gap_over_yardstick"] == pytest.approx(5.0)
    shares = {k: summary["stages"][k].get("share_removed") for k in summary["stages"]}
    assert shares["K1"] == pytest.approx(0.4)
    assert shares["K2"] == pytest.approx(0.2)
    assert shares["K3"] == pytest.approx(0.0, abs=1e-9)
    assert shares["K4"] == pytest.approx(0.1)
    assert shares["K5"] == pytest.approx(0.0, abs=1e-9)
    assert shares["K6"] == pytest.approx(0.1)
    assert shares["K7"] == pytest.approx(0.1)
    assert summary["share_left_after_k7"] == pytest.approx(0.1)
    assert sum(v for k, v in shares.items() if v is not None) == pytest.approx(0.9)


def test_paired_differences_by_hand():
    stages = summarise(make_runs())["stages"]
    assert stages["K0"]["minus_torch"]["mean"] == pytest.approx(0.5)
    assert stages["K0"]["minus_torch"]["std"] == pytest.approx(0.0, abs=1e-9)
    assert stages["K1"]["change_from_previous"]["mean"] == pytest.approx(-0.2)
    assert stages["KC"]["minus_torch"]["min"] == pytest.approx(-0.03)
    assert stages["KC"]["minus_torch"]["max"] == pytest.approx(0.05)


def test_spread_by_step_is_the_sample_std_of_the_torch_runs():
    summary = summarise(make_runs())
    assert summary["spread_by_step"] == pytest.approx(
        [0.0, 0.0, 0.1, 0.1, 0.1], abs=1e-9
    )


def test_a_curve_outside_the_spread_at_step_100_fails_the_check():
    # K7 sits 0.5 above its end at step 100, T 0.3: mean distance 0.25 > 0.1.
    summary = summarise(make_runs(k7_offset_at_100=0.5))
    inside = summary["stages"]["K7"]["inside_spread"]
    assert inside == {"100": False, "150": True, "200": True}
    assert summary["verdict"]["k7_inside_spread"] is False
    assert summary["verdict"]["defaults_explain_the_difference"] is False


def test_all_three_conditions_met_explains_the_difference():
    summary = summarise(make_runs())
    assert summary["stages"]["K7"]["inside_spread"] == {
        "100": True,
        "150": True,
        "200": True,
    }
    assert summary["verdict"] == {
        "gap_exceeds_yardstick": True,
        "k7_inside_spread": True,
        "kc_within_yardstick_for_every_seed": True,
        "defaults_explain_the_difference": True,
    }


def test_training_loss_gap_between_kc_and_t_is_the_largest_over_steps():
    runs = make_runs()
    runs["KC"][1]["train_loss"][3] += 0.004
    runs["KC"][1]["train_loss"][7] -= 0.001
    gaps = summarise(runs)["kc_train_loss_max_difference_by_seed"]
    assert gaps == pytest.approx([0.0, 0.004, 0.0])


def test_kc_further_than_the_yardstick_for_one_seed_fails():
    runs = make_runs()
    runs["KC"][2]["val_loss"][-1] = FINAL["T"][2] + 0.15
    summary = summarise(runs)
    assert summary["kc_minus_torch_by_seed"][2] == pytest.approx(0.15)
    assert summary["verdict"]["kc_within_yardstick_for_every_seed"] is False
    assert summary["verdict"]["defaults_explain_the_difference"] is False


def test_a_gap_below_the_yardstick_means_nothing_to_explain():
    runs = make_runs()
    for seed in range(3):
        runs["K0"][seed]["val_loss"][-1] = FINAL["T"][seed] + 0.05
    assert summarise(runs)["verdict"]["gap_exceeds_yardstick"] is False


def test_digests_are_compared_across_every_stage_of_a_seed():
    summary = summarise(make_runs(wrong_digest=("K3", 1)))
    assert summary["batch_digests_equal_by_seed"] == {"0": True, "1": False, "2": True}
    assert all(summarise(make_runs())["batch_digests_equal_by_seed"].values())
