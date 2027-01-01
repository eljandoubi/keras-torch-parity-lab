import time

import numpy as np
import pytest

from keras_torch_parity.serving import (
    TOLERANCE,
    export_model,
    reload_in_fresh_process,
    time_interleaved,
)
from keras_torch_parity.tf_model import TfDecoder


def test_export_reloads_in_a_fresh_process_and_matches(tiny_spec, make_batch, tmp_path):
    model = TfDecoder(tiny_spec, "scratch")
    inputs = make_batch(tiny_spec, rows=5)[:, :-1]
    reference = model(inputs.astype(np.int32)).numpy()
    export_model(model, tmp_path / "saved")
    result = reload_in_fresh_process(tmp_path / "saved", inputs, reference)
    assert result["max_abs_difference"] <= TOLERANCE
    assert result["output_shape"] == list(reference.shape)
    assert [p.name for p in tmp_path.iterdir()] == ["saved"]


def test_a_wrong_reference_is_reported_not_hidden(tiny_spec, make_batch, tmp_path):
    model = TfDecoder(tiny_spec, "scratch")
    inputs = make_batch(tiny_spec, rows=3)[:, :-1]
    reference = model(inputs.astype(np.int32)).numpy() + 0.5
    export_model(model, tmp_path / "saved")
    result = reload_in_fresh_process(tmp_path / "saved", inputs, reference)
    assert result["max_abs_difference"] == pytest.approx(0.5, abs=1e-4)


def test_a_missing_model_raises(tmp_path):
    with pytest.raises(RuntimeError):
        reload_in_fresh_process(
            tmp_path / "nothing", np.zeros((1, 2)), np.zeros((1, 2))
        )


def test_a_reload_that_outlives_its_timeout_raises(tmp_path):
    # The new interpreter needs far more than 10 ms to import TensorFlow.
    with pytest.raises(RuntimeError, match="did not finish"):
        reload_in_fresh_process(
            tmp_path / "nothing", np.zeros((1, 2)), np.zeros((1, 2)), timeout=0.01
        )


def test_interleaved_timing_keeps_order_of_cost_and_counts():
    calls = {"fast": lambda: None, "slow": lambda: time.sleep(0.01)}
    timings = time_interleaved(calls, repeats=5)
    assert timings["slow"]["median_ms"] >= 10.0
    assert timings["fast"]["median_ms"] < timings["slow"]["median_ms"]
    assert timings["slow"]["repeats"] == 5
    assert timings["fast"]["min_ms"] <= timings["fast"]["median_ms"]
