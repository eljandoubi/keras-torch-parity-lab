"""Fresh-process check: reload_check.py SAVED_MODEL INPUTS.npy REFERENCE.npy."""

import json
import sys

import numpy as np
import tensorflow as tf


def main(saved_model: str, inputs_path: str, reference_path: str) -> None:
    loaded = tf.saved_model.load(saved_model)
    inputs = np.load(inputs_path)
    outputs = loaded.serve(tf.constant(inputs, tf.int32)).numpy()
    reference = np.load(reference_path)
    print(
        json.dumps(
            {
                "max_abs_difference": float(np.abs(outputs - reference).max()),
                "output_shape": list(outputs.shape),
                "tensorflow": tf.__version__,
            }
        )
    )


if __name__ == "__main__":
    main(*sys.argv[1:4])
