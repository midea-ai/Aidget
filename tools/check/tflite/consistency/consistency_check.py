# Copyright (c) 2023-2026 Midea.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in comparison with TensorFlow Lite; see README.md for preparation."""

import numpy as np
from check.tflite.consistency.results import load_result
from check.tflite.consistency.validation import max_difference, perform_inference


def test_inference_and_validation(request):
    reference = request.config.getoption("--reference")
    mode = request.config.getoption("--input-mode")
    cases = load_result(reference)
    assert cases, f"No cases found in {reference}"
    for case in cases:
        tensors = case["tensors"]
        assert tensors, f"No tensors found for {case['tflite_model']}"
        outputs = perform_inference(case["tflite_model"], tensors, mode)
        for tensor, actual in zip(tensors, outputs):
            difference = max_difference(actual, tensor["values"])
            quantized = actual.dtype in (np.int8, np.uint8)
            tolerance = 1 if quantized else 1e-4
            assert difference <= tolerance, (
                f"{case['tflite_model']} tensor[{tensor['index']}]: "
                f"max difference {difference}, tolerance {tolerance}"
            )
