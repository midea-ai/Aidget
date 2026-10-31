# Copyright (c) 2023-2026 Midea.
# SPDX-License-Identifier: Apache-2.0

"""Reference inference and numerical comparison, independent of pytest."""

import numpy as np


def input_values(shape, dtype, mode):
    if any(dimension <= 0 for dimension in shape):
        raise ValueError(f"Expected a fixed positive input shape, got {shape}")
    if mode == "ones":
        return np.ones(shape, dtype=dtype)
    if mode != "linear":
        raise ValueError(f"Unknown input mode: {mode}")
    size = int(np.prod(shape))
    if np.issubdtype(dtype, np.floating):
        return (np.arange(1, size + 1) * 0.0001).astype(dtype).reshape(shape)
    if dtype in (np.int8, np.uint8):
        return np.ones(shape, dtype=dtype)
    return np.arange(size, dtype=dtype).reshape(shape)


def perform_inference(tflite_path, tensors, input_mode="ones"):
    # TensorFlow is only needed when actually performing reference inference.
    import tensorflow as tf

    preserve = any(not tensor["is_output"] for tensor in tensors)
    interpreter = tf.lite.Interpreter(
        model_path=str(tflite_path),
        experimental_preserve_all_tensors=preserve,
    )
    interpreter.allocate_tensors()
    for detail in interpreter.get_input_details():
        interpreter.set_tensor(
            detail["index"],
            input_values(detail["shape"], detail["dtype"], input_mode),
        )
    interpreter.invoke()
    output_indices = {detail["index"] for detail in interpreter.get_output_details()}
    values = []
    for tensor in tensors:
        index = tensor["index"]
        if tensor["is_output"] and index not in output_indices:
            raise ValueError(f"Tensor {index} is not a model output")
        # Preserve the requested output index, including models with multiple outputs.
        values.append(interpreter.get_tensor(index).reshape(-1))
    return values


def max_difference(actual, expected):
    actual = np.asarray(actual).reshape(-1).astype(np.float64)
    expected = np.asarray(expected).reshape(-1).astype(np.float64)
    if actual.size != expected.size or actual.size == 0:
        raise ValueError(
            f"Tensor lengths differ or are empty: {actual.size} vs {expected.size}"
        )
    if not np.all(np.isfinite(actual)) or not np.all(np.isfinite(expected)):
        raise ValueError("Tensor comparison contains NaN or infinity")
    return float(np.max(np.abs(actual - expected)))
