# Copyright (c) 2023-2026 Midea.
# SPDX-License-Identifier: Apache-2.0

"""Tensor storage helpers used while serializing generated model data."""

import numpy as np
import tflite

# One source of truth for supported storage types (C spelling, bytes).
TENSOR_TYPES = {
    tflite.TensorType.FLOAT32: ("float", 4),
    tflite.TensorType.INT8: ("int8_t", 1),
    tflite.TensorType.UINT8: ("uint8_t", 1),
    tflite.TensorType.INT16: ("int16_t", 2),
    tflite.TensorType.INT32: ("int32_t", 4),
    tflite.TensorType.INT64: ("int64_t", 8),
}


def tensor_storage(tensor_type: int) -> tuple[str, int]:
    try:
        return TENSOR_TYPES[tensor_type]
    except KeyError as error:
        raise ValueError(f"Unsupported tensor storage type: {tensor_type}") from error


def tensor_element_size(tensor_type: int) -> int:
    return tensor_storage(tensor_type)[1]


def tensor_c_type(tensor_type: int) -> str:
    return tensor_storage(tensor_type)[0]


def collect_empty_tensor_sizes(model, subgraph) -> dict[int, int]:
    """Find operator inputs that need a zero-filled constant allocation."""
    # Runtime values live in the activation arena, never in the parameter blob.
    runtime_ids = {subgraph.Inputs(i) for i in range(subgraph.InputsLength())}
    for i in range(subgraph.OperatorsLength()):
        op = subgraph.Operators(i)
        runtime_ids.update(op.Outputs(j) for j in range(op.OutputsLength()))
    empty_sizes = {}
    for operator_index in range(subgraph.OperatorsLength()):
        operator = subgraph.Operators(operator_index)
        for input_index in range(operator.InputsLength()):
            tensor_index = operator.Inputs(input_index)
            if tensor_index < 0 or tensor_index in empty_sizes or tensor_index in runtime_ids:
                continue

            tensor = subgraph.Tensors(tensor_index)
            if not _is_buffer_empty(model, tensor):
                continue

            size = int(np.prod(tensor.ShapeAsNumpy())) * tensor_element_size(
                tensor.Type()
            )
            if size > 0:
                empty_sizes[tensor_index] = size
    return empty_sizes


def append_zero_filled_tensors(
    params_path: str,
    tensor_sizes: dict[int, int],
    alignment: int = 16,
) -> tuple[dict[int, int], int]:
    """Append aligned zero data and return its offsets and total byte count."""
    offsets = {}
    total_size = 0
    with open(params_path, "a") as params_file:
        for tensor_index in sorted(tensor_sizes):
            size = tensor_sizes[tensor_index]
            offsets[tensor_index] = total_size
            for _ in range(size):
                params_file.write("0, ")
            total_size += size

            padding = (alignment - total_size % alignment) % alignment
            for _ in range(padding):
                params_file.write("0, ")
            total_size += padding
    return offsets, total_size


def _is_buffer_empty(model, tensor) -> bool:
    buffer_index = tensor.Buffer()
    if buffer_index == 0:
        return True

    buffer = model.Buffers(buffer_index)
    if buffer is None:
        return True

    data = buffer.DataAsNumpy()
    return data is None or (hasattr(data, "size") and data.size == 0)
