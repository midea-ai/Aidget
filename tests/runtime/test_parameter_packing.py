# Copyright (c) 2023-2026 Midea.
# SPDX-License-Identifier: Apache-2.0

"""Byte layout consumed by the existing blocked kernels must remain stable."""

from io import StringIO

import numpy as np
import pytest

from converter.utils.operator_codegen_support import OperatorCodegenSupport


def parameter_bytes(text):
    data = "".join(line for line in text.splitlines() if not line.startswith("//"))
    return bytes(int(value) for value in data.split(",") if value.strip())


@pytest.mark.parametrize("quantized", [False, True])
@pytest.mark.parametrize("channels", [1, 8, 9, 17])
def test_eight_channel_blocks(quantized, channels):
    support = OperatorCodegenSupport("sample")
    support.params_offset = 16
    fp = StringIO()
    padded = ((channels + 7) // 8) * 8
    bias_dtype = np.int32 if quantized else np.float32
    weight_dtype = np.int8 if quantized else np.float32
    biases = np.arange(channels, dtype=bias_dtype) - 3
    weights = np.arange(padded * 3).astype(weight_dtype)
    if quantized:
        address = support.process_weights_xnn_qc8w(
            "layer", biases, weights, 0.125, channels, 3, fp
        )
    else:
        address = support.process_weights_xnn_f32(
            "layer", biases, weights, channels, 3, fp
        )
    data = parameter_bytes(fp.getvalue())
    assert address == "&sample_params[16]"
    assert support.params_offset == 16 + len(data)
    block_bytes = 32 + 24 * np.dtype(weight_dtype).itemsize + (32 if quantized else 0)
    assert len(data) == padded // 8 * block_bytes
    for block, channel in enumerate(range(0, padded, 8)):
        offset = block * block_bytes
        decoded_biases = np.frombuffer(data, dtype=bias_dtype, count=8, offset=offset)
        valid = min(8, channels - channel)
        np.testing.assert_array_equal(
            decoded_biases[:valid], biases[channel : channel + valid]
        )
        assert not decoded_biases[valid:].any()
        decoded_weights = np.frombuffer(
            data, dtype=weight_dtype, count=24, offset=offset + 32
        )
        np.testing.assert_array_equal(
            decoded_weights, weights[channel * 3 : (channel + 8) * 3]
        )
        if quantized:
            scales = np.frombuffer(data, dtype=np.float32, count=8, offset=offset + 56)
            np.testing.assert_array_equal(scales, np.full(8, 0.125))
