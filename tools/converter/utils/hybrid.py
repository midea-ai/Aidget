# Copyright (c) 2023-2026 Midea.
# SPDX-License-Identifier: Apache-2.0

"""Offline hybrid Conv2D weight expansion; no deployment-time conversion."""

import numpy as np


def expand_conv_weights(weights, tensor):
    """Dequantize OHWI INT8 weights using per-tensor or output-channel scales."""
    shape = tuple(int(v) for v in tensor.ShapeAsNumpy())
    quant = tensor.Quantization()
    if quant is None or len(shape) != 4:
        raise ValueError("Hybrid Conv2D expansion requires quantized OHWI weights")
    scales = np.asarray(quant.ScaleAsNumpy(), dtype=np.float32).reshape(-1)
    zeros = np.asarray(quant.ZeroPointAsNumpy(), dtype=np.float32).reshape(-1)
    if (
        quant.ScaleLength() == 0
        or quant.ZeroPointLength() == 0
        or scales.size not in (1, shape[0])
        or zeros.size not in (1, scales.size)
        or (scales.size > 1 and quant.QuantizedDimension() != 0)
        or not np.all(np.isfinite(scales) & (scales > 0))
    ):
        raise ValueError("Invalid hybrid Conv2D weight quantization")
    values = weights.reshape(shape).astype(np.float32)
    return ((values - zeros.reshape(-1, 1, 1, 1)) * scales.reshape(-1, 1, 1, 1)).ravel()
