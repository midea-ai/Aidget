# Copyright (c) 2023-2026 Midea.
# SPDX-License-Identifier: Apache-2.0

"""Per-operator workspace contract shared by lifetime planning and C emission."""

import math

import tflite

from converter.utils.tflite_model import builtin_operator_name

# Standard FP32 Conv2D lowers at most four output positions at a time.
CONV_TILE = 4


def scratch_sizes(
    model,
    neon=False,
    hybrid_fp32=False,
    cmsis_nn=False,
    esp_nn=False,
    conv_direct=False,
    esp_nn_native=False,
    workspace_overrides=None,
):
    graph = model.Subgraphs(0)
    result = {}
    for i in range(graph.OperatorsLength()):
        op = graph.Operators(i)
        name = builtin_operator_name(model, op)
        size = 0
        if name == "TRANSPOSE_CONV":
            x = graph.Tensors(op.Inputs(2)).ShapeAsNumpy()
            w = graph.Tensors(op.Inputs(1)).ShapeAsNumpy()
            size = int(x[1] * x[2] * w[0] * w[1] * w[2] * 4)
        elif name == "CONV_2D":
            inp, weight = graph.Tensors(op.Inputs(0)), graph.Tensors(op.Inputs(1))
            x, w = inp.ShapeAsNumpy(), weight.ShapeAsNumpy()
            y = graph.Tensors(op.Outputs(0)).ShapeAsNumpy()
            positions = int(y[1] * y[2])
            kernel = int(w[1] * w[2] * x[3])
            options = tflite.Conv2DOptions()
            table = op.BuiltinOptions()
            options.Init(table.Bytes, table.Pos)
            direct = w[1] == w[2] == 1 and options.StrideH() == options.StrideW() == 1
            hybrid = (
                inp.Type() == tflite.TensorType.FLOAT32
                and weight.Type() == tflite.TensorType.INT8
            )
            if hybrid and not hybrid_fp32:
                size = math.prod(x[1:]) + (0 if direct else kernel * positions)
            elif inp.Type() == tflite.TensorType.FLOAT32 and conv_direct:
                size = 0
            elif inp.Type() == tflite.TensorType.FLOAT32:
                size = (
                    kernel * positions * 4
                    if neon
                    else (0 if direct else kernel * min(CONV_TILE, positions) * 4)
                )
            elif neon:
                size = 0 if direct else kernel * positions
        if cmsis_nn and graph.Tensors(op.Inputs(0)).Type() == tflite.TensorType.INT8:
            if name in {"CONV_2D", "DEPTHWISE_CONV_2D"}:
                weight = graph.Tensors(op.Inputs(1))
                quant = weight.Quantization()
                # Match runtime fallback for per-tensor or asymmetric weights.
                if quant.ScaleLength() > 1 and all(
                    quant.ZeroPoint(j) == 0 for j in range(quant.ZeroPointLength())
                ):
                    x, w = (
                        graph.Tensors(op.Inputs(0)).ShapeAsNumpy(),
                        weight.ShapeAsNumpy(),
                    )
                    if name == "CONV_2D":
                        # GCC/Clang's direct 1x1 kernel does not need scratch.
                        size = (
                            0
                            if direct
                            and options.DilationHFactor()
                            == options.DilationWFactor()
                            == 1
                            else 4 * ((kernel + 3) // 4 * 4)
                        )
                    else:
                        opts = tflite.DepthwiseConv2DOptions()
                        table = op.BuiltinOptions()
                        opts.Init(table.Bytes, table.Pos)
                        if (
                            opts.DepthMultiplier() == 1
                            and x[0] == 1
                            and opts.DilationHFactor() == opts.DilationWFactor() == 1
                        ):
                            size = (
                                0 if w[1] == w[2] == 3 else 2 * int(x[3] * w[1] * w[2])
                            )
            elif name == "AVERAGE_POOL_2D":
                size = 4 * int(graph.Tensors(op.Outputs(0)).ShapeAsNumpy()[3])
        if (
            esp_nn
            and name == "CONV_2D"
            and graph.Tensors(op.Inputs(0)).Type() == tflite.TensorType.INT8
        ):
            # The adapter lowers up to four positions into its pooled workspace
            # and calls the unchanged ESP-NN fully-connected batch API.
            direct = (
                direct and options.DilationHFactor() == options.DilationWFactor() == 1
            )
            size = 0 if direct else kernel * min(CONV_TILE, positions)
        if size:
            result[i] = int(size)
    for index, size in (workspace_overrides or {}).items():
        if not isinstance(index, int) or not 0 <= index < graph.OperatorsLength():
            raise ValueError("Invalid workspace operator index")
        op = graph.Operators(index)
        if builtin_operator_name(model, op) not in {"CONV_2D", "DEPTHWISE_CONV_2D"}:
            raise ValueError("Workspace override requires a convolution operator")
        if not isinstance(size, int) or size < 0:
            raise ValueError("Workspace size must be a nonnegative integer")
        if size:
            result[index] = max(result.get(index, 0), size)
    if esp_nn_native:
        for index in range(graph.OperatorsLength()):
            op = graph.Operators(index)
            if (
                builtin_operator_name(model, op) in {"CONV_2D", "DEPTHWISE_CONV_2D"}
                and graph.Tensors(op.Inputs(0)).Type() == tflite.TensorType.INT8
                and index not in (workspace_overrides or {})
            ):
                raise ValueError(
                    "Native ESP-NN convolution requires an official workspace query for every INT8 convolution"
                )
    return result
