# Copyright (c) 2023-2026 Midea.
# SPDX-License-Identifier: Apache-2.0

"""Host-side checks and kernel dispatch shared by validation and C generation.

These checks reject known unsupported combinations; they are not a claim that
all options of every listed TFLite operator have been numerically validated.
"""

import numpy as np
import tflite
from converter.utils.tflite_model import builtin_operator_name

RUNTIME_FUNCTIONS = frozenset(
    {
        "aidget_add",
        "aidget_add_q",
        "aidget_arg_max",
        "aidget_atan2",
        "aidget_average_pool_2d",
        "aidget_average_pool_2d_q",
        "aidget_average_pool_2d_q_u",
        "aidget_batch_matmul",
        "aidget_concatenation",
        "aidget_concatenation_q",
        "aidget_conv_2d",
        "aidget_conv_2d_q",
        "aidget_conv_2d_q_u",
        "aidget_cos",
        "aidget_depthwise_conv_2d",
        "aidget_depthwise_conv_2d_q",
        "aidget_depthwise_conv_2d_q_u",
        "aidget_dequantize",
        "aidget_div",
        "aidget_elu",
        "aidget_fully_connected",
        "aidget_fully_connected_q",
        "aidget_gather",
        "aidget_gelu",
        "aidget_prelu",
        "aidget_leaky_relu",
        "aidget_log",
        "aidget_log_softmax",
        "aidget_logistic",
        "aidget_logistic_q",
        "aidget_max_pool_2d",
        "aidget_maximum",
        "aidget_mean",
        "aidget_mean_spatial",
        "aidget_neg",
        "aidget_resize_bilinear",
        "aidget_hard_swish",
        "aidget_mean_q",
        "aidget_minimum",
        "aidget_mul",
        "aidget_mul_q",
        "aidget_pack",
        "aidget_pack_q",
        "aidget_pad",
        "aidget_pad_q",
        "aidget_pow",
        "aidget_quantize",
        "aidget_relu",
        "aidget_relu_q",
        "aidget_requantize",
        "aidget_reshape",
        "aidget_reshape_q",
        "aidget_reshape_q_u",
        "aidget_rsqrt",
        "aidget_sin",
        "aidget_slice",
        "aidget_slice_q",
        "aidget_softmax",
        "aidget_softmax_q",
        "aidget_softmax_q_u",
        "aidget_split",
        "aidget_split_q",
        "aidget_split_v",
        "aidget_split_v_q",
        "aidget_sqrt",
        "aidget_squared_difference",
        "aidget_strided_slice",
        "aidget_strided_slice_q",
        "aidget_sub",
        "aidget_sub_q",
        "aidget_sum",
        "aidget_tanh",
        "aidget_transpose",
        "aidget_transpose_conv",
        "aidget_transpose_q",
        "aidget_unpack",
    }
)


def runtime_function(model, graph, op):
    name = builtin_operator_name(model, op)
    if op.OutputsLength() < 1:
        raise ValueError(f"{name}: operators without outputs are unsupported")
    dtype = graph.Tensors(op.Outputs(0)).Type()
    if name == "CONV_2D":
        inp = graph.Tensors(op.Inputs(0))
        weights = graph.Tensors(op.Inputs(1))
        if inp.Shape(3) != weights.Shape(3):
            raise ValueError("Grouped CONV_2D is not implemented by the selected runtime kernels")
    if name == "ARG_MAX":
        raise ValueError(
            "ARG_MAX runtime does not yet implement TFLite axis/integer-output semantics"
        )
    if (
        name == "DEQUANTIZE"
        and graph.Tensors(op.Inputs(0)).Type() != tflite.TensorType.INT8
    ):
        raise ValueError("DEQUANTIZE: only INT8 input is implemented")
    if name == "SOFTMAX" and graph.Tensors(op.Inputs(0)).Type() != dtype:
        raise ValueError("SOFTMAX requires matching input/output types")
    if dtype == tflite.TensorType.INT32 and name != "ARG_MAX":
        raise ValueError(f"{name}: INT32 computation is unsupported")
    suffix = {
        tflite.TensorType.FLOAT32: "",
        tflite.TensorType.INT8: "_q",
        tflite.TensorType.UINT8: "_q_u",
        tflite.TensorType.INT32: "",
    }.get(dtype)
    if suffix is None:
        raise ValueError(f"{name}: unsupported output type {dtype}")
    if name == "QUANTIZE":
        input_type = graph.Tensors(op.Inputs(0)).Type()
        # Existing quantize/requantize kernels interpret buffers as signed INT8.
        if dtype != tflite.TensorType.INT8 or input_type not in (
            tflite.TensorType.FLOAT32,
            tflite.TensorType.INT8,
        ):
            raise ValueError(
                "QUANTIZE: only FLOAT32->INT8 and INT8->INT8 are supported"
            )
        return (
            "aidget_quantize"
            if input_type == tflite.TensorType.FLOAT32
            else "aidget_requantize"
        )
    if name == "MEAN" and dtype == tflite.TensorType.FLOAT32:
        tensor = graph.Tensors(op.Inputs(0))
        axes_tensor = graph.Tensors(op.Inputs(1))
        axes = np.frombuffer(model.Buffers(axes_tensor.Buffer()).DataAsNumpy(), dtype=np.int32)
        if tensor.ShapeLength() == 4 and sorted(set(int(v) % 4 for v in axes)) == [1, 2]:
            return "aidget_mean_spatial"
    function = "aidget_" + name.lower() + suffix
    if function not in RUNTIME_FUNCTIONS:
        raise ValueError(f"{name}: no runtime kernel {function}")
    return function


def validate_graph(model, *, neon=False):
    graph = model.Subgraphs(0)
    for i in range(graph.TensorsLength()):
        tensor = graph.Tensors(i)
        if tensor.IsVariable():
            raise ValueError(
                f"Tensor #{i}: variable tensors require an explicit state implementation"
            )
        if tensor.ShapeLength() > 4 or any(
            tensor.Shape(j) <= 0 for j in range(tensor.ShapeLength())
        ):
            raise ValueError(
                f"Tensor #{i}: only static tensors of rank <= 4 are supported"
            )
        if any(
            tensor.ShapeSignature(j) < 0 for j in range(tensor.ShapeSignatureLength())
        ):
            raise ValueError(f"Tensor #{i}: dynamic shape signatures are unsupported")
    for i in range(graph.OperatorsLength()):
        op = graph.Operators(i)
        name = builtin_operator_name(model, op)
        for j in range(op.InputsLength()):
            if op.Inputs(j) < -1 or op.Inputs(j) >= graph.TensorsLength():
                raise ValueError(f"Operator #{i}: invalid input tensor index")
        for j in range(op.OutputsLength()):
            if op.Outputs(j) < 0 or op.Outputs(j) >= graph.TensorsLength():
                raise ValueError(f"Operator #{i}: invalid output tensor index")
        try:
            runtime_function(model, graph, op)
            capacity = {"PACK": 64, "CONCATENATION": 8}.get(name)
            if capacity is not None and op.InputsLength() > capacity:
                raise ValueError(
                    f"{name}: input count exceeds runtime capacity {capacity}"
                )
            if name == "UNPACK" and op.OutputsLength() > 64:
                raise ValueError("UNPACK: output count exceeds runtime capacity 64")
            if neon and name == "TRANSPOSE_CONV":
                raise ValueError("NEON transpose convolution is not implemented")
            if name == "LEAKY_RELU":
                options = tflite.LeakyReluOptions()
                options.Init(op.BuiltinOptions().Bytes, op.BuiltinOptions().Pos)
                # Exact float32 representation of the kernel's fixed 0.1f.
                if options.Alpha() != 0.10000000149011612:
                    raise ValueError("LEAKY_RELU: only alpha=0.1 is implemented")
            if name == "SOFTMAX":
                options = tflite.SoftmaxOptions()
                options.Init(op.BuiltinOptions().Bytes, op.BuiltinOptions().Pos)
                if options.Beta() != 1.0:
                    raise ValueError("SOFTMAX: beta other than 1 is unsupported")
            if name in ("AVERAGE_POOL_2D", "MAX_POOL_2D"):
                inp, out = graph.Tensors(op.Inputs(0)), graph.Tensors(op.Outputs(0))
                options = tflite.Pool2DOptions()
                options.Init(op.BuiltinOptions().Bytes, op.BuiltinOptions().Pos)
                if (
                    inp.ShapeLength() != 4
                    or out.ShapeLength() != 4
                    or inp.Type() != out.Type()
                ):
                    raise ValueError(
                        "Pooling requires matching NHWC input/output types"
                    )
                if options.FusedActivationFunction() not in (0, 1, 2, 3):
                    raise ValueError("Pooling activation is unsupported")
                if options.Padding() not in (tflite.Padding.SAME, tflite.Padding.VALID):
                    raise ValueError("Unknown pooling padding")
                if inp.Shape(0) != out.Shape(0) or inp.Shape(3) != out.Shape(3):
                    raise ValueError("Pooling batch/channel mismatch")
                for axis, stride, kernel in (
                    (1, options.StrideH(), options.FilterHeight()),
                    (2, options.StrideW(), options.FilterWidth()),
                ):
                    if stride <= 0 or kernel <= 0:
                        raise ValueError("Pooling stride and filter must be positive")
                    expected = (
                        (inp.Shape(axis) + stride - 1) // stride
                        if options.Padding() == tflite.Padding.SAME
                        else (inp.Shape(axis) - kernel) // stride + 1
                    )
                    if expected != out.Shape(axis):
                        raise ValueError(
                            "Pooling output shape does not match padding/filter/stride"
                        )
                if inp.Type() in (tflite.TensorType.INT8, tflite.TensorType.UINT8):
                    iq, oq = inp.Quantization(), out.Quantization()
                    if (
                        iq is None
                        or oq is None
                        or iq.ScaleLength() != 1
                        or oq.ScaleLength() != 1
                        or iq.ZeroPointLength() != 1
                        or oq.ZeroPointLength() != 1
                        or iq.Scale(0) <= 0
                        or iq.Scale(0) != oq.Scale(0)
                        or iq.ZeroPoint(0) != oq.ZeroPoint(0)
                    ):
                        raise ValueError(
                            "Quantized pooling requires equal positive input/output scales and zero points"
                        )
        except ValueError as error:
            raise ValueError(f"Operator #{i} {name}: {error}") from error
