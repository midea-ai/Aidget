# Copyright (c) 2023-2026 Midea.
# SPDX-License-Identifier: Apache-2.0

"""Small deterministic INT8 fixtures built locally, without pretrained weights."""

import flatbuffers
import numpy as np
import tflite


def convolution_model(operator="CONV_2D", per_channel=True):
    depthwise = operator == "DEPTHWISE_CONV_2D"
    if operator not in ("CONV_2D", "DEPTHWISE_CONV_2D"):
        raise ValueError(operator)
    channels, outputs = 2, 2 if depthwise else 3
    weight_shape = [1, 3, 3, outputs] if depthwise else [outputs, 3, 3, channels]
    weights = (np.arange(np.prod(weight_shape)) % 15 - 7).astype(np.int8)
    scales = np.linspace(0.01, 0.03, outputs if per_channel else 1)
    b = flatbuffers.Builder(1024)

    def vector(values, method="PrependInt32", size=4):
        b.StartVector(size, len(values), size)
        for value in reversed(values):
            getattr(b, method)(value)
        return b.EndVector()

    def offsets(values):
        return vector(values, "PrependUOffsetTRelative")

    buffers = []
    for data in (b"", weights.tobytes(), np.arange(outputs, dtype=np.int32).tobytes()):
        content = b.CreateByteVector(data)
        tflite.BufferStart(b)
        tflite.BufferAddData(b, content)
        buffers.append(tflite.BufferEnd(b))

    tensors = []
    for shape, dtype, buffer, scale, zero, axis in (
        ([1, 5, 5, channels], tflite.TensorType.INT8, 0, [0.125], [-3], 0),
        (weight_shape, tflite.TensorType.INT8, 1, scales, [0] * len(scales), 3 if depthwise else 0),
        ([1, 5, 5, outputs], tflite.TensorType.INT8, 0, [0.25], [5], 0),
        ([outputs], tflite.TensorType.INT32, 2, scales * 0.125, [0] * len(scales), 0),
    ):
        scale_vector = vector(scale, "PrependFloat32")
        zero_vector = vector(zero, "PrependInt64", 8)
        tflite.QuantizationParametersStart(b)
        tflite.QuantizationParametersAddScale(b, scale_vector)
        tflite.QuantizationParametersAddZeroPoint(b, zero_vector)
        tflite.QuantizationParametersAddQuantizedDimension(b, axis)
        quant = tflite.QuantizationParametersEnd(b)
        dims = vector(shape)
        tflite.TensorStart(b)
        tflite.TensorAddShape(b, dims)
        tflite.TensorAddType(b, dtype)
        tflite.TensorAddBuffer(b, buffer)
        tflite.TensorAddQuantization(b, quant)
        tensors.append(tflite.TensorEnd(b))

    prefix = "DepthwiseConv2DOptions" if depthwise else "Conv2DOptions"
    getattr(tflite, prefix + "Start")(b)
    for field, value in (
        ("Padding", tflite.Padding.SAME), ("StrideH", 1), ("StrideW", 1),
        ("DilationHFactor", 1), ("DilationWFactor", 1),
        ("FusedActivationFunction", tflite.ActivationFunctionType.NONE),
    ):
        getattr(tflite, prefix + "Add" + field)(b, value)
    if depthwise:
        tflite.DepthwiseConv2DOptionsAddDepthMultiplier(b, 1)
    options = getattr(tflite, prefix + "End")(b)
    inputs, outputs = vector([0, 1, 3]), vector([2])
    tflite.OperatorStart(b)
    tflite.OperatorAddInputs(b, inputs)
    tflite.OperatorAddOutputs(b, outputs)
    tflite.OperatorAddBuiltinOptionsType(b, getattr(tflite.BuiltinOptions, prefix))
    tflite.OperatorAddBuiltinOptions(b, options)
    op = tflite.OperatorEnd(b)
    tensor_vector, ops = offsets(tensors), offsets([op])
    inputs, outputs = vector([0]), vector([2])
    tflite.SubGraphStart(b)
    tflite.SubGraphAddTensors(b, tensor_vector)
    tflite.SubGraphAddInputs(b, inputs)
    tflite.SubGraphAddOutputs(b, outputs)
    tflite.SubGraphAddOperators(b, ops)
    graph = tflite.SubGraphEnd(b)
    tflite.OperatorCodeStart(b)
    tflite.OperatorCodeAddBuiltinCode(b, getattr(tflite.BuiltinOperator, operator))
    tflite.OperatorCodeAddDeprecatedBuiltinCode(b, getattr(tflite.BuiltinOperator, operator))
    tflite.OperatorCodeAddVersion(b, 3)
    code = tflite.OperatorCodeEnd(b)
    graphs, codes, buffer_vector = offsets([graph]), offsets([code]), offsets(buffers)
    tflite.ModelStart(b)
    tflite.ModelAddVersion(b, 3)
    tflite.ModelAddSubgraphs(b, graphs)
    tflite.ModelAddOperatorCodes(b, codes)
    tflite.ModelAddBuffers(b, buffer_vector)
    model = tflite.ModelEnd(b)
    b.Finish(model, file_identifier=b"TFL3")
    return bytes(b.Output())
