# Copyright (c) 2023-2026 Midea.
# SPDX-License-Identifier: Apache-2.0

"""Create a deterministic y = x + [1, 2, 3, 4] TFLite smoke-test model.

No training framework or network access is needed. This is an integration
fixture, not a trained neural network or an accuracy benchmark.
"""

import argparse
import struct
from pathlib import Path

import flatbuffers
import tflite


def create_model(*, two_inputs=False, multiple_outputs=False):
    builder = flatbuffers.Builder(1024)

    def int_vector(values):
        builder.StartVector(4, len(values), 4)
        for value in reversed(values):
            builder.PrependInt32(value)
        return builder.EndVector()

    def offset_vector(values):
        builder.StartVector(4, len(values), 4)
        for value in reversed(values):
            builder.PrependUOffsetTRelative(value)
        return builder.EndVector()

    tflite.BufferStart(builder)
    empty = tflite.BufferEnd(builder)
    data = builder.CreateByteVector(struct.pack("<4f", 1, 2, 3, 4))
    tflite.BufferStart(builder)
    tflite.BufferAddData(builder, data)
    constant = tflite.BufferEnd(builder)
    buffers = offset_vector([empty, constant])

    tensors = []
    for name, buffer in (("input", 0), ("bias", 0 if two_inputs else 1), ("output", 0)):
        name_offset = builder.CreateString(name)
        shape = int_vector([1, 1, 1, 4])
        tflite.TensorStart(builder)
        tflite.TensorAddName(builder, name_offset)
        tflite.TensorAddShape(builder, shape)
        tflite.TensorAddType(builder, tflite.TensorType.FLOAT32)
        tflite.TensorAddBuffer(builder, buffer)
        tensors.append(tflite.TensorEnd(builder))
    tensors = offset_vector(tensors)

    tflite.AddOptionsStart(builder)
    tflite.AddOptionsAddFusedActivationFunction(
        builder, tflite.ActivationFunctionType.NONE
    )
    options = tflite.AddOptionsEnd(builder)
    inputs, outputs = int_vector([0, 1]), int_vector([2])
    tflite.OperatorStart(builder)
    tflite.OperatorAddInputs(builder, inputs)
    tflite.OperatorAddOutputs(builder, outputs)
    tflite.OperatorAddBuiltinOptionsType(builder, tflite.BuiltinOptions.AddOptions)
    tflite.OperatorAddBuiltinOptions(builder, options)
    operators = offset_vector([tflite.OperatorEnd(builder)])

    inputs = int_vector([0, 1] if two_inputs else [0])
    outputs = int_vector([0, 2] if multiple_outputs else [2])
    tflite.SubGraphStart(builder)
    tflite.SubGraphAddTensors(builder, tensors)
    tflite.SubGraphAddInputs(builder, inputs)
    tflite.SubGraphAddOutputs(builder, outputs)
    tflite.SubGraphAddOperators(builder, operators)
    subgraphs = offset_vector([tflite.SubGraphEnd(builder)])

    tflite.OperatorCodeStart(builder)
    tflite.OperatorCodeAddBuiltinCode(builder, tflite.BuiltinOperator.ADD)
    codes = offset_vector([tflite.OperatorCodeEnd(builder)])
    tflite.ModelStart(builder)
    tflite.ModelAddVersion(builder, 3)
    tflite.ModelAddSubgraphs(builder, subgraphs)
    tflite.ModelAddOperatorCodes(builder, codes)
    tflite.ModelAddBuffers(builder, buffers)
    builder.Finish(tflite.ModelEnd(builder), file_identifier=b"TFL3")
    return bytes(builder.Output())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(create_model())
    print(f"Created {args.output}; all-ones input should produce [2, 3, 4, 5].")


if __name__ == "__main__":
    main()
