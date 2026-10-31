# Copyright (c) 2023-2026 Midea.
# SPDX-License-Identifier: Apache-2.0

"""Input reuse and preservation through generated C and LiteRT execution."""

import json
import shutil
import subprocess
from pathlib import Path

import flatbuffers
import numpy as np
import pytest
import tflite

from converter.pipeline import ConversionOptions, convert_model

ROOT = Path(__file__).resolve().parents[2]


def reshape_relu_chain(reshape_only=False):
    b = flatbuffers.Builder(1024)

    def vector(values, offsets=False):
        b.StartVector(4, len(values), 4)
        for value in reversed(values):
            if offsets:
                b.PrependUOffsetTRelative(value)
            else:
                b.PrependInt32(value)
        return b.EndVector()

    tensors = []
    for _ in range(3 if reshape_only else 6):
        shape = vector([1, 1, 1, 4])
        tflite.TensorStart(b)
        tflite.TensorAddShape(b, shape)
        tflite.TensorAddType(b, tflite.TensorType.FLOAT32)
        tensors.append(tflite.TensorEnd(b))
    ops = []
    for i in range(2 if reshape_only else 5):
        inputs, outputs = vector([i]), vector([i + 1])
        if i < 2:
            shape = vector([1, 1, 1, 4])
            tflite.ReshapeOptionsStart(b)
            tflite.ReshapeOptionsAddNewShape(b, shape)
            options = tflite.ReshapeOptionsEnd(b)
        tflite.OperatorStart(b)
        if i < 2:
            tflite.OperatorAddBuiltinOptionsType(
                b, tflite.BuiltinOptions.ReshapeOptions
            )
            tflite.OperatorAddBuiltinOptions(b, options)
        tflite.OperatorAddOpcodeIndex(b, 0 if i < 2 else 1)
        tflite.OperatorAddInputs(b, inputs)
        tflite.OperatorAddOutputs(b, outputs)
        ops.append(tflite.OperatorEnd(b))
    tensors, ops = vector(tensors, True), vector(ops, True)
    inputs, outputs = vector([0]), vector([2 if reshape_only else 5])
    tflite.SubGraphStart(b)
    tflite.SubGraphAddTensors(b, tensors)
    tflite.SubGraphAddOperators(b, ops)
    tflite.SubGraphAddInputs(b, inputs)
    tflite.SubGraphAddOutputs(b, outputs)
    graphs = vector([tflite.SubGraphEnd(b)], True)
    codes = []
    for code in (tflite.BuiltinOperator.RESHAPE, tflite.BuiltinOperator.RELU):
        tflite.OperatorCodeStart(b)
        tflite.OperatorCodeAddBuiltinCode(b, code)
        tflite.OperatorCodeAddDeprecatedBuiltinCode(b, code)
        codes.append(tflite.OperatorCodeEnd(b))
    codes = vector(codes, True)
    tflite.BufferStart(b)
    buffers = vector([tflite.BufferEnd(b)], True)
    tflite.ModelStart(b)
    tflite.ModelAddVersion(b, 3)
    tflite.ModelAddSubgraphs(b, graphs)
    tflite.ModelAddOperatorCodes(b, codes)
    tflite.ModelAddBuffers(b, buffers)
    b.Finish(tflite.ModelEnd(b), file_identifier=b"TFL3")
    return bytes(b.Output())


@pytest.mark.skipif(not shutil.which("cc"), reason="Native compiler required")
@pytest.mark.parametrize("preserve", [False, True])
def test_input_contract(tmp_path, preserve):
    litert = pytest.importorskip("ai_edge_litert.interpreter")
    source = tmp_path / "chain.tflite"
    source.write_bytes(reshape_relu_chain())
    result = convert_model(
        ConversionOptions(
            source,
            "chain",
            tmp_path / "generated",
            "greedy_llf",
            preserve_inputs=preserve,
        )
    )
    assert result.tensor_memory_pool_size == (48 if preserve else 32)
    report = json.loads(result.paths.resource_report.read_text())
    assert report["input_lifetime"] == ("inference" if preserve else "last_use")
    harness = tmp_path / "test.c"
    harness.write_text(f"""
#include <assert.h>
#include <stdio.h>
#include <string.h>
#include "chain.h"
_Alignas(16) unsigned char arena[{result.tensor_memory_pool_size + 32}];
int main(void) {{
    memset(arena, 0xa5, sizeof(arena));
    aidget_memory_pool_t memory = {{arena + 16, NULL}};
    chain_address_initialize(memory);
    float *input = get_chain_input(memory, 0);
    for (int run = 0; run < 3; ++run) {{
        for (int i = 0; i < 4; ++i) input[i] = i - run - 1;
        assert(chain_model_run() == 0);
        if ({int(preserve)})
            for (int i = 0; i < 4; ++i) assert(input[i] == i - run - 1);
        fwrite(get_chain_output(memory, 0), sizeof(float), 4, stdout);
        for (int i = 0; i < 16; ++i)
            assert(arena[i] == 0xa5 && arena[sizeof(arena)-1-i] == 0xa5);
    }}
}}
""")
    exe = tmp_path / "test"
    subprocess.run(
        [
            "cc",
            "-std=c11",
            "-O3",
            "-Iruntime/include",
            f"-I{result.paths.output_dir}",
            str(harness),
            "runtime/src/operators/relu.c",
            "runtime/src/operators/reshape.c",
            "runtime/src/aidget_utils.c",
            "-lm",
            "-o",
            str(exe),
        ],
        cwd=ROOT,
        check=True,
    )
    actual = np.frombuffer(subprocess.check_output([str(exe)]), dtype=np.float32)
    reference = litert.Interpreter(
        model_path=str(source),
        experimental_op_resolver_type=litert.OpResolverType.BUILTIN_REF,
    )
    reference.allocate_tensors()
    expected = []
    for run in range(3):
        reference.set_tensor(
            reference.get_input_details()[0]["index"],
            (np.arange(4, dtype=np.float32) - run - 1).reshape(1, 1, 1, 4),
        )
        reference.invoke()
        expected.extend(
            reference.get_tensor(reference.get_output_details()[0]["index"]).ravel()
        )
    np.testing.assert_array_equal(actual, expected)
