# Copyright (c) 2023-2026 Midea.
# SPDX-License-Identifier: Apache-2.0

"""Exercise pooled/external workspace through real conversion and native execution."""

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


def convolution_model(
    hybrid=False, expanded=False, per_channel=False, channels=2, outputs=3, activation=0
):
    b = flatbuffers.Builder(1024)

    def vector(values, method="PrependInt32", size=4):
        b.StartVector(size, len(values), size)
        for value in reversed(values):
            getattr(b, method)(value)
        return b.EndVector()

    weights = np.linspace(-0.25, 0.25, 9 * outputs * channels, dtype=np.float32)
    if hybrid or expanded:
        quantized = (np.arange(9 * outputs * channels, dtype=np.int8) - 27).reshape(
            outputs, 3, 3, channels
        )
        scales = np.array(
            np.linspace(0.01, 0.03, outputs) if per_channel else [0.01],
            dtype=np.float32,
        )
        weights = (
            quantized
            if hybrid
            else quantized.astype(np.float32) * scales.reshape(-1, 1, 1, 1)
        )
    data = b.CreateByteVector(weights.tobytes())
    tflite.BufferStart(b)
    tflite.BufferAddData(b, data)
    weight_buffer = tflite.BufferEnd(b)
    tflite.BufferStart(b)
    empty = tflite.BufferEnd(b)
    data = b.CreateByteVector(bytes(4 * outputs))
    tflite.BufferStart(b)
    tflite.BufferAddData(b, data)
    bias_buffer = tflite.BufferEnd(b)
    tensors = []
    for shape, buffer in [
        ([1, 5, 5, channels], 0),
        ([outputs, 3, 3, channels], 1),
        ([1, 5, 5, outputs], 0),
        ([outputs], 2),
    ]:
        quant = None
        if hybrid and buffer == 1:
            scale_vector = vector(scales, "PrependFloat32")
            zeros = vector([0] * len(scales), "PrependInt64", 8)
            tflite.QuantizationParametersStart(b)
            tflite.QuantizationParametersAddScale(b, scale_vector)
            tflite.QuantizationParametersAddZeroPoint(b, zeros)
            tflite.QuantizationParametersAddQuantizedDimension(b, 0)
            quant = tflite.QuantizationParametersEnd(b)
        dims = vector(shape)
        tflite.TensorStart(b)
        tflite.TensorAddShape(b, dims)
        tflite.TensorAddType(
            b,
            (
                tflite.TensorType.INT8
                if hybrid and buffer == 1
                else tflite.TensorType.FLOAT32
            ),
        )
        if quant is not None:
            tflite.TensorAddQuantization(b, quant)
        tflite.TensorAddBuffer(b, buffer)
        tensors.append(tflite.TensorEnd(b))
    tflite.Conv2DOptionsStart(b)
    tflite.Conv2DOptionsAddFusedActivationFunction(b, activation)
    tflite.Conv2DOptionsAddPadding(b, tflite.Padding.SAME)
    tflite.Conv2DOptionsAddStrideH(b, 1)
    tflite.Conv2DOptionsAddStrideW(b, 1)
    tflite.Conv2DOptionsAddDilationHFactor(b, 1)
    tflite.Conv2DOptionsAddDilationWFactor(b, 1)
    options = tflite.Conv2DOptionsEnd(b)
    inputs, outputs = vector([0, 1, 3]), vector([2])
    tflite.OperatorStart(b)
    tflite.OperatorAddInputs(b, inputs)
    tflite.OperatorAddOutputs(b, outputs)
    tflite.OperatorAddBuiltinOptionsType(b, tflite.BuiltinOptions.Conv2DOptions)
    tflite.OperatorAddBuiltinOptions(b, options)
    op = tflite.OperatorEnd(b)
    tensors = vector(tensors, "PrependUOffsetTRelative")
    ops = vector([op], "PrependUOffsetTRelative")
    inputs, outputs = vector([0]), vector([2])
    tflite.SubGraphStart(b)
    tflite.SubGraphAddTensors(b, tensors)
    tflite.SubGraphAddInputs(b, inputs)
    tflite.SubGraphAddOutputs(b, outputs)
    tflite.SubGraphAddOperators(b, ops)
    graph = tflite.SubGraphEnd(b)
    tflite.OperatorCodeStart(b)
    tflite.OperatorCodeAddBuiltinCode(b, tflite.BuiltinOperator.CONV_2D)
    tflite.OperatorCodeAddDeprecatedBuiltinCode(b, tflite.BuiltinOperator.CONV_2D)
    code = tflite.OperatorCodeEnd(b)
    graphs = vector([graph], "PrependUOffsetTRelative")
    codes = vector([code], "PrependUOffsetTRelative")
    buffers = vector([empty, weight_buffer, bias_buffer], "PrependUOffsetTRelative")
    tflite.ModelStart(b)
    tflite.ModelAddVersion(b, 3)
    tflite.ModelAddSubgraphs(b, graphs)
    tflite.ModelAddOperatorCodes(b, codes)
    tflite.ModelAddBuffers(b, buffers)
    model = tflite.ModelEnd(b)
    b.Finish(model, file_identifier=b"TFL3")
    return bytes(b.Output())


@pytest.mark.skipif(not shutil.which("cc"), reason="Native compiler required")
@pytest.mark.parametrize("external", [False, True])
@pytest.mark.parametrize("route", ["float", "hybrid", "expanded", "expanded-channel"])
@pytest.mark.parametrize("channels", [1, 2])
@pytest.mark.parametrize("outputs", [3, 5, 8])
@pytest.mark.parametrize("pack4", [False, True])
def test_workspace_contract(
    tmp_path,
    external,
    route,
    channels,
    outputs,
    pack4,
    direct=False,
    integer_only=False,
    activation=0,
):
    source = tmp_path / "conv.tflite"
    expand = route.startswith("expanded")
    source.write_bytes(
        convolution_model(
            hybrid=route != "float",
            per_channel=route.endswith("channel"),
            channels=channels,
            outputs=outputs,
            activation=activation,
        )
    )
    result = convert_model(
        ConversionOptions(
            source,
            "conv",
            tmp_path / "generated",
            "greedy_llf",
            weight_storage="const",
            external_scratch=external,
            hybrid_fp32=expand,
            conv_pack4=pack4,
            conv_direct=direct,
            integer_only=integer_only,
        )
    )
    report = json.loads(result.paths.resource_report.read_text())
    assert report["scratch_mode"] == ("external" if external else "pooled")
    scratch_bytes = (250 if route == "hybrid" else 144) * channels
    if direct and route != "hybrid":
        scratch_bytes = 0
    assert report["scratch_operators"] == (
        {"0": scratch_bytes} if scratch_bytes else {}
    )
    assert result.temp_buffer_size == (scratch_bytes if external else 0)
    assert report["hybrid_conv_policy"] == ("fp32" if expand else "preserve")
    packed_bytes = (
        9 * outputs * channels + outputs * 4
        if route == "hybrid"
        else 36 * outputs * channels + outputs * 4
    )
    auxiliary_bytes = 4 if route == "hybrid" else 0
    assert report["bytes"]["parameters_packed"] == packed_bytes
    assert report["bytes"]["parameters_auxiliary_readonly"] == auxiliary_bytes
    assert report["bytes"]["parameters_total"] == packed_bytes + auxiliary_bytes
    if expand:
        reference_source = tmp_path / "expanded.tflite"
        reference_source.write_bytes(
            convolution_model(
                expanded=True,
                per_channel=route.endswith("channel"),
                channels=channels,
                outputs=outputs,
                activation=activation,
            )
        )
    else:
        reference_source = source
    # Compile the actual generated bindings with exact storage and boundary guards.
    harness = tmp_path / "test.c"
    harness.write_text(f"""
#include <assert.h>
#include <stdio.h>
#include <string.h>
#include "conv.h"
_Alignas(16) unsigned char arena[{result.tensor_memory_pool_size + 32}];
_Alignas(16) unsigned char scratch[{result.temp_buffer_size + 32}];
int main(void) {{
    memset(arena, 0xa5, sizeof(arena)); memset(scratch, 0xa5, sizeof(scratch));
    aidget_memory_pool_t memory = {{arena + 16, {"scratch + 16" if external else "NULL"}}};
    conv_address_initialize(memory);
    float *input = get_conv_input(memory, 0);
    for (int i = 0; i < {25 * channels}; ++i) input[i] = (i - 25) / 32.0f;
    assert(conv_model_run() == 0);
    for (int i = 0; i < 16; ++i) {{
        assert(arena[i] == 0xa5 && arena[sizeof(arena)-1-i] == 0xa5);
        assert(scratch[i] == 0xa5 && scratch[sizeof(scratch)-1-i] == 0xa5);
    }}
    fwrite(get_conv_output(memory, 0), sizeof(float), {25 * outputs}, stdout);
}}
""")
    exe = tmp_path / "test"
    subprocess.run(
        [
            "cc",
            "-std=c11",
            "-O3",
            *(["-DUSE_TENSORFLOW_ROUNDING"] if integer_only else []),
            f"-DAIDGET_CONV_PACK4={int(pack4)}",
            f"-DAIDGET_CONV_DIRECT={int(direct)}",
            "-Iruntime/include",
            f"-I{result.paths.output_dir}",
            str(harness),
            "runtime/src/operators/conv_2d.c",
            "runtime/src/common/common.c",
            "runtime/src/aidget_utils.c",
            "-lm",
            "-o",
            str(exe),
        ],
        cwd=ROOT,
        check=True,
    )
    actual = np.frombuffer(subprocess.check_output([str(exe)]), dtype=np.float32)
    litert = pytest.importorskip("ai_edge_litert.interpreter")
    reference = litert.Interpreter(
        model_path=str(reference_source),
        experimental_op_resolver_type=litert.OpResolverType.BUILTIN_REF,
    )
    reference.allocate_tensors()
    reference.set_tensor(
        reference.get_input_details()[0]["index"],
        (np.arange(25 * channels, dtype=np.float32) - 25).reshape(1, 5, 5, channels)
        / 32,
    )
    reference.invoke()
    np.testing.assert_allclose(
        actual,
        reference.get_tensor(reference.get_output_details()[0]["index"]).ravel(),
        atol=1e-6,
        rtol=1e-6,
    )


@pytest.mark.parametrize("external", [False, True])
@pytest.mark.parametrize("outputs", [3, 5, 8])
@pytest.mark.parametrize("route", ["float", "hybrid", "expanded-channel"])
def test_direct_workspace_contract(tmp_path, external, outputs, route):
    # Same independent TFLite reference and arena guards, including partial
    # four-channel blocks and the hybrid path, which keeps its INT8 workspace.
    test_workspace_contract(tmp_path, external, route, 2, outputs, True, direct=True)
