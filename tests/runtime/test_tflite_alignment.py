# Copyright (c) 2023-2026 Midea.
# SPDX-License-Identifier: Apache-2.0

"""Optional real TFLite/LiteRT comparisons of generated C models (no TensorFlow training)."""

import json
import shutil
import subprocess
from pathlib import Path

import flatbuffers
import numpy as np
import pytest
import tflite

from converter.pipeline import ConversionOptions, convert_model

try:
    from ai_edge_litert.interpreter import Interpreter
except ImportError:
    try:
        from tensorflow.lite import Interpreter
    except ImportError:
        Interpreter = None

ROOT = Path(__file__).resolve().parents[2]


def single_op_model(
    name, shape, *, padding=0, activation=0, dtype=tflite.TensorType.FLOAT32, beta=1.0
):
    b = flatbuffers.Builder(1024)

    def vector(values, prepend="PrependInt32", size=4):
        b.StartVector(size, len(values), size)
        for v in reversed(values):
            getattr(b, prepend)(v)
        return b.EndVector()

    def offsets(values):
        return vector(values, "PrependUOffsetTRelative")

    pool = name in ("AVERAGE_POOL_2D", "MAX_POOL_2D")
    out_shape = list(shape)
    if pool:
        for axis in (1, 2):
            out_shape[axis] = (
                (shape[axis] + 1) // 2 if padding == 0 else (shape[axis] - 3) // 2 + 1
            )
    tensors = []
    for dims in (shape, out_shape):
        quant = None
        if dtype != tflite.TensorType.FLOAT32:
            scale = vector([0.25], "PrependFloat32")
            zero = vector(
                [7 if dtype == tflite.TensorType.UINT8 else -3], "PrependInt64", 8
            )
            tflite.QuantizationParametersStart(b)
            tflite.QuantizationParametersAddScale(b, scale)
            tflite.QuantizationParametersAddZeroPoint(b, zero)
            quant = tflite.QuantizationParametersEnd(b)
        dims = vector(dims)
        tflite.TensorStart(b)
        tflite.TensorAddShape(b, dims)
        tflite.TensorAddType(b, dtype)
        if quant is not None:
            tflite.TensorAddQuantization(b, quant)
        tensors.append(tflite.TensorEnd(b))
    if pool:
        tflite.Pool2DOptionsStart(b)
        tflite.Pool2DOptionsAddPadding(b, padding)
        tflite.Pool2DOptionsAddStrideH(b, 2)
        tflite.Pool2DOptionsAddStrideW(b, 2)
        tflite.Pool2DOptionsAddFilterHeight(b, 3)
        tflite.Pool2DOptionsAddFilterWidth(b, 3)
        tflite.Pool2DOptionsAddFusedActivationFunction(b, activation)
        opts = tflite.Pool2DOptionsEnd(b)
        option_type = tflite.BuiltinOptions.Pool2DOptions
    else:
        tflite.SoftmaxOptionsStart(b)
        tflite.SoftmaxOptionsAddBeta(b, beta)
        opts = tflite.SoftmaxOptionsEnd(b)
        option_type = tflite.BuiltinOptions.SoftmaxOptions
    inputs, outputs = vector([0]), vector([1])
    tflite.OperatorStart(b)
    tflite.OperatorAddInputs(b, inputs)
    tflite.OperatorAddOutputs(b, outputs)
    tflite.OperatorAddBuiltinOptionsType(b, option_type)
    tflite.OperatorAddBuiltinOptions(b, opts)
    op = tflite.OperatorEnd(b)
    ops, tensors = offsets([op]), offsets(tensors)
    tflite.SubGraphStart(b)
    tflite.SubGraphAddTensors(b, tensors)
    tflite.SubGraphAddInputs(b, inputs)
    tflite.SubGraphAddOutputs(b, outputs)
    tflite.SubGraphAddOperators(b, ops)
    graph = tflite.SubGraphEnd(b)
    tflite.BufferStart(b)
    buffer = tflite.BufferEnd(b)
    tflite.OperatorCodeStart(b)
    code = getattr(tflite.BuiltinOperator, name)
    tflite.OperatorCodeAddBuiltinCode(b, code)
    tflite.OperatorCodeAddDeprecatedBuiltinCode(b, code)
    if dtype == tflite.TensorType.INT8:
        tflite.OperatorCodeAddVersion(b, 2)
    opcode = tflite.OperatorCodeEnd(b)
    graphs, buffers, codes = offsets([graph]), offsets([buffer]), offsets([opcode])
    tflite.ModelStart(b)
    tflite.ModelAddVersion(b, 3)
    tflite.ModelAddSubgraphs(b, graphs)
    tflite.ModelAddBuffers(b, buffers)
    tflite.ModelAddOperatorCodes(b, codes)
    model = tflite.ModelEnd(b)
    b.Finish(model, file_identifier=b"TFL3")
    return bytes(b.Output())


@pytest.mark.skipif(
    Interpreter is None or not shutil.which("cc"),
    reason="LiteRT/TFLite and C compiler required",
)
@pytest.mark.parametrize(
    "case",
    [
        "softmax",
        "softmax_shifted",
        "softmax_wide",
        "valid",
        "same",
        "relu",
        "relu6",
        "relu1",
        "uint8",
        "int8",
        "max_same",
        "max_relu6",
    ],
)
def test_matches_tflite(tmp_path, case):
    softmax = case.startswith("softmax")
    shape = [2, 1, 3, 7] if softmax else [2, 5, 4, 3]
    dtype = {"uint8": tflite.TensorType.UINT8, "int8": tflite.TensorType.INT8}.get(
        case, tflite.TensorType.FLOAT32
    )
    data = single_op_model(
        "SOFTMAX"
        if softmax
        else ("MAX_POOL_2D" if case.startswith("max_") else "AVERAGE_POOL_2D"),
        shape,
        padding=1 if case == "valid" else 0,
        activation={"relu": 1, "relu1": 2, "relu6": 3, "max_relu6": 3}.get(case, 0),
        dtype=dtype,
    )
    path = tmp_path / "model.tflite"
    path.write_bytes(data)
    interpreter = Interpreter(model_content=data)
    interpreter.allocate_tensors()
    info = interpreter.get_input_details()[0]
    rng = np.random.default_rng(7)
    if softmax:
        values = rng.uniform(-110, -90, size=shape).astype(np.float32)
        if case == "softmax_shifted":
            values += 100
        elif case == "softmax_wide":
            values = rng.uniform(-10000, 10000, size=shape).astype(np.float32)
    elif case in ("uint8", "int8"):
        values = (
            rng.integers(0, 255, size=shape).astype(np.uint8)
            if case == "uint8"
            else rng.integers(-128, 128, size=shape).astype(np.int8)
        )
    else:
        values = rng.uniform(-10, 20, size=shape).astype(np.float32)
    interpreter.set_tensor(info["index"], values)
    interpreter.invoke()
    expected = interpreter.get_tensor(interpreter.get_output_details()[0]["index"])
    result = convert_model(
        ConversionOptions(
            path, "check", tmp_path / "generated", "greedy_esf", weight_storage="const"
        )
    )
    report = json.loads(result.paths.resource_report.read_text())
    assert report["bytes"]["parameters_total"] == 0
    input_file, output_file = tmp_path / "input.bin", tmp_path / "output.bin"
    values.tofile(input_file)
    source = tmp_path / "run.c"
    source.write_text(f"""#include <stdio.h>
#include <stdlib.h>
#include "check.h"
int main(int argc, char **argv) {{
    aidget_memory_pool_t memory = {{0}};
    memory.tensor_memory_pool = calloc(1, {max(result.tensor_memory_pool_size, 1)});
    memory.temp_buffer = calloc(1, {max(result.temp_buffer_size, 1)});
    check_address_initialize(memory);
    FILE *in = fopen(argv[1], "rb");
    if (fread(get_check_input(memory, 0), 1, {values.nbytes}, in) != {values.nbytes}) return 2;
    fclose(in);
    if (check_model_run()) return 3;
    FILE *out = fopen(argv[2], "wb");
    fwrite(get_check_output(memory, 0), 1, {expected.nbytes}, out);
    fclose(out);
    free(memory.tensor_memory_pool); free(memory.temp_buffer);
    return 0;
}}
""")
    kernel = (
        "softmax"
        if softmax
        else "average_pool_2d" + ({"uint8": "_q_u", "int8": "_q"}.get(case, ""))
    )
    if case.startswith("max_"):
        kernel = "max_pool_2d"
    exe = tmp_path / "run"
    subprocess.run(
        [
            "cc",
            "-O3",
            "-Iruntime/include",
            f"-I{result.paths.output_dir}",
            str(source),
            "runtime/src/aidget_utils.c",
            f"runtime/src/operators/{kernel}.c",
            "-lm",
            "-o",
            str(exe),
        ],
        cwd=ROOT,
        check=True,
    )
    subprocess.run([str(exe), str(input_file), str(output_file)], check=True)
    actual = np.fromfile(output_file, dtype=expected.dtype).reshape(expected.shape)
    if case in ("uint8", "int8"):
        np.testing.assert_array_equal(actual, expected)
    else:
        np.testing.assert_allclose(
            actual,
            expected,
            rtol=2.0e-4 if softmax else 1.0e-6,
            atol=2.0e-5 if softmax else 1.0e-6,
        )


def test_unsupported_beta_fails_before_writing(tmp_path):
    path = tmp_path / "bad.tflite"
    path.write_bytes(single_op_model("SOFTMAX", [1, 1, 1, 2], beta=0.5))
    target = tmp_path / "generated"
    with pytest.raises(ValueError, match="beta"):
        convert_model(ConversionOptions(path, "bad", target))
    assert not target.exists()
