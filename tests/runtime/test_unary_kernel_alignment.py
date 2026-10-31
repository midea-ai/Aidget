# Copyright (c) 2023-2026 Midea.
# SPDX-License-Identifier: Apache-2.0

"""Real LiteRT checks for quantization boundaries, fixed-alpha activation and slicing."""

import ctypes
import shutil
import subprocess
from pathlib import Path

import flatbuffers
import numpy as np
import pytest
import tflite
from test_tflite_alignment import Interpreter

ROOT = Path(__file__).resolve().parents[2]


def unary_model(
    name,
    shape,
    *,
    scale=0.25,
    zero=0,
    alpha=0.1,
    begin=None,
    size=None,
    quantized=False,
):
    b = flatbuffers.Builder(1024)

    def vector(values, prepend="PrependInt32", width=4):
        b.StartVector(width, len(values), width)
        for value in reversed(values):
            getattr(b, prepend)(value)
        return b.EndVector()

    def offsets(values):
        return vector(values, "PrependUOffsetTRelative")

    tflite.BufferStart(b)
    buffers = [tflite.BufferEnd(b)]
    specs = [
        (shape, tflite.TensorType.INT8 if quantized else tflite.TensorType.FLOAT32, 0),
        (
            size if size is not None else shape,
            tflite.TensorType.INT8
            if name == "QUANTIZE" or quantized
            else tflite.TensorType.FLOAT32,
            0,
        ),
    ]
    if name == "SLICE":
        for values in (begin, size):
            data = b.CreateByteVector(np.asarray(values, dtype=np.int32).tobytes())
            tflite.BufferStart(b)
            tflite.BufferAddData(b, data)
            buffers.append(tflite.BufferEnd(b))
            specs.append(([4], tflite.TensorType.INT32, len(buffers) - 1))
    tensors = []
    for dims, dtype, buffer in specs:
        quant = None
        if dtype == tflite.TensorType.INT8:
            scales, zeros = (
                vector([scale], "PrependFloat32"),
                vector([zero], "PrependInt64", 8),
            )
            tflite.QuantizationParametersStart(b)
            tflite.QuantizationParametersAddScale(b, scales)
            tflite.QuantizationParametersAddZeroPoint(b, zeros)
            quant = tflite.QuantizationParametersEnd(b)
        dims = vector(dims)
        tflite.TensorStart(b)
        tflite.TensorAddShape(b, dims)
        tflite.TensorAddType(b, dtype)
        tflite.TensorAddBuffer(b, buffer)
        if quant is not None:
            tflite.TensorAddQuantization(b, quant)
        tensors.append(tflite.TensorEnd(b))
    prefix = {"LEAKY_RELU": "LeakyRelu", "QUANTIZE": "Quantize", "SLICE": "Slice"}[name]
    getattr(tflite, prefix + "OptionsStart")(b)
    if name == "LEAKY_RELU":
        tflite.LeakyReluOptionsAddAlpha(b, alpha)
    options = getattr(tflite, prefix + "OptionsEnd")(b)
    inputs, outputs = vector([0, 2, 3] if name == "SLICE" else [0]), vector([1])
    tflite.OperatorStart(b)
    tflite.OperatorAddInputs(b, inputs)
    tflite.OperatorAddOutputs(b, outputs)
    tflite.OperatorAddBuiltinOptions(b, options)
    tflite.OperatorAddBuiltinOptionsType(
        b, getattr(tflite.BuiltinOptions, prefix + "Options")
    )
    op = tflite.OperatorEnd(b)
    inputs, outputs, tensor_vector, operators = (
        vector([0]),
        vector([1]),
        offsets(tensors),
        offsets([op]),
    )
    tflite.SubGraphStart(b)
    tflite.SubGraphAddInputs(b, inputs)
    tflite.SubGraphAddOutputs(b, outputs)
    tflite.SubGraphAddTensors(b, tensor_vector)
    tflite.SubGraphAddOperators(b, operators)
    graph = tflite.SubGraphEnd(b)
    code = getattr(tflite.BuiltinOperator, name)
    tflite.OperatorCodeStart(b)
    tflite.OperatorCodeAddBuiltinCode(b, code)
    tflite.OperatorCodeAddDeprecatedBuiltinCode(b, min(code, 127))
    tflite.OperatorCodeAddVersion(b, 2 if quantized else 1)
    opcode = tflite.OperatorCodeEnd(b)
    graphs, buffer_vector, codes = offsets([graph]), offsets(buffers), offsets([opcode])
    tflite.ModelStart(b)
    tflite.ModelAddVersion(b, 3)
    tflite.ModelAddSubgraphs(b, graphs)
    tflite.ModelAddBuffers(b, buffer_vector)
    tflite.ModelAddOperatorCodes(b, codes)
    b.Finish(tflite.ModelEnd(b), file_identifier=b"TFL3")
    return bytes(b.Output())


@pytest.fixture(scope="module", params=["-O3", "-Os"])
def kernels(tmp_path_factory, request):
    if not shutil.which("cc"):
        pytest.skip("C compiler required")
    directory = tmp_path_factory.mktemp("unary-kernels")
    wrapper = directory / "wrapper.c"
    wrapper.write_text("""#include "aidget.h"
int quant(float *in, signed char *out, int count, float scale, int zero) {
    aidget_tensor_t x = {.tensor_shape={1,1,1,count}, .p_tensor=in};
    aidget_tensor_q_t y = {.tensor_shape={1,1,1,count}, .p_tensor=out, .scale=scale, .zero_point=zero};
    aidget_quantize_config_t c = {.input=&x, .output=&y}; return aidget_quantize(&c);
}
int leaky(float *in, float *out, int count) {
    aidget_tensor_t x = {.tensor_shape={1,1,1,count}, .p_tensor=in}, y=x; y.p_tensor=out;
    aidget_leaky_relu_config_t c = {.input=&x, .output=&y}; return aidget_leaky_relu(&c);
}
int slice(void *in, void *out, int *shape, int *begin, int *size, int quantized) {
    aidget_tensor_t x={.p_tensor=in}, y={.p_tensor=out};
    aidget_tensor_q_t qx={.p_tensor=in}, qy={.p_tensor=out};
    aidget_slice_config_t c={.input=&x,.output=&y};
    aidget_slice_q_config_t qc={.input=&qx,.output=&qy};
    for(int i=0;i<4;i++){x.tensor_shape[i]=qx.tensor_shape[i]=shape[i]; y.tensor_shape[i]=qy.tensor_shape[i]=size[i]; c.begin[i]=qc.begin[i]=begin[i];}
    return quantized ? aidget_slice_q(&qc) : aidget_slice(&c);
}
""")
    lib = directory / "kernels.dylib"
    subprocess.run(
        [
            "cc",
            "-shared",
            "-fPIC",
            request.param,
            "-Iruntime/include",
            str(wrapper),
            "runtime/src/aidget_utils.c",
            *[
                f"runtime/src/operators/{name}.c"
                for name in ("quantize", "leaky_relu", "slice", "slice_q")
            ],
            "-lm",
            "-o",
            str(lib),
        ],
        cwd=ROOT,
        check=True,
    )
    return ctypes.CDLL(str(lib))


def reference(model, values):
    if Interpreter is None:
        pytest.skip("LiteRT required")
    try:
        from ai_edge_litert.interpreter import OpResolverType
    except ImportError:
        from tensorflow.lite.python.interpreter import OpResolverType
    interpreter = Interpreter(
        model_content=model, experimental_op_resolver_type=OpResolverType.BUILTIN_REF
    )
    interpreter.allocate_tensors()
    interpreter.set_tensor(interpreter.get_input_details()[0]["index"], values)
    interpreter.invoke()
    return interpreter.get_tensor(interpreter.get_output_details()[0]["index"])


def ptr(array):
    return ctypes.c_void_p(array.ctypes.data)


@pytest.mark.parametrize("zero", [-128, -37, 0, 53, 127])
@pytest.mark.parametrize("scale", [0.25, 0.1, 0.0037, 2.0])
def test_quantize_halfway_and_saturation(kernels, zero, scale):
    scaled = np.array(
        [-100000, -129, -3.5, -2.5, -1.5, -0.5, 0, 0.5, 1.5, 2.5, 3.5, 128, 100000],
        np.float32,
    )
    values = scaled * np.float32(scale)
    random_values = (
        np.random.default_rng(7)
        .uniform(-256 * scale, 256 * scale, 1024)
        .astype(np.float32)
    )
    values = np.concatenate(
        [
            values,
            np.nextafter(values, np.float32(-np.inf)),
            np.nextafter(values, np.float32(np.inf)),
            random_values,
        ]
    ).reshape(1, 1, 1, -1)
    expected = reference(
        unary_model("QUANTIZE", values.shape, zero=zero, scale=scale), values
    )
    actual = np.empty(values.shape, dtype=np.int8)
    assert (
        kernels.quant(
            ptr(values), ptr(actual), values.size, ctypes.c_float(scale), zero
        )
        == 0
    )
    np.testing.assert_array_equal(actual, expected)


def test_leaky_relu_matches_tflite(kernels):
    values = (
        np.random.default_rng(1)
        .uniform(-100, 100, 4096)
        .astype(np.float32)
        .reshape(1, 1, 1, -1)
    )
    expected = reference(unary_model("LEAKY_RELU", values.shape), values)
    actual = np.empty_like(values)
    assert kernels.leaky(ptr(values), ptr(actual), values.size) == 0
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("quantized", [False, True])
@pytest.mark.parametrize(
    "begin,size",
    [
        ([0, 0, 0, 0], [2, 3, 4, 5]),
        ([1, 0, 0, 0], [1, 3, 4, 5]),
        ([0, 1, 0, 0], [2, 2, 4, 5]),
        ([0, 0, 1, 0], [2, 3, 2, 5]),
        ([1, 1, 1, 1], [1, 2, 3, 3]),
    ],
)
def test_slice_matches_tflite(kernels, quantized, begin, size):
    shape = np.array([2, 3, 4, 5], np.int32)
    values = np.arange(120).astype(np.int8 if quantized else np.float32).reshape(shape)
    expected = reference(
        unary_model("SLICE", shape, begin=begin, size=size, quantized=quantized), values
    )
    guarded = np.full(expected.size + 2, 99, dtype=values.dtype)
    actual = guarded[1:-1].reshape(expected.shape)
    begin, size = np.asarray(begin, np.int32), np.asarray(size, np.int32)
    assert (
        kernels.slice(
            ptr(values), ptr(actual), ptr(shape), ptr(begin), ptr(size), int(quantized)
        )
        == 0
    )
    np.testing.assert_array_equal(actual, expected)
    assert guarded[0] == guarded[-1] == 99


def test_leaky_conversion_compiles_without_extra_config(tmp_path):
    from converter.pipeline import ConversionOptions, convert_model

    model = tmp_path / "leaky.tflite"
    model.write_bytes(unary_model("LEAKY_RELU", [1, 1, 1, 8]))
    result = convert_model(
        ConversionOptions(model, "leaky", tmp_path / "generated", "greedy_esf")
    )
    assert ".alpha" not in result.paths.header_file.read_text()
    assert result.temp_buffer_size == 0
    if shutil.which("cc"):
        subprocess.run(
            [
                "cc",
                "-std=c99",
                "-fsyntax-only",
                "-Iruntime/include",
                f"-I{result.paths.output_dir}",
                str(result.paths.output_dir / "leaky_demo.c"),
            ],
            cwd=ROOT,
            check=True,
        )


def test_unsupported_leaky_alpha_rejected(tmp_path):
    from converter.pipeline import ConversionOptions, convert_model

    model = tmp_path / "leaky.tflite"
    model.write_bytes(unary_model("LEAKY_RELU", [1, 1, 1, 8], alpha=0.2))
    with pytest.raises(ValueError, match="only alpha=0.1"):
        convert_model(
            ConversionOptions(model, "leaky", tmp_path / "generated", "greedy_esf")
        )
