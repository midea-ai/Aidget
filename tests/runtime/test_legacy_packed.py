# Copyright (c) 2023-2026 Midea.
# SPDX-License-Identifier: Apache-2.0

"""Converter-packed weights execute natively without an external kernel library."""

import ctypes as ct
import platform
import subprocess
from io import StringIO
from pathlib import Path

import numpy as np
import pytest
from test_conv_fp32 import Config as FloatConv
from test_depthwise_fp32 import Matrix, Tensor
from test_parameter_packing import parameter_bytes

from converter.utils.operator_codegen_support import OperatorCodegenSupport

ROOT = Path(__file__).resolve().parents[2]


class QuantTensor(ct.Structure):
    _fields_ = [
        ("id", ct.c_int),
        ("shape", ct.c_int * 4),
        ("zero", ct.c_int),
        ("scale", ct.c_float),
        ("data", ct.c_void_p),
    ]


class QuantConv(ct.Structure):
    _fields_ = [
        ("id", ct.c_int),
        ("input", ct.POINTER(QuantTensor)),
        ("output", ct.POINTER(QuantTensor)),
        ("weights", ct.c_void_p),
        ("scratch", ct.c_void_p),
        ("kernel", Matrix),
        ("stride", Matrix),
        ("dilation", Matrix),
        ("padding", Matrix),
        ("weight_scale", ct.c_float),
        ("bias_scale", ct.c_void_p),
        ("scale_factor", ct.c_void_p),
        ("scale_shift", ct.c_void_p),
        ("filter_zero", ct.c_int32),
        ("per_tensor", ct.c_int8),
        ("bias", ct.c_bool),
        ("reordering", ct.c_bool),
        ("activation", ct.c_int8),
    ]


class QuantDense(ct.Structure):
    _fields_ = [
        ("id", ct.c_int),
        ("input", ct.POINTER(QuantTensor)),
        ("output", ct.POINTER(QuantTensor)),
        ("weights", ct.c_void_p),
        ("inputs", ct.c_int32),
        ("outputs", ct.c_int32),
        ("weight_scale", ct.c_float),
        ("bias_scale", ct.c_float),
        ("scale_factor", ct.c_int32),
        ("scale_shift", ct.c_int),
        ("bias", ct.c_bool),
        ("reordering", ct.c_bool),
        ("activation", ct.c_int8),
    ]


@pytest.fixture(scope="module", params=[0, 1])
def library(tmp_path_factory, request):
    if request.param and platform.machine().lower() not in ("arm64", "aarch64"):
        pytest.skip("AArch64 NEON requires an AArch64 host")
    path = tmp_path_factory.mktemp("native_packed") / "runtime.so"
    operators = [
        "conv_2d",
        "conv_2d_q",
        "conv_2d_q_u",
        "fully_connected",
        "fully_connected_q",
        "transpose_conv",
    ]
    subprocess.run(
        [
            "cc",
            "-shared",
            "-fPIC",
            "-O2",
            f"-DNEON_ENABLE={request.param}",
            "-Iruntime/include",
            "runtime/src/aidget_utils.c",
            "runtime/src/common/common.c",
            *[f"runtime/src/operators/{name}.c" for name in operators],
            "-lm",
            "-o",
            str(path),
        ],
        cwd=ROOT,
        check=True,
    )
    lib = ct.CDLL(str(path))
    lib.aidget_conv_2d.argtypes = [ct.POINTER(FloatConv)]
    lib.aidget_conv_2d_q.argtypes = lib.aidget_conv_2d_q_u.argtypes = [
        ct.POINTER(QuantConv)
    ]
    lib.aidget_fully_connected_q.argtypes = [ct.POINTER(QuantDense)]
    return lib


def pack(weights, bias, zero=0):
    support = OperatorCodegenSupport("test")
    nc, kc = weights.shape
    reordered = support.weight_reorder(weights.ravel(), kc, nc, 8, True)
    stream = StringIO()
    if weights.dtype == np.float32:
        support.process_weights_xnn_f32("layer", bias, reordered, nc, kc, stream)
    else:
        corrected = (bias - zero * weights.astype(np.int32).sum(axis=1)).astype(
            np.int32
        )
        reordered = support.weight_transpose_8x8(reordered, kc, nc)
        support.process_weights_xnn_qc8w(
            "layer", corrected, reordered, 0.125, nc, kc, stream
        )
    return ct.create_string_buffer(parameter_bytes(stream.getvalue()))


def quantize(values, zero, dtype, activation):
    lo, hi = np.iinfo(dtype).min, np.iinfo(dtype).max
    if activation in (1, 3):
        lo = max(lo, zero)
    if activation == 2:
        lo, hi = max(lo, zero - 4), min(hi, zero + 4)
    if activation == 3:
        hi = min(hi, zero + 24)
    scaled = np.clip(values * 0.125 + zero, lo, hi)
    return (np.sign(scaled) * np.floor(np.abs(scaled) + 0.5)).astype(dtype)


@pytest.mark.parametrize("dtype", [np.float32, np.int8, np.uint8])
@pytest.mark.parametrize(
    "channels,kh,kw,stride,dilation,padding",
    [(1, 1, 1, 1, 1, 0), (3, 1, 1, 2, 1, 0), (2, 2, 2, 1, 1, 1), (3, 3, 1, 1, 2, 2)],
)
@pytest.mark.parametrize("activation", [0, 1, 2, 3])
def test_packed_conv(
    library, dtype, channels, kh, kw, stride, dilation, padding, activation
):
    quantized = dtype != np.float32
    zero = 7 if dtype == np.uint8 else -3
    output_zero = 11 if dtype == np.uint8 else 2
    batch, height, width, outputs = 2, 5, 4, 9
    oh = (height + 2 * padding - dilation * (kh - 1) - 1) // stride + 1
    ow = (width + 2 * padding - dilation * (kw - 1) - 1) // stride + 1
    x = (
        (
            (np.arange(batch * height * width * channels) % 7)
            + (zero if quantized else -3)
        )
        .astype(dtype)
        .reshape(batch, height, width, channels)
    )
    weights = (
        (
            (np.arange(outputs * kh * kw * channels) % 5)
            - (0 if dtype == np.uint8 else 2)
        )
        .astype(dtype)
        .reshape(outputs, -1)
    )
    bias = (np.arange(outputs) - 4).astype(np.int32 if quantized else np.float32)
    params = pack(weights, bias, zero if quantized else 0)
    guard = np.full(batch * oh * ow * outputs + 8, 99, dtype)
    y = guard[4:-4].reshape(batch, oh, ow, outputs)
    tensor_type = QuantTensor if quantized else Tensor
    args = (zero, 0.5) if quantized else ()
    inp = tensor_type(0, (ct.c_int * 4)(*x.shape), *args, x.ctypes.data)
    args = (output_zero, 0.25) if quantized else ()
    out = tensor_type(1, (ct.c_int * 4)(*y.shape), *args, y.ctypes.data)
    cfg = QuantConv() if quantized else FloatConv()
    cfg.input, cfg.output, cfg.weights = (
        ct.pointer(inp),
        ct.pointer(out),
        ct.addressof(params),
    )
    cfg.kernel, cfg.stride, cfg.dilation, cfg.padding = (
        Matrix(kh, kw),
        Matrix(stride, stride),
        Matrix(dilation, dilation),
        Matrix(padding, padding),
    )
    cfg.bias, cfg.reordering, cfg.activation = True, True, activation
    # No scratch pointer: native packed convolution must not use a full-image buffer.
    call = (
        library.aidget_conv_2d_q_u
        if dtype == np.uint8
        else library.aidget_conv_2d_q
        if quantized
        else library.aidget_conv_2d
    )
    assert call(ct.byref(cfg)) == 0
    expected = np.broadcast_to(bias, y.shape).copy()
    w = weights.reshape(outputs, kh, kw, channels).astype(
        np.int32 if quantized else np.float32
    )
    for yy in range(oh):
        for xx in range(ow):
            for fy in range(kh):
                iy = yy * stride - padding + fy * dilation
                for fx in range(kw):
                    ix = xx * stride - padding + fx * dilation
                    if 0 <= iy < height and 0 <= ix < width:
                        values = x[:, iy, ix].astype(w.dtype) - (
                            zero if quantized else 0
                        )
                        expected[:, yy, xx] += values @ w[:, fy, fx].T
    if quantized:
        expected = quantize(expected, output_zero, dtype, activation)
    elif activation:
        expected = np.clip(
            expected, -1 if activation == 2 else 0, {1: np.inf, 2: 1, 3: 6}[activation]
        )
    np.testing.assert_array_equal(y, expected)
    np.testing.assert_array_equal(guard[:4], 99)
    np.testing.assert_array_equal(guard[-4:], 99)


@pytest.mark.parametrize("depth", [1, 3, 8, 9, 17])
def test_packed_quantized_dense_tails(library, depth):
    batch, outputs, zero = 3, 9, -3
    x = (np.arange(batch * depth) % 9 - 4).astype(np.int8).reshape(batch, depth)
    weights = (
        (np.arange(outputs * depth) % 7 - 3).astype(np.int8).reshape(outputs, depth)
    )
    bias = np.arange(outputs, dtype=np.int32)
    params = pack(weights, bias, zero)
    guard = np.full(batch * outputs + 8, 99, np.int8)
    y = guard[4:-4].reshape(batch, outputs)
    inp = QuantTensor(0, (ct.c_int * 4)(batch, 1, 1, depth), zero, 0.5, x.ctypes.data)
    out = QuantTensor(1, (ct.c_int * 4)(batch, 1, 1, outputs), 2, 0.25, y.ctypes.data)
    cfg = QuantDense(
        0,
        ct.pointer(inp),
        ct.pointer(out),
        ct.addressof(params),
        depth,
        outputs,
        0.0625,
        0,
        0,
        0,
        True,
        True,
        0,
    )
    assert library.aidget_fully_connected_q(ct.byref(cfg)) == 0
    expected = (x.astype(np.int32) - zero) @ weights.astype(np.int32).T + bias
    np.testing.assert_array_equal(y, quantize(expected, 2, np.int8, 0))
    np.testing.assert_array_equal(guard[:4], 99)
    np.testing.assert_array_equal(guard[-4:], 99)


@pytest.mark.parametrize("depth", [1, 7, 8, 9, 15, 17])
def test_native_gemm_tail_columns(library, depth):
    x = (np.arange(3 * depth) % 13 - 6).astype(np.int8).reshape(3, depth)
    w = (np.arange(9 * depth) % 11 - 5).astype(np.int8).reshape(9, depth)
    output = np.empty((3, 9), np.int32)
    call = library.aidget_gemm_trans_b_with_bias_int8
    call.argtypes = [ct.c_int] * 3 + [ct.c_void_p] * 4 + [ct.c_int8]
    call(3, 9, depth, x.ctypes.data, w.ctypes.data, output.ctypes.data, None, -3)
    np.testing.assert_array_equal(
        output, (x.astype(np.int32) + 3) @ w.astype(np.int32).T
    )


def test_bias_free_model_converts_builds_and_runs_with_legacy_packing(tmp_path):
    from check.tflite.consistency.results import parse_result_txt

    from converter.pipeline import ConversionOptions, convert_model

    outputs = []
    for neon in (False, True):
        generated = tmp_path / ("packed" if neon else "plain")
        convert_model(
            ConversionOptions(
                ROOT / "examples/mnist/lenet5_random.tflite",
                "mnist",
                generated,
                neon=neon,
                allocation_method="greedy_esf",
            )
        )
        build = tmp_path / "build"
        subprocess.run(
            [
                "make",
                "-s",
                "-j2",
                "MODEL=mnist",
                "CHECK=0",
                f"GENERATED_DIR={generated}",
                f"BUILD_DIR={build}",
            ],
            cwd=ROOT,
            check=True,
            capture_output=True,
        )
        result = subprocess.check_output([str(build / "aidget")], text=True)
        assert "aidget_version = 1.0.0" in result
        log = generated / "result.txt"
        log.write_text(result)
        outputs.append(parse_result_txt(log)[0]["tensors"][0]["values"])
    np.testing.assert_allclose(outputs[0], outputs[1], rtol=1e-5, atol=1e-6)
