# Copyright (c) 2023-2026 Midea.
# SPDX-License-Identifier: Apache-2.0

"""Numerical regressions for speech-model slicing, attention and embedding lookup."""

import ctypes as ct
import subprocess
from pathlib import Path

import numpy as np
import pytest

from converter.utils import tflite_model

ROOT = Path(__file__).resolve().parents[2]


class Tensor(ct.Structure):
    _fields_ = [
        ("identifier", ct.c_int),
        ("shape", ct.c_int * 4),
        ("data", ct.c_void_p),
    ]


class Slice(ct.Structure):
    _fields_ = [
        ("identifier", ct.c_int),
        ("input", ct.POINTER(Tensor)),
        ("output", ct.POINTER(Tensor)),
        ("begin", ct.c_int * 4),
        ("end", ct.c_int * 4),
        ("strides", ct.c_int * 4),
    ]


class Matmul(ct.Structure):
    _fields_ = [
        ("identifier", ct.c_int),
        ("input", ct.POINTER(Tensor) * 2),
        ("output", ct.POINTER(Tensor)),
        ("weight", ct.c_int8),
        ("adj_x", ct.c_int8),
        ("adj_y", ct.c_int8),
    ]


class Gather(ct.Structure):
    _fields_ = [
        ("identifier", ct.c_int),
        ("input", ct.POINTER(Tensor)),
        ("output", ct.POINTER(Tensor)),
        ("positions", ct.POINTER(Tensor)),
        ("axis", ct.c_int8),
    ]


class Gelu(ct.Structure):
    _fields_ = [
        ("identifier", ct.c_int),
        ("input", ct.POINTER(Tensor)),
        ("output", ct.POINTER(Tensor)),
        ("approximate", ct.c_int8),
    ]


def tensor(value):
    return Tensor(
        0, (ct.c_int * 4)(*([1] * (4 - value.ndim)), *value.shape), value.ctypes.data
    )


@pytest.fixture(
    scope="module",
    params=[(0, 0, "-O3"), (1, 0, "-O3"), (0, 1, "-O3"), (1, 1, "-O3"), (1, 1, "-Os")],
    ids=["baseline-speed", "block4-speed", "row2-speed", "both-speed", "both-size"],
)
def kernels(tmp_path_factory, request):
    path = tmp_path_factory.mktemp("speech-kernels") / "kernels.so"
    files = ["runtime/src/aidget_utils.c", "runtime/src/common/common.c"] + [
        f"runtime/src/operators/{name}.c"
        for name in (
            "strided_slice",
            "batch_matmul",
            "gather",
            "gelu",
            "add",
            "mean",
            "squared_difference",
            "prelu",
        )
    ]
    subprocess.run(
        [
            "cc",
            "-shared",
            "-fPIC",
            request.param[2],
            f"-DAIDGET_OPT_SPEED={int(request.param[2] == '-O3')}",
            f"-DAIDGET_MATMUL_BLOCK4={request.param[0]}",
            f"-DAIDGET_GEMM_ROW2={request.param[1]}",
            "-Iruntime/include",
            *files,
            "-lm",
            "-o",
            str(path),
        ],
        cwd=ROOT,
        check=True,
    )
    return ct.CDLL(str(path))


@pytest.mark.parametrize(
    "slices",
    [
        (slice(None),) * 4,
        (slice(None), slice(None), slice(1, 3), slice(1, 5, 2)),
        (slice(None), slice(None, None, -1), slice(None), slice(None, None, -2)),
    ],
)
def test_strided_slice(kernels, slices):
    x = np.arange(2 * 3 * 4 * 5, dtype=np.float32).reshape(2, 3, 4, 5)
    expected = x[slices]
    actual = np.full(expected.shape, np.nan, np.float32)
    start, stop, step = zip(
        *(part.indices(size) for part, size in zip(slices, x.shape))
    )
    a, b = tensor(x), tensor(actual)
    config = Slice(
        0,
        ct.pointer(a),
        ct.pointer(b),
        (ct.c_int * 4)(*start),
        (ct.c_int * 4)(*stop),
        (ct.c_int * 4)(*step),
    )
    assert kernels.aidget_strided_slice(ct.byref(config)) == 0
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize(
    "adj_x,adj_y", [(False, False), (False, True), (True, False), (True, True)]
)
@pytest.mark.parametrize("n", [1, 3, 4, 5, 7, 8, 17])
def test_attention_matmul(kernels, adj_x, adj_y, n):
    rng = np.random.default_rng(31)
    x = rng.normal(size=(2, 1, 3, 5)).astype(np.float32)
    y = rng.normal(size=(1, 4, 5, n)).astype(np.float32)
    expected = x @ y
    if adj_x:
        x = x.swapaxes(-1, -2).copy()
    if adj_y:
        y = y.swapaxes(-1, -2).copy()
    actual = np.full(expected.shape, np.nan, np.float32)
    a, b, c = map(tensor, (x, y, actual))
    config = Matmul(
        0,
        (ct.POINTER(Tensor) * 2)(ct.pointer(a), ct.pointer(b)),
        ct.pointer(c),
        0,
        adj_x,
        adj_y,
    )
    assert kernels.aidget_batch_matmul(ct.byref(config)) == 0
    np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=2e-6)


@pytest.mark.parametrize("m,n,k", [(1, 1, 1), (2, 4, 5), (3, 7, 17), (4, 8, 1), (7, 3, 5), (2, 5, 0), (2, 5, 7), (4, 3, 7), (0, 4, 5)])
@pytest.mark.parametrize("has_bias", [False, True])
def test_gemm_row_and_column_tails(kernels, m, n, k, has_bias):
    rng = np.random.default_rng(53)
    a = rng.normal(size=(m, k)).astype(np.float32)
    b = rng.normal(size=(n, k)).astype(np.float32)
    bias = rng.normal(size=n).astype(np.float32) if has_bias else None
    actual = np.full((m, n), np.nan, np.float32)
    # Independent FP64 reference also covers zero-K and bias-only outputs.
    expected = a.astype(np.float64) @ b.astype(np.float64).T
    if bias is not None:
        expected += bias
    fn = kernels.aidget_gemm_trans_b_with_bias
    fn.argtypes = [ct.c_int] * 3 + [ct.c_void_p] * 4
    fn.restype = None
    fn(m, n, k, a.ctypes.data, b.ctypes.data, actual.ctypes.data,
       bias.ctypes.data if bias is not None else None)
    np.testing.assert_allclose(actual, expected, atol=3e-6, rtol=3e-6)


@pytest.mark.parametrize("approximate", [False, True])
def test_gelu(kernels, approximate):
    import math

    x = np.linspace(-8, 8, 257, dtype=np.float32)
    actual = np.full_like(x, np.nan)
    expected = (
        0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x**3)))
        if approximate
        else np.array(
            [0.5 * float(v) * (1 + math.erf(float(v) / np.sqrt(2))) for v in x]
        )
    )
    a, b = tensor(x), tensor(actual)
    config = Gelu(0, ct.pointer(a), ct.pointer(b), approximate)
    assert kernels.aidget_gelu(ct.byref(config)) == 0
    np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=1e-6)


def test_opcode_ignores_python_class_metadata(monkeypatch):
    enum = type("Enum", (), {"__firstlineno__": 49, "SPLIT": 49})
    monkeypatch.setattr(tflite_model.schema, "BuiltinOperator", enum)
    monkeypatch.setattr(tflite_model, "builtin_operator_code", lambda *_: 49)
    assert tflite_model.builtin_operator_name(None, None) == "SPLIT"


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_gather_multiple_indices(kernels, axis):
    x = np.arange(3 * 4 * 5, dtype=np.float32).reshape(3, 4, 5)
    positions = np.array([2, 0, 2], dtype=np.int32)
    expected = np.take(x, positions, axis=axis)
    actual = np.full(expected.shape, np.nan, np.float32)
    a, b, c = map(tensor, (x, actual, positions))
    config = Gather(0, ct.pointer(a), ct.pointer(b), ct.pointer(c), axis + 1)
    assert kernels.aidget_gather(ct.byref(config)) == 0
    np.testing.assert_array_equal(actual, expected)


def test_allocator_offsets_are_read_by_column_name(tmp_path):
    from converter.utils.save_model_to_header import ModelHeaderGenerator

    path = tmp_path / "offsets.csv"
    path.write_text("id,lower,upper,size,lifetime_length,offset\n3,0,5,40,5,128\n")
    assert ModelHeaderGenerator._read_tensor_addresses(path) == {3: 128}


def test_standalone_weights_share_storage_without_splitting_bias_blocks():
    from io import StringIO

    from converter.utils.operator_codegen_support import OperatorCodegenSupport

    generator = OperatorCodegenSupport("test")
    output = StringIO()
    weights = np.arange(12, dtype=np.float32)
    first = generator.process_shared_weights("embedding", weights, output)
    assert (
        generator.process_shared_weights("projection", weights.copy(), output) == first
    )
    assert generator.params_offset == weights.nbytes
    bias = np.ones(3, dtype=np.float32)
    generator.process_weights("dense", bias, "bias", output)
    pointer = generator.process_weights("dense", weights, "weight", output)
    assert pointer == f"&test_params[{weights.nbytes + bias.nbytes}]"
    assert generator.params_offset == 2 * weights.nbytes + bias.nbytes


class Add(ct.Structure):
    _fields_ = [
        ("identifier", ct.c_int),
        ("input", ct.POINTER(Tensor) * 2),
        ("output", ct.POINTER(Tensor)),
        ("activation", ct.c_int8),
    ]


@pytest.mark.parametrize("other_shape", [(16, 16), (16,), (1,)])
def test_attention_mask_broadcast(kernels, other_shape):
    rng = np.random.default_rng(3)
    x = rng.normal(size=(1, 6, 16, 16)).astype(np.float32)
    y = rng.normal(size=other_shape).astype(np.float32)
    expected = x + y
    actual = np.full_like(expected, np.nan)
    a, b, c = map(tensor, (x, y, actual))
    config = Add(
        0, (ct.POINTER(Tensor) * 2)(ct.pointer(a), ct.pointer(b)), ct.pointer(c), 0
    )
    assert kernels.aidget_add(ct.byref(config)) == 0
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize(
    "shape,alpha_shape", [((1, 3, 2, 5), (1, 3, 1, 1)), ((1, 2, 5, 3), (3,))]
)
def test_prelu_broadcast(kernels, shape, alpha_shape):
    rng = np.random.default_rng(7)
    x = rng.normal(size=shape).astype(np.float32)
    alpha = rng.uniform(0.1, 0.5, size=alpha_shape).astype(np.float32)
    expected = np.where(x >= 0, x, x * alpha)
    actual = np.full_like(x, np.nan)
    a, b, c = map(tensor, (x, alpha, actual))
    config = Add(
        0, (ct.POINTER(Tensor) * 2)(ct.pointer(a), ct.pointer(b)), ct.pointer(c), 0
    )
    assert kernels.aidget_prelu(ct.byref(config)) == 0
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("axes", [(3,), (2, 3)])
def test_mean_trailing_axes(kernels, axes):
    x = np.arange(2 * 3 * 4 * 5, dtype=np.float32).reshape(2, 3, 4, 5)
    expected = x.mean(axis=axes, keepdims=True)
    actual = np.full_like(expected, np.nan)
    a, b = map(tensor, (x, actual))
    config = Gelu(0, ct.pointer(a), ct.pointer(b), 0)
    assert kernels.aidget_mean(ct.byref(config)) == 0
    np.testing.assert_array_equal(actual, expected)


def test_squared_difference_scalar_covers_all_rows(kernels):
    x = np.arange(32, dtype=np.float32).reshape(2, 4, 4)
    scalar = np.array([3.5], np.float32)
    actual = np.full_like(x, np.nan)
    a, b, c = map(tensor, (x, scalar, actual))
    config = Add(
        0, (ct.POINTER(Tensor) * 2)(ct.pointer(a), ct.pointer(b)), ct.pointer(c), 0
    )
    assert kernels.aidget_squared_difference(ct.byref(config)) == 0
    np.testing.assert_array_equal(actual, (x - scalar) ** 2)
