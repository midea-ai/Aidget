# Copyright (c) 2023-2026 Midea.
# SPDX-License-Identifier: Apache-2.0

"""Depthwise channel blocking: borders, tails, dilation, multiplier and batch."""

import ctypes as ct
import subprocess
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]


class Tensor(ct.Structure):
    _fields_ = [("id", ct.c_int), ("shape", ct.c_int * 4), ("data", ct.c_void_p)]


class Matrix(ct.Structure):
    _fields_ = [("h", ct.c_int), ("w", ct.c_int)]


class Config(ct.Structure):
    _fields_ = [
        ("id", ct.c_int),
        ("input", ct.POINTER(Tensor)),
        ("output", ct.POINTER(Tensor)),
        ("weights", ct.c_void_p),
        ("scratch", ct.c_void_p),
        ("kernel", Matrix),
        ("stride", Matrix),
        ("dilation", Matrix),
        ("padding", Matrix),
        ("multiplier", ct.c_int8),
        ("bias", ct.c_bool),
        ("activation", ct.c_int8),
    ]


@pytest.fixture(scope="module", params=[0, 1])
def kernel(tmp_path_factory, request):
    path = tmp_path_factory.mktemp("depthwise") / "kernel.so"
    subprocess.run(
        [
            "cc",
            "-shared",
            "-fPIC",
            "-O3" if request.param else "-Os",
            "-ffp-contract=off",
            f"-DAIDGET_OPT_SPEED={request.param}",
            "-Iruntime/include",
            "runtime/src/operators/depthwise_conv_2d.c",
            "-o",
            str(path),
        ],
        cwd=ROOT,
        check=True,
    )
    lib = ct.CDLL(str(path))
    lib.aidget_depthwise_conv_2d.argtypes = [ct.POINTER(Config)]
    return lib.aidget_depthwise_conv_2d


@pytest.mark.parametrize("channels", [1, 3, 4, 5, 8, 13])
@pytest.mark.parametrize("activation", [0, 1, 3])
@pytest.mark.parametrize(
    "batch,multiplier,stride,dilation,padding",
    [(1, 1, 1, 1, 1), (2, 1, 2, 1, 0), (2, 2, 1, 2, 2), (1, 1, 1, 2, 3)],
)
@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("filter_shape", [(1, 1), (2, 3), (3, 3)])
def test_depthwise(
    kernel,
    channels,
    activation,
    batch,
    multiplier,
    stride,
    dilation,
    padding,
    bias,
    filter_shape,
):
    rng = np.random.default_rng(5)
    h, w = 5, 4
    kh, kw = filter_shape
    oh = (h + 2 * padding - dilation * (kh - 1) - 1) // stride + 1
    ow = (w + 2 * padding - dilation * (kw - 1) - 1) // stride + 1
    oc = channels * multiplier
    x = rng.normal(size=(batch, h, w, channels)).astype(np.float32)
    weights = rng.normal(size=(kh, kw, oc)).astype(np.float32)
    biases = (
        rng.normal(size=oc).astype(np.float32) if bias else np.zeros(oc, np.float32)
    )
    packed = np.concatenate([biases, weights.ravel()]) if bias else weights.ravel()
    guard = np.full(batch * oh * ow * oc + 8, 12345, np.float32)
    y = guard[4:-4].reshape(batch, oh, ow, oc)
    ti = Tensor(0, (ct.c_int * 4)(*x.shape), x.ctypes.data)
    to = Tensor(1, (ct.c_int * 4)(*y.shape), y.ctypes.data)
    cfg = Config(
        0,
        ct.pointer(ti),
        ct.pointer(to),
        packed.ctypes.data,
        None,
        Matrix(kh, kw),
        Matrix(stride, stride),
        Matrix(dilation, dilation),
        Matrix(padding, padding),
        multiplier,
        bias,
        activation,
    )
    assert kernel(ct.byref(cfg)) == 0
    expected = np.zeros_like(y)
    for by in range(oh):
        for bx in range(ow):
            for ky in range(kh):
                iy = by * stride - padding + ky * dilation
                for kx in range(kw):
                    ix = bx * stride - padding + kx * dilation
                    if 0 <= iy < h and 0 <= ix < w:
                        expected[:, by, bx, :] += (
                            np.repeat(x[:, iy, ix, :], multiplier, axis=-1)
                            * weights[ky, kx, :]
                        )
    expected += biases
    if activation:
        np.maximum(expected, 0, out=expected)
    if activation == 3:
        np.minimum(expected, 6, out=expected)
    np.testing.assert_array_equal(y, expected)
    np.testing.assert_array_equal(guard[:4], 12345)
    np.testing.assert_array_equal(guard[-4:], 12345)
