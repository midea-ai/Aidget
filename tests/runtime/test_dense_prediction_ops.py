# Copyright (c) 2023-2026 Midea.
# SPDX-License-Identifier: Apache-2.0

"""FP32 resize coordinate modes against TensorFlow, plus unary negation."""

import ctypes as ct
import subprocess
from pathlib import Path

import numpy as np
import pytest
from test_depthwise_fp32 import Tensor

ROOT = Path(__file__).resolve().parents[2]


class Config(ct.Structure):
    _fields_ = [
        ("id", ct.c_int),
        ("input", ct.POINTER(Tensor)),
        ("output", ct.POINTER(Tensor)),
        ("align", ct.c_bool),
        ("half", ct.c_bool),
    ]


@pytest.fixture(scope="module", params=["-Os", "-O3"])
def kernel(request, tmp_path_factory):
    p = tmp_path_factory.mktemp("resize") / "kernel.so"
    subprocess.run(
        [
            "cc",
            "-shared",
            "-fPIC",
            request.param,
            "-ffp-contract=off",
            "-Iruntime/include",
            "runtime/src/operators/resize_bilinear.c",
            "runtime/src/operators/neg.c",
            "runtime/src/aidget_utils.c",
            "runtime/src/common/common.c",
            "-lm",
            "-o",
            str(p),
        ],
        cwd=ROOT,
        check=True,
    )
    return ct.CDLL(str(p))


@pytest.mark.parametrize(
    "shape,size",
    [
        ((2, 3, 5, 7), (7, 9)),
        ((1, 7, 9, 2), (3, 4)),
        ((1, 1, 1, 3), (5, 7)),
        ((1, 5, 7, 1), (1, 1)),
    ],
)
@pytest.mark.parametrize("align,half", [(False, False), (True, False), (False, True)])
def test_resize(kernel, shape, size, align, half):
    tf = pytest.importorskip("tensorflow")

    x = np.random.default_rng(31).normal(size=shape).astype("float32")
    expected = tf.raw_ops.ResizeBilinear(
        images=x, size=size, align_corners=align, half_pixel_centers=half
    ).numpy()
    y = np.zeros_like(expected)
    a = Tensor(0, (ct.c_int * 4)(*shape), x.ctypes.data)
    b = Tensor(1, (ct.c_int * 4)(*y.shape), y.ctypes.data)
    c = Config(0, ct.pointer(a), ct.pointer(b), align, half)
    f = kernel.aidget_resize_bilinear
    f.argtypes = [ct.POINTER(Config)]
    assert f(ct.byref(c)) == 0
    np.testing.assert_allclose(y, expected, atol=5e-7, rtol=3e-6)


def test_neg(kernel):
    x = np.array([-100.0, -1.0, -0.0, 0.0, 1.0, 100.0], dtype="float32").reshape(
        1, 1, 2, 3
    )
    y = np.zeros_like(x)
    a = Tensor(0, (ct.c_int * 4)(*x.shape), x.ctypes.data)
    b = Tensor(1, (ct.c_int * 4)(*y.shape), y.ctypes.data)
    c = Config(0, ct.pointer(a), ct.pointer(b), False, False)
    f = kernel.aidget_neg
    f.argtypes = [ct.POINTER(Config)]
    assert f(ct.byref(c)) == 0
    np.testing.assert_array_equal(y, -x)
    np.testing.assert_array_equal(np.signbit(y), np.signbit(-x))
