# Copyright (c) 2023-2026 Midea.
# SPDX-License-Identifier: Apache-2.0

"""Spatial and trailing reductions plus HardSwish, without workspace allocation."""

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
    ]


@pytest.fixture(scope="module", params=["-Os", "-O3"])
def kernels(request, tmp_path_factory):
    path = tmp_path_factory.mktemp("classic") / "kernels.so"
    subprocess.run(
        [
            "cc",
            "-shared",
            "-fPIC",
            request.param,
            "-ffp-contract=off",
            "-Iruntime/include",
            "runtime/src/operators/mean.c",
            "runtime/src/operators/mean_spatial.c",
            "runtime/src/operators/hard_swish.c",
            "runtime/src/aidget_utils.c",
            "runtime/src/common/common.c",
            "-lm",
            "-o",
            str(path),
        ],
        cwd=ROOT,
        check=True,
    )
    return ct.CDLL(str(path))


@pytest.mark.parametrize("shape", [(1, 1, 1, 1), (2, 3, 5, 7), (1, 7, 9, 16)])
def test_means(kernels, shape):
    x = np.random.default_rng(21).normal(size=shape).astype("float32")
    for name, expected in [
        ("aidget_mean_spatial", x.mean(axis=(1, 2), keepdims=True)),
        ("aidget_mean", x.mean(axis=(2, 3), keepdims=True)),
    ]:
        y = np.zeros_like(expected)
        a = Tensor(0, (ct.c_int * 4)(*shape), x.ctypes.data)
        b = Tensor(1, (ct.c_int * 4)(*y.shape), y.ctypes.data)
        c = Config(0, ct.pointer(a), ct.pointer(b))
        f = getattr(kernels, name)
        f.argtypes = [ct.POINTER(Config)]
        assert f(ct.byref(c)) == 0
        np.testing.assert_allclose(y, expected, rtol=2e-6, atol=2e-7)


def test_hard_swish(kernels):
    x = np.array(
        [-100, -3.00001, -3, -2.99999, -1, 0, 1, 2.99999, 3, 3.00001, 100],
        dtype="float32",
    ).reshape(1, 1, 1, -1)
    y = np.zeros_like(x)
    a = Tensor(0, (ct.c_int * 4)(*x.shape), x.ctypes.data)
    b = Tensor(1, (ct.c_int * 4)(*y.shape), y.ctypes.data)
    c = Config(0, ct.pointer(a), ct.pointer(b))
    f = kernels.aidget_hard_swish
    f.argtypes = [ct.POINTER(Config)]
    assert f(ct.byref(c)) == 0
    np.testing.assert_allclose(y, x * np.clip(x + 3, 0, 6) / 6, rtol=2e-7, atol=1e-7)
