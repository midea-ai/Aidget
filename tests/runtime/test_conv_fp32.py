# Copyright (c) 2023-2026 Midea.
# SPDX-License-Identifier: Apache-2.0

"""Packed/fused/direct Conv kernels against an independent ordered reduction."""

import ctypes as ct
import subprocess
from pathlib import Path

import numpy as np
import pytest
from test_depthwise_fp32 import Matrix, Tensor

ROOT = Path(__file__).resolve().parents[2]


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
        ("weight_scales", ct.c_void_p),
        ("filter_zero_point", ct.c_int32),
        ("per_tensor", ct.c_int8),
        ("hybrid", ct.c_bool),
        ("bias", ct.c_bool),
        ("reordering", ct.c_bool),
        ("activation", ct.c_int8),
    ]


@pytest.fixture(
    scope="module",
    params=[
        (p, d, r, opt)
        for p, d, r in [(0, 0, 0), (1, 0, 0), (1, 1, 0), (1, 1, 1)]
        for opt in ("-Os", "-O3")
    ],
)
def kernel(tmp_path_factory, request):
    pack, direct, row2, optimization = request.param
    path = tmp_path_factory.mktemp("conv") / "kernel.so"
    subprocess.run(
        [
            "cc",
            "-shared",
            "-fPIC",
            optimization,
            "-ffp-contract=off",
            f"-DAIDGET_CONV_PACK4={pack}",
            f"-DAIDGET_CONV_DIRECT={direct}",
            f"-DAIDGET_CONV_ROW2={row2}",
            "-Iruntime/include",
            "runtime/src/operators/conv_2d.c",
            "runtime/src/common/common.c",
            "runtime/src/aidget_utils.c",
            "-lm",
            "-o",
            str(path),
        ],
        cwd=ROOT,
        shell=False,
        check=True,
    )
    lib = ct.CDLL(str(path))
    lib.aidget_conv_2d.argtypes = [ct.POINTER(Config)]
    return lib.aidget_conv_2d, pack, direct


@pytest.mark.parametrize("outputs", [1, 3, 4, 5, 8, 11])
@pytest.mark.parametrize("activation", [0, 1, 3])
@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize(
    "batch,width,channels,kh,kw,stride,dilation,padding",
    [
        (1, 7, 3, 3, 3, 1, 1, 1),
        (2, 6, 2, 2, 3, 2, 1, 0),
        (2, 7, 1, 3, 2, 1, 2, 2),
        (2, 3, 3, 1, 1, 1, 1, 0),
    ],
)
def test_conv(
    kernel,
    outputs,
    activation,
    bias,
    batch,
    width,
    channels,
    kh,
    kw,
    stride,
    dilation,
    padding,
):
    call, pack4, direct = kernel
    h = 5
    oh = (h + 2 * padding - dilation * (kh - 1) - 1) // stride + 1
    ow = (width + 2 * padding - dilation * (kw - 1) - 1) // stride + 1
    rng = np.random.default_rng(20261020)
    x = (rng.normal(size=(batch, h, width, channels)) * 4).astype(np.float32)
    w = rng.normal(size=(outputs, kh, kw, channels)).astype(np.float32)
    bias_values = (
        rng.normal(size=outputs).astype(np.float32)
        if bias
        else np.zeros(outputs, np.float32)
    )
    if pack4:
        rows = w.reshape(outputs, -1)
        full = outputs // 4 * 4
        values = np.concatenate(
            (
                rows[:full].reshape(-1, 4, rows.shape[1]).transpose(0, 2, 1).ravel(),
                rows[full:].ravel(),
            )
        )
    else:
        values = w.ravel()
    params = np.concatenate((bias_values, values)) if bias else values
    guard = np.full(batch * oh * ow * outputs + 8, 12345, np.float32)
    y = guard[4:-4].reshape(batch, oh, ow, outputs)
    scratch = np.full(4 * kh * kw * channels + 8, 12345, np.float32)
    inp = Tensor(0, (ct.c_int * 4)(*x.shape), x.ctypes.data)
    out = Tensor(1, (ct.c_int * 4)(*y.shape), y.ctypes.data)
    cfg = Config(
        0,
        ct.pointer(inp),
        ct.pointer(out),
        params.ctypes.data,
        scratch[4:-4].ctypes.data,
        Matrix(kh, kw),
        Matrix(stride, stride),
        Matrix(dilation, dilation),
        Matrix(padding, padding),
        None,
        0,
        0,
        False,
        bias,
        False,
        activation,
    )
    assert call(ct.byref(cfg)) == 0
    expected = np.broadcast_to(bias_values, y.shape).copy()
    for yy in range(oh):
        for xx in range(ow):
            for fy in range(kh):
                iy = yy * stride - padding + fy * dilation
                for fx in range(kw):
                    ix = xx * stride - padding + fx * dilation
                    if 0 <= iy < h and 0 <= ix < width:
                        for ic in range(channels):
                            expected[:, yy, xx, :] += (
                                x[:, iy, ix, ic, None] * w[None, :, fy, fx, ic]
                            )
    if activation:
        expected[expected < 0] = 0
    if activation == 3:
        expected[expected > 6] = 6
    np.testing.assert_array_equal(y, expected)
    for region in (guard, scratch):
        np.testing.assert_array_equal(region[:4], 12345)
        np.testing.assert_array_equal(region[-4:], 12345)
    if direct:
        np.testing.assert_array_equal(scratch, 12345)


def test_row2_requires_direct(tmp_path):
    result = subprocess.run(
        [
            "cc",
            "-DAIDGET_CONV_ROW2=1",
            "-Iruntime/include",
            "-c",
            "runtime/src/operators/conv_2d.c",
            "-o",
            str(tmp_path / "bad.o"),
        ],
        check=False,
        cwd=ROOT,
        capture_output=True,
    )
    assert result.returncode != 0
    assert b"CONV_ROW2 requires CONV_DIRECT" in result.stderr


@pytest.mark.parametrize("activation", [1, 3])
@pytest.mark.parametrize("direct", [False, True])
@pytest.mark.parametrize("route", ["float", "hybrid", "expanded-channel"])
def test_fused_activation_matches_litert(tmp_path, activation, direct, route):
    from test_scratch_planning import test_workspace_contract as check_workspace

    check_workspace(
        tmp_path,
        False,
        route,
        channels=2,
        outputs=5,
        pack4=True,
        direct=direct,
        activation=activation,
    )
