# Copyright (c) 2023-2026 Midea.
# SPDX-License-Identifier: Apache-2.0

"""Exercise hot paths against independent scalar references and buffer guards."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.skipif(not shutil.which("cc"), reason="Native C compiler required")
@pytest.mark.parametrize("optimization", ["-O3", "-Os"])
def test_dense_and_convolution_reference(tmp_path, optimization):
    sources = [
        "tests/runtime/fixtures/dense_conv.c",
        "runtime/src/aidget_utils.c",
        "runtime/src/common/common.c",
        "runtime/src/operators/fully_connected.c",
        "runtime/src/operators/conv_2d.c",
    ]
    executable = tmp_path / "reference"
    result = subprocess.run(
        [
            "cc",
            "-std=c99",
            optimization,
            "-DUSE_TENSORFLOW_ROUNDING",
            "-DUSE_FAST_EXP",
            *(["-DAIDGET_OPT_SPEED=1"] if optimization == "-O3" else []),
            "-Iruntime/include",
            *sources,
            "-lm",
            "-o",
            str(executable),
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    subprocess.run([str(executable)], check=True)


@pytest.mark.skipif(not shutil.which("cc"), reason="Native C compiler required")
@pytest.mark.parametrize("rounding", [[], ["-DUSE_TENSORFLOW_ROUNDING"]])
@pytest.mark.parametrize("optimization", ["-Os", "-O3"])
def test_depthwise_quantized_activation_limits(tmp_path, rounding, optimization):
    exe = tmp_path / "depthwise"
    subprocess.run(
        [
            "cc",
            optimization,
            *(["-DAIDGET_OPT_SPEED=1"] if optimization == "-O3" else []),
            "-Iruntime/include",
            *rounding,
            "tests/runtime/fixtures/depthwise_activation.c",
            "runtime/src/operators/depthwise_conv_2d_q.c",
            "runtime/src/operators/conv_2d_q.c",
            "runtime/src/aidget_utils.c",
            "runtime/src/common/common.c",
            "-lm",
            "-o",
            str(exe),
        ],
        cwd=ROOT,
        check=True,
    )
    subprocess.run([str(exe)], check=True)


@pytest.mark.parametrize("profile", ["-Oz", "-O3"])
@pytest.mark.parametrize("rounding", [[], ["-DUSE_TENSORFLOW_ROUNDING"]])
def test_quantized_dense_correction_and_fallback(tmp_path, profile, rounding):
    if not shutil.which("cc"):
        pytest.skip("Native C compiler required")
    exe = tmp_path / "dense_q"
    subprocess.run(
        [
            "cc",
            "-std=c11",
            profile,
            *rounding,
            *(["-DAIDGET_OPT_SPEED=1"] if profile == "-O3" else []),
            "-Iruntime/include",
            "tests/runtime/fixtures/fully_connected_q.c",
            "runtime/src/operators/fully_connected_q.c",
            "runtime/src/aidget_utils.c",
            "-lm",
            "-o",
            str(exe),
        ],
        cwd=ROOT,
        check=True,
    )
    subprocess.run([str(exe)], check=True)
