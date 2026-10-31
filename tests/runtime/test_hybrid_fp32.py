# Copyright (c) 2023-2026 Midea.
# SPDX-License-Identifier: Apache-2.0

"""Hybrid expansion validation and non-hybrid/default compatibility."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from demo.create_model import create_model

from converter.cli import create_parser
from converter.pipeline import ConversionOptions, convert_model
from converter.utils.hybrid import expand_conv_weights


def test_default_and_non_hybrid_unchanged(tmp_path):
    source = tmp_path / "add.tflite"
    source.write_bytes(create_model())
    assert not create_parser().parse_args([str(source), "net"]).hybrid_fp32
    assert create_parser().parse_args([str(source), "net", "--hybrid-fp32"]).hybrid_fp32
    outputs = [
        convert_model(
            ConversionOptions(source, "net", tmp_path / str(flag), hybrid_fp32=flag)
        )
        for flag in [False, True]
    ]
    for field in ["header_file", "params_file", "tensor_offsets_csv"]:
        assert (
            getattr(outputs[0].paths, field).read_bytes()
            == getattr(outputs[1].paths, field).read_bytes()
        )


@pytest.mark.parametrize(
    "scales,zeros,axis",
    [
        ([], [], 0),
        ([0], [0], 0),
        ([float("nan")], [0], 0),
        ([1, 2], [0, 0], 1),
        ([1, 2, 3], [0], 0),
    ],
)
def test_reject_invalid_quantization(scales, zeros, axis):
    quant = SimpleNamespace(
        ScaleAsNumpy=lambda: np.array(scales),
        ZeroPointAsNumpy=lambda: np.array(zeros),
        ScaleLength=lambda: len(scales),
        ZeroPointLength=lambda: len(zeros),
        QuantizedDimension=lambda: axis,
    )
    tensor = SimpleNamespace(
        ShapeAsNumpy=lambda: np.array([2, 1, 1, 1]), Quantization=lambda: quant
    )
    with pytest.raises(ValueError, match="quantization"):
        expand_conv_weights(np.array([1, 2], dtype=np.int8), tensor)


def test_packing_rejects_neon_and_mismatched_build(tmp_path):
    import subprocess

    with pytest.raises(ValueError, match="different weight layouts"):
        ConversionOptions(tmp_path / "unused.tflite", "net", neon=True, conv_pack4=True)
    source = tmp_path / "add.tflite"
    source.write_bytes(create_model())
    result = convert_model(
        ConversionOptions(source, "net", tmp_path / "generated", conv_pack4=True)
    )
    root = Path(__file__).resolve().parents[2]
    command = [
        "cc",
        "-fsyntax-only",
        "-x",
        "c",
        "-I" + str(root / "runtime/include"),
        "-I" + str(result.paths.output_dir),
        str(result.paths.header_file),
    ]
    mismatch = subprocess.run(command, check=False, capture_output=True, text=True)
    assert mismatch.returncode != 0
    assert "weight layout does not match" in mismatch.stderr
    subprocess.run([*command, "-DAIDGET_CONV_PACK4=1"], check=True)
