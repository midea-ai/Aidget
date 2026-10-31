# Copyright (c) 2023-2026 Midea.
# SPDX-License-Identifier: Apache-2.0

"""Test the beginner's complete workflow with a locally generated model."""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from check.tflite.consistency.results import parse_result_txt
from demo.create_model import create_model

from converter.cli import main
from converter.pipeline import ConversionOptions, convert_model

ROOT = Path(__file__).resolve().parents[2]


def test_invalid_input_does_not_create_output(tmp_path, capsys):
    output = tmp_path / "generated"
    assert (
        main([str(tmp_path / "missing.tflite"), "example", "--out-dir", str(output)])
        == 1
    )
    assert "Model file not found" in capsys.readouterr().err
    assert not output.exists()
    with pytest.raises(ValueError, match="Model name"):
        ConversionOptions("model.tflite", "../invalid")
    invalid = tmp_path / "invalid.tflite"
    invalid.write_bytes(b"not a model")
    with pytest.raises(ValueError, match="Not a TFLite"):
        convert_model(ConversionOptions(invalid, "example", output))
    assert not output.exists()


def test_unsupported_operator_fails_before_output(tmp_path, monkeypatch):
    from unittest.mock import MagicMock

    from converter.utils import tflite_model

    source = tmp_path / "source.tflite"
    source.write_bytes(create_model())
    model = MagicMock()
    model.SubgraphsLength.return_value = 1
    model.Subgraphs.return_value.OperatorsLength.return_value = 1
    model.OperatorCodes.return_value.BuiltinCode.return_value = 999
    model.OperatorCodes.return_value.DeprecatedBuiltinCode.return_value = 0
    monkeypatch.setattr(tflite_model, "load_model", lambda _: model)
    output = tmp_path / "output"
    with pytest.raises(ValueError, match="Unsupported operators"):
        convert_model(ConversionOptions(source, "example", output))
    assert not output.exists()


@pytest.mark.skipif(
    not all(shutil.which(tool) for tool in ("make", "cc", "ar")),
    reason="Native C toolchain required",
)
def test_make_demo_runs_without_downloads(tmp_path):
    result = subprocess.run(
        [
            "make",
            "demo",
            f"PYTHON={sys.executable}",
            f"BUILD_DIR={tmp_path / 'build'}",
            "CC=cc",
            "AR=ar",
            "CROSS_COMPILE=",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Output 0 (tensor 2): [2, 3, 4, 5]" in result.stdout.splitlines()
    log = tmp_path / "demo.txt"
    log.write_text(result.stdout)
    cases = parse_result_txt(log)
    assert len(cases) == 1
    assert cases[0]["tensors"][0]["values"] == [2.0, 3.0, 4.0, 5.0]
    analysis = tmp_path / "build/demo/generated/analysis/add_demo"
    assert (analysis / "tensor_lifetime_offset.csv").exists()
