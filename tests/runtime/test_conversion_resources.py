# Copyright (c) 2023-2026 Midea.
# SPDX-License-Identifier: Apache-2.0

"""Parameter placement, reduction, failure propagation and publication checks."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest
from demo.create_model import create_model

from converter.pipeline import ConversionOptions, convert_model

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("storage", ["writable", "const"])
@pytest.mark.parametrize("two_inputs", [False, True])
def test_parameters_and_report(tmp_path, storage, two_inputs):
    source = tmp_path / "model.tflite"
    source.write_bytes(create_model(two_inputs=two_inputs))
    result = convert_model(
        ConversionOptions(
            source,
            "sample",
            tmp_path / "generated",
            "greedy_esf",
            weight_storage=storage,
        )
    )
    params = result.paths.params_file.read_text()
    report = json.loads(result.paths.resource_report.read_text())
    count = 0 if two_inputs else 16
    assert report["bytes"]["parameters_total"] == count
    assert report["bytes"]["parameters_zero_initialized"] == 0
    assert report["bytes"]["parameters_readonly"] == (
        count if storage == "const" else 0
    )
    assert report["bytes"]["parameters_writable"] == (
        count if storage == "writable" else 0
    )
    assert report["bytes"][
        "ram_lower_bound"
    ] == result.tensor_memory_pool_size + result.temp_buffer_size + (
        count if storage == "writable" else 0
    )
    assert report["target_measurements"]["stack_peak_bytes"] is None
    if count:
        assert params.startswith(
            "const unsigned char" if storage == "const" else "unsigned char"
        )
    else:
        assert "params[" not in params
    if shutil.which("cc"):
        exe = tmp_path / "demo"
        subprocess.run(
            [
                "cc",
                "-O3",
                "-Iruntime/include",
                f"-I{result.paths.output_dir}",
                str(result.paths.output_dir / "sample_demo.c"),
                "runtime/src/aidget_utils.c",
                "runtime/src/operators/add.c",
                "-lm",
                "-o",
                str(exe),
            ],
            cwd=ROOT,
            check=True,
        )
        output = subprocess.check_output([str(exe)], text=True)
        assert ("[2, 2, 2, 2]" if two_inputs else "[2, 3, 4, 5]") in output


def test_generation_failure_preserves_previous_model(tmp_path, monkeypatch):
    from converter.utils import save_model_to_header

    source = tmp_path / "model.tflite"
    source.write_bytes(create_model())
    opts = ConversionOptions(source, "sample", tmp_path / "generated", "greedy_esf")
    convert_model(opts)
    before = {
        p.relative_to(opts.output_dir): p.read_bytes()
        for p in opts.output_dir.rglob("*")
        if p.is_file()
    }

    def fail(*args, **kwargs):
        Path(kwargs["header_file"]).write_text("broken")
        raise ValueError("fixture failure")

    monkeypatch.setattr(save_model_to_header, "save_model_as_header_file", fail)
    with pytest.raises(ValueError, match="fixture failure"):
        convert_model(opts)
    after = {
        p.relative_to(opts.output_dir): p.read_bytes()
        for p in opts.output_dir.rglob("*")
        if p.is_file()
    }
    assert after == before


def test_runner_propagates_kernel_failure(tmp_path):
    if not shutil.which("cc"):
        pytest.skip("C compiler required")
    source = tmp_path / "model.tflite"
    source.write_bytes(create_model())
    result = convert_model(
        ConversionOptions(source, "sample", tmp_path / "generated", "greedy_esf")
    )
    test = tmp_path / "error.c"
    test.write_text("""#include "sample.h"
int aidget_add(aidget_add_config_t *config) { (void)config; return -17; }
int main(void) { return sample_model_run() == -17 ? 0 : 1; }
""")
    exe = tmp_path / "error"
    subprocess.run(
        [
            "cc",
            "-Iruntime/include",
            f"-I{result.paths.output_dir}",
            str(test),
            "-o",
            str(exe),
        ],
        cwd=ROOT,
        check=True,
    )
    subprocess.run([str(exe)], check=True)


def test_runtime_dispatch_registry_matches_implementations():
    import re

    from converter.utils.capabilities import RUNTIME_FUNCTIONS

    implemented = set()
    for source in (ROOT / "runtime/src/operators").glob("*.c"):
        implemented.update(re.findall(r"\bint\s+(aidget_\w+)\s*\(", source.read_text()))
    assert RUNTIME_FUNCTIONS == implemented


def test_unsupported_type_and_uint8_quantize_are_rejected():
    from unittest.mock import Mock

    import tflite

    from converter.utils.capabilities import runtime_function

    model, graph, op = Mock(), Mock(), Mock()
    model.OperatorCodes.return_value.BuiltinCode.return_value = (
        tflite.BuiltinOperator.ADD
    )
    model.OperatorCodes.return_value.DeprecatedBuiltinCode.return_value = 0
    op.OutputsLength.return_value = 1
    graph.Tensors.return_value.Type.return_value = tflite.TensorType.INT64
    with pytest.raises(ValueError, match="output type"):
        runtime_function(model, graph, op)
    model.OperatorCodes.return_value.BuiltinCode.return_value = (
        tflite.BuiltinOperator.QUANTIZE
    )
    graph.Tensors.return_value.Type.return_value = tflite.TensorType.UINT8
    with pytest.raises(ValueError, match="only FLOAT32"):
        runtime_function(model, graph, op)
