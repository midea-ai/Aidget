# Copyright (c) 2023-2026 Midea.
# SPDX-License-Identifier: Apache-2.0

"""Regression checks for result parsing and model-independent validation."""

import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from check.tflite.consistency.results import load_result, parse_result_txt
from check.tflite.consistency.validation import (
    input_values,
    max_difference,
    perform_inference,
)


@pytest.mark.parametrize(
    "output_lines",
    [
        ("output identifier[2]1 2", "output identifier[3]3 4", "output identifier[2]5 6"),
        ("Output 0 (tensor 2): [1, 2]", "Output 1 (tensor 3): [3, 4]", "Output 0 (tensor 2): [5, 6]"),
    ],
    ids=["legacy", "readable"],
)
def test_log_roundtrip_preserves_repeated_models_and_multiple_outputs(tmp_path, output_lines):
    log = tmp_path / "result.txt"
    log.write_text(
        "[prefix] [tflite model] model.tflite\n"
        f"{output_lines[0]}\n{output_lines[1]}\n"
        f"[tflite model] model.tflite\n{output_lines[2]}\n"
    )
    cases = parse_result_txt(log)
    assert len(cases) == 2
    assert cases[0]["tflite_model"] == "model.tflite"
    assert [t["index"] for t in cases[0]["tensors"]] == [2, 3]
    assert all(t["is_output"] for case in cases for t in case["tensors"])
    assert [t["values"] for case in cases for t in case["tensors"]] == [[1, 2], [3, 4], [5, 6]]
    path = tmp_path / "result.json"
    path.write_text(json.dumps({"cases": cases}))
    assert load_result(path) == cases


@pytest.mark.parametrize(
    "values,expected",
    [("-1.25, 3e-09, 2E+04", [-1.25, 3e-9, 20000]), ("42", [42]), ("", [])],
)
def test_readable_log_values_with_prefix(tmp_path, values, expected):
    log = tmp_path / "result.txt"
    log.write_text(
        "[tflite model] model.tflite\n"
        f"[device] Output 0 (tensor 27): [{values}]\n"
    )
    assert parse_result_txt(log)[0]["tensors"] == [
        {"index": 27, "is_output": True, "values": expected}
    ]


@pytest.mark.parametrize("dtype", [np.float32, np.int32, np.int64, np.int8, np.uint8])
def test_ones_preserves_input_dtype(dtype):
    actual = input_values([1, 4], dtype, "ones")
    assert actual.dtype == dtype
    np.testing.assert_array_equal(actual, np.ones((1, 4)))


def test_linear_input_has_no_model_specific_override():
    actual = input_values([1, 100], np.float32, "linear")
    assert actual[0, 0] == np.float32(0.0001)
    assert actual[0, -1] == np.float32(0.01)


@pytest.mark.parametrize(
    "actual,expected", [([1, 2], [1]), ([], []), ([np.nan], [0]), ([0], [np.inf])]
)
def test_invalid_comparisons_fail_instead_of_broadcasting(actual, expected):
    with pytest.raises(ValueError):
        max_difference(actual, expected)


def test_multi_output_uses_requested_indices_and_invokes_once(monkeypatch):
    class Interpreter:
        calls = 0

        def __init__(self, **kwargs):
            assert kwargs["experimental_preserve_all_tensors"] is False

        def allocate_tensors(self):
            pass

        def get_input_details(self):
            return [{"index": 0, "shape": [1], "dtype": np.int32}]

        def set_tensor(self, index, value):
            assert index == 0 and value.dtype == np.int32

        def invoke(self):
            Interpreter.calls += 1

        def get_output_details(self):
            return [{"index": 2}, {"index": 3}]

        def get_tensor(self, index):
            return np.array([index], dtype=np.int8)

    monkeypatch.setitem(
        sys.modules,
        "tensorflow",
        SimpleNamespace(lite=SimpleNamespace(Interpreter=Interpreter)),
    )
    tensors = [{"index": i, "is_output": True} for i in (3, 2)]
    actual = perform_inference("unused.tflite", tensors)
    assert [int(value[0]) for value in actual] == [3, 2]
    assert Interpreter.calls == 1
