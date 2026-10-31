# Copyright (c) 2023-2026 Midea.
# SPDX-License-Identifier: Apache-2.0

"""Memory reuse compares the same planned blocks, excluding other RAM consumers."""

import csv
import json
from pathlib import Path

import pytest

from converter.pipeline import ConversionOptions, convert_model
from converter.utils.resource_report import memory_reuse_summary

ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize(
    "sizes, arena, saved, percent",
    [
        ([16, 32, 8], 32, 24, 100 * 24 / 56),
        ([16, 32], 48, 0, 0),
        ([16], 32, -16, -100),
        ([], 0, 0, None),
    ],
)
def test_reuse_accounting(sizes, arena, saved, percent):
    report = memory_reuse_summary(sizes, arena)
    assert report["without_reuse_bytes"] == sum(sizes)
    assert report["with_reuse_bytes"] == arena
    assert report["saved_bytes"] == saved
    assert (
        report["saved_percent"] == pytest.approx(percent)
        if percent is not None
        else report["saved_percent"] is None
    )


@pytest.mark.parametrize("external", [False, True])
def test_converter_reports_planned_pool_only(tmp_path, external):
    result = convert_model(
        ConversionOptions(
            ROOT / "examples/mnist/lenet5_random.tflite",
            "sample",
            tmp_path,
            external_scratch=external,
            conv_pack4=True,
        )
    )
    report = json.loads(result.paths.resource_report.read_text())
    with result.paths.tensor_offsets_csv.open(newline="") as file:
        rows = list(csv.DictReader(file))
    baseline = sum(int(row["size"]) for row in rows)
    peak = max(int(row["offset"]) + int(row["size"]) for row in rows)
    comparison = report["memory_reuse"]
    assert comparison["scope"] == "activation_arena"
    assert (
        comparison["without_reuse_bytes"] == baseline == (62544 if external else 66960)
    )
    assert comparison["with_reuse_bytes"] == peak == report["bytes"]["activation_arena"]
    assert comparison["saved_bytes"] == baseline - peak
    assert comparison["saved_percent"] == pytest.approx(
        100 * (baseline - peak) / baseline
    )
    assert report["bytes"]["parameters_writable"] > baseline
    assert (
        report["bytes"]["scratch"] > 0 if external else report["bytes"]["scratch"] == 0
    )
    if not external:
        assert peak == 37632
        assert comparison["saved_bytes"] == 29328
