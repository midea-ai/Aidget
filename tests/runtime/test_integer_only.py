# Copyright (c) 2023-2026 Midea.
# SPDX-License-Identifier: Apache-2.0

"""Pruned requantization metadata must preserve native INT8 outputs and buffers."""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import tflite
from int8_model import convolution_model

from converter.pipeline import ConversionOptions, convert_model

ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.skipif(
    not shutil.which("cc"), reason="Native compiler required"
)


@pytest.fixture(scope="module")
def native_library(tmp_path_factory):
    directory = tmp_path_factory.mktemp("integer-native")
    subprocess.run(
        ["make", "-j8", f"BUILD_DIR={directory}"],
        cwd=ROOT,
        check=True,
        stdout=subprocess.DEVNULL,
    )
    return directory / "libaidget.a"


@pytest.mark.parametrize("operator", ["CONV_2D", "DEPTHWISE_CONV_2D"])
@pytest.mark.parametrize("per_channel", [False, True])
def test_integer_only_metadata(tmp_path, native_library, operator, per_channel):
    path = tmp_path / "static.tflite"
    data = convolution_model(operator, per_channel=per_channel)
    path.write_bytes(data)
    graph = tflite.Model.GetRootAsModel(data, 0).Subgraphs(0)
    ninput = int(np.prod(graph.Tensors(graph.Inputs(0)).ShapeAsNumpy()))
    noutput = int(np.prod(graph.Tensors(graph.Outputs(0)).ShapeAsNumpy()))
    rng = np.random.default_rng(1729)
    inputs = [
        np.zeros(ninput, dtype=np.int8),
        rng.integers(-128, 128, ninput, dtype=np.int8),
    ]
    reports, outputs, packed_parameters, offsets = [], [], [], []
    for integer_only in (False, True):
        result = convert_model(
            ConversionOptions(
                path,
                "check",
                tmp_path / str(integer_only),
                "greedy_llf",
                weight_storage="const",
                integer_only=integer_only,
            )
        )
        report = json.loads(result.paths.resource_report.read_text())
        reports.append(report)
        packed_parameters.append(result.paths.params_file.read_bytes())
        offsets.append(result.paths.tensor_offsets_csv.read_bytes())
        assert report["quantization_parameters"] == (
            "integer_only" if integer_only else "dual"
        )
        n = result.tensor_memory_pool_size
        source = tmp_path / "run.c"
        source.write_text(f"""#include <stdio.h>
#include <string.h>
#include "check.h"
static _Alignas(16) unsigned char arena[{n}+32];
int main(int argc, char **argv) {{
    memset(arena, 0xa5, sizeof(arena));
    aidget_memory_pool_t m = {{arena + 16, NULL}};
    check_address_initialize(m);
    FILE *f = fopen(argv[1], "rb");
    fread(get_check_input(m, 0), 1, {ninput}, f); fclose(f);
    if (check_model_run()) return 2;
    for (int i=0; i<16; ++i) if (arena[i]!=0xa5 || arena[{n}+16+i]!=0xa5) return 3;
    f = fopen(argv[2], "wb"); fwrite(get_check_output(m, 0), 1, {noutput}, f); fclose(f);
    return 0;
}}""")
        exe = tmp_path / "run"
        command = [
            "cc",
            "-O3",
            "-DUSE_TENSORFLOW_ROUNDING",
            "-Iruntime/include",
            f"-I{result.paths.output_dir}",
            str(source),
            str(native_library),
            "-lm",
            "-o",
            str(exe),
        ]
        subprocess.run(command, cwd=ROOT, check=True)
        if integer_only:
            mismatch = subprocess.run(
                [x for x in command if x != "-DUSE_TENSORFLOW_ROUNDING"],
                check=False,
                cwd=ROOT,
                capture_output=True,
            )
            assert mismatch.returncode != 0
            assert b"This model requires USE_TENSORFLOW_ROUNDING" in mismatch.stderr
        actual = []
        for values in inputs:
            values.tofile(tmp_path / "input")
            subprocess.run(
                [str(exe), str(tmp_path / "input"), str(tmp_path / "output")],
                check=True,
            )
            actual.append((tmp_path / "output").read_bytes())
        outputs.append(actual)
    assert outputs[0] == outputs[1]
    assert packed_parameters[0] == packed_parameters[1]
    assert offsets[0] == offsets[1]
    baseline, pruned = reports
    removed = sum(
        a["bytes"] for a in baseline["auxiliary_parameters"] if a["dtype"] == "float"
    )
    assert removed > 0
    assert (
        pruned["bytes"]["parameters_total"]
        == baseline["bytes"]["parameters_total"] - removed
    )
    for key in (
        "activation_arena",
        "scratch",
        "parameters_packed",
        "parameters_auxiliary_writable",
    ):
        assert pruned["bytes"][key] == baseline["bytes"][key]
    assert all(a["dtype"] != "float" for a in pruned["auxiliary_parameters"])


@pytest.mark.parametrize("external", [False, True])
def test_integer_only_keeps_required_hybrid_scales(tmp_path, external):
    from test_scratch_planning import test_workspace_contract as check_workspace

    # A mixed graph can still need floating dequantization scales. Pruning must
    # only remove the redundant bias_scale arrays of integer Conv/Depthwise.
    check_workspace(
        tmp_path,
        external,
        "hybrid",
        channels=2,
        outputs=5,
        pack4=False,
        integer_only=True,
    )
