# Copyright (c) 2023-2026 Midea.
# SPDX-License-Identifier: Apache-2.0

"""Generated output accessors read tensor metadata in model output order."""

import shutil
import subprocess
from pathlib import Path

import pytest
from demo.create_model import create_model

from converter.pipeline import ConversionOptions, convert_model

ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.skipif(not shutil.which("cc"), reason="Native C compiler required")
@pytest.mark.parametrize("multiple_outputs, ids", [(False, [2]), (True, [0, 2])])
def test_output_tensor_id_reads_descriptors(tmp_path, multiple_outputs, ids):
    model = tmp_path / "source.tflite"
    model.write_bytes(create_model(multiple_outputs=multiple_outputs))
    generated = tmp_path / "generated"
    convert_model(ConversionOptions(model, "probe", generated))
    checks = [
        f"    if (get_probe_output_tensor_id({slot}) != {identifier}) return 1;"
        for slot, identifier in enumerate(ids)
    ]
    checks.extend(
        [
            "    if (get_probe_output_tensor_id(-1) != -1) return 2;",
            f"    if (get_probe_output_tensor_id({len(ids)}) != -1) return 3;",
            # A descriptor change must be observed rather than a separately copied ID.
            f"    probe_tensor_{ids[-1]}.identifier = 1234;",
            f"    if (get_probe_output_tensor_id({len(ids) - 1}) != 1234) return 4;",
        ]
    )
    source = tmp_path / "probe.c"
    source.write_text(
        '#include "aidget.h"\n#include "probe.h"\nint main(void) {\n'
        + "\n".join(checks)
        + "\n    return 0;\n}\n"
    )
    executable = tmp_path / "probe"
    result = subprocess.run(
        [
            "cc",
            "-O2",
            "-std=c99",
            f"-I{ROOT / 'runtime/include'}",
            f"-I{generated}",
            str(source),
            "-o",
            str(executable),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    subprocess.run([str(executable)], check=True)
