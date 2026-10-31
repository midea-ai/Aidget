# Copyright (c) 2023-2026 Midea.
# SPDX-License-Identifier: Apache-2.0

"""Environment variables must not redirect backend tests to external sources."""

import runpy
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    "module,variable,directory,symbol",
    [
        ("test_esp_nn.py", "ESP_NN_PATH", "esp-nn", "NN"),
        ("test_cmsis_nn.py", "CMSIS_NN_PATH", "CMSIS-NN", "CMSIS"),
    ],
)
@pytest.mark.parametrize("override", ["absolute", "traversal", "empty"])
def test_backend_source_cannot_be_redirected(
    tmp_path, monkeypatch, module, variable, directory, symbol, override
):
    external = tmp_path / "external-checkout"
    external.mkdir()
    values = {
        "absolute": str(external),
        "traversal": "../../external-checkout",
        "empty": "",
    }
    monkeypatch.setenv(variable, values[override])
    monkeypatch.syspath_prepend(str(ROOT / "tests/runtime"))
    namespace = runpy.run_path(str(ROOT / "tests/runtime" / module))
    assert namespace[symbol] == ROOT / "third_party" / directory
