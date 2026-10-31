# Copyright (c) 2023-2026 Midea.
# SPDX-License-Identifier: Apache-2.0

"""External configuration cannot select executable code for these subprocesses."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from converter.utils import tensor_address_allocation as allocation

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("override", ["absolute", "traversal", "empty", "shell"])
def test_minimalloc_ignores_executable_override(tmp_path, monkeypatch, override):
    values = {
        "absolute": str(tmp_path / "untrusted-runner"),
        "traversal": "../../untrusted-runner",
        "empty": "",
        "shell": "sh -c 'exit 17'",
    }
    monkeypatch.setenv("AIDGET_MINIMALLOC_EXECUTABLE", values[override])
    source, output = tmp_path / "input.csv", tmp_path / "output.csv"
    source.write_text("id,lower,upper,size\n0,0,1,16\n")
    calls = []

    def run(args, **kwargs):
        calls.append((args, kwargs))
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr(allocation.subprocess, "run", run)
    assert allocation.BinPacking(source, output).run_minimalloc()
    assert len(calls) == 1
    args, options = calls[0]
    assert args[0] == str(ROOT / "build/minimalloc-official/minimalloc")
    assert not options.get("shell", False)


@pytest.mark.parametrize("returncode", [0, 1])
def test_minimalloc_keeps_filenames_as_data(tmp_path, monkeypatch, returncode):
    source = tmp_path / "input.csv"
    output = tmp_path / "--output=offsets ; $(echo unexpected) ' spaced.csv"
    source.write_bytes(b"id,lower,upper,size\r\n0,0,1,16\r\n")
    normalized = output.with_suffix(".minimalloc-input.csv")

    def run(args, **kwargs):
        assert isinstance(args, list) and len(args) == 7
        assert args[1:5] == [
            "--capacity=100000000",
            "--minimize_capacity",
            "--timeout=30s",
            "--validate",
        ]
        assert args[5:] == [f"--input={normalized}", f"--output={output}"]
        assert not kwargs.get("shell", False)
        assert b"\r" not in normalized.read_bytes()
        return SimpleNamespace(returncode=returncode, stderr="solver failed")

    monkeypatch.setattr(allocation.subprocess, "run", run)
    assert allocation.BinPacking(source, output).run_minimalloc() is (returncode == 0)


@pytest.mark.parametrize("override", ["external-source", "compiler-option"])
def test_conv_kernel_ignores_source_override(
    tmp_path, tmp_path_factory, monkeypatch, override
):
    import test_conv_fp32 as conv_tests

    external = tmp_path / "external.c"
    external.write_text('#error "Environment selected external source"\n')
    value = str(external) if override == "external-source" else "-fnot-a-valid-option"
    monkeypatch.setenv("AIDGET_CONV_TEST_SOURCE", value)
    call, pack, direct = conv_tests.kernel.__wrapped__(
        tmp_path_factory, SimpleNamespace(param=(1, 1, 0, "-O3"))
    )
    assert callable(call) and pack == 1 and direct == 1
