# Copyright (c) 2023-2026 Midea.
# SPDX-License-Identifier: Apache-2.0

"""Capacity-objective regression and safe fallback, without model weights."""

import sys
from pathlib import Path

import pytest
from converter.utils import minimalloc_planner as policy

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "third_party/minimalloc"))
from minimalloc import Solution, Solver, SolverParams, from_csv  # noqa: E402


def test_xception_first_feasible_is_not_minimum():
    fixture = (
        Path(__file__).resolve().parents[1] / "fixtures/xception_tensor_lifetimes.csv"
    )
    problem = from_csv(fixture.read_text())
    problem.capacity = 100_000_000
    incumbent = Solver(SolverParams()).solve(problem)
    assert policy.checked_height(problem, incumbent) == 30_463_232
    solution, report = policy.optimize(problem, incumbent=incumbent, timeout=3)
    assert policy.checked_height(problem, solution) == 27_659_520
    assert report["at_lower_bound"]
    assert problem.capacity == 100_000_000  # host policy must not mutate callers
    assert incumbent.offsets != solution.offsets


def test_equal_extent_retains_exact_incumbent_offsets():
    problem = from_csv("id,lower,upper,size\na,0,1,16\nb,1,2,16\n")
    problem.capacity = 64
    incumbent = Solution([0, 0])
    solution, report = policy.optimize(problem, incumbent=incumbent)
    assert solution.offsets == incumbent.offsets
    assert report["probes"] == []


def test_unknown_probe_retains_valid_incumbent(monkeypatch):
    class UnknownSolver:
        def __init__(self, _):
            pass

        def solve(self, _):
            raise RuntimeError("deadline/exhaustion unknown")

    monkeypatch.setattr(policy, "_api", lambda: (UnknownSolver, SolverParams, Solution))
    problem = from_csv("id,lower,upper,size\na,0,1,16\nb,1,2,16\n")
    problem.capacity = 64
    incumbent = Solution([0, 16])
    solution, report = policy.optimize(problem, incumbent=incumbent, max_probes=2)
    assert solution.offsets == incumbent.offsets
    assert report["bytes"] == 32
    assert report["optimality"] == "not established"
    assert all(p["status"] == "unknown" for p in report["probes"])


def test_invalid_incumbent_is_never_deployed():
    problem = from_csv("id,lower,upper,size\na,0,2,16\nb,1,3,16\n")
    problem.capacity = 64
    with pytest.raises(ValueError, match="Overlapping"):
        policy.optimize(problem, incumbent=Solution([0, 0]))


def test_converter_default_tightens_and_records_policy(tmp_path):
    import csv
    import json

    from converter.utils.tensor_address_allocation import BinPacking

    fixture = (
        Path(__file__).resolve().parents[1] / "fixtures/xception_tensor_lifetimes.csv"
    )
    output = tmp_path / "offsets.csv"
    assert BinPacking(str(fixture), str(output)).run_minimalloc_py()
    records = list(csv.DictReader(output.open()))
    assert max(int(r["offset"]) + int(r["size"]) for r in records) == 27_659_520
    assert json.loads(output.with_suffix(".planner.json").read_text())["at_lower_bound"]


def test_official_converter_cli_uses_minimization(tmp_path):
    import csv

    from converter.utils.tensor_address_allocation import BinPacking

    root = Path(__file__).resolve().parents[2]
    if not (root / "build/minimalloc-official/minimalloc").is_file():
        pytest.skip("Official unmodified C++ reference is an optional host dependency")
    fixture = root / "tests/fixtures/xception_tensor_lifetimes.csv"
    output = tmp_path / "official.csv"
    assert BinPacking(str(fixture), str(output)).run_minimalloc()
    records = list(csv.DictReader(output.open()))
    assert max(int(r["offset"]) + int(r["size"]) for r in records) == 27_659_520
