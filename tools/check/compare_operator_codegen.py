# Copyright (c) 2023-2026 Midea.
# SPDX-License-Identifier: Apache-2.0

"""Compare operator assembly to a Git revision using one compiler and flag set.

This is a host development check, not a board benchmark. No third-party Python
packages are required. Identical assembly covers instructions, stack frames and
emitted constants for the selected compiler, target and preprocessor branches.
"""

import argparse
import difflib
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def run(command, cwd):
    result = subprocess.run(command, cwd=cwd, capture_output=True, check=False)
    if result.returncode:
        raise RuntimeError(f"{' '.join(command)}\n{result.stderr.decode(errors='replace')}")
    return result.stdout


def compare(source, baseline, compiler, flags):
    def assembly(directory):
        return run(
            [compiler, *flags, "-Iruntime/include", "-S", source, "-o", "-"], directory
        ).decode().splitlines(keepends=True)

    try:
        before = assembly(baseline)
    except RuntimeError as error:
        raise RuntimeError(f"Baseline compilation failed: {source}\n{error}") from error
    try:
        after = assembly(ROOT)
    except RuntimeError as error:
        raise RuntimeError(f"Current compilation failed: {source}\n{error}") from error
    if before == after:
        return None
    return "".join(difflib.unified_diff(
        before, after, fromfile=f"baseline/{source}", tofile=f"current/{source}"
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-ref", required=True, help="Git commit before the refactor")
    parser.add_argument("--cc", default="cc", help="Native or cross C compiler executable")
    parser.add_argument("--optimization", choices=("O0", "O2", "O3", "Os"), default="O3")
    parser.add_argument("--define", action="append", default=[], help="Additional NAME=value macro")
    parser.add_argument("--cflag", action="append", default=[], help="Extra flag, e.g. --cflag=--sysroot=/sdk")
    args = parser.parse_args()
    revision = run(["git", "rev-parse", "--verify", f"{args.baseline_ref}^{{commit}}"], ROOT).decode().strip()
    flags = [f"-{args.optimization}", "-DUSE_TENSORFLOW_ROUNDING", "-DUSE_FAST_EXP",
             "-ffunction-sections", "-fdata-sections", *[f"-D{item}" for item in args.define],
             *args.cflag, "-g0"]
    paths = run(["git", "ls-tree", "-r", "--name-only", revision, "runtime"], ROOT).decode().splitlines()
    sources = sorted(str(p.relative_to(ROOT)) for p in (ROOT / "runtime/src/operators").glob("*.c"))
    old_sources = sorted(p for p in paths if p.startswith("runtime/src/operators/") and p.endswith(".c"))
    if sources != old_sources:
        parser.error("Operator file sets differ; review additions/removals separately.")
    with tempfile.TemporaryDirectory(prefix="aidget-codegen-") as temporary:
        baseline = Path(temporary)
        for name in paths:
            if Path(name).suffix not in (".h", ".c"):
                continue
            destination = baseline / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(run(["git", "show", f"{revision}:{name}"], ROOT))
        with ThreadPoolExecutor(max_workers=4) as pool:
            differences = list(pool.map(
                lambda source: compare(source, baseline, args.cc, flags), sources
            ))
    changed = [difference for difference in differences if difference]
    for difference in changed:
        print(difference)
    print(f"{len(sources) - len(changed)}/{len(sources)} operators: identical assembly; "
          f"baseline={revision[:12]}, compiler={args.cc}, flags={' '.join(flags)}")
    return bool(changed)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except RuntimeError as error:
        print(error, file=sys.stderr)
        raise SystemExit(2) from error
