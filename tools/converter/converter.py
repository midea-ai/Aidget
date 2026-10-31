# Copyright (c) 2023-2026 Midea.
# SPDX-License-Identifier: Apache-2.0

"""Executable entry point for the converter package."""

from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path


def main(argv: Sequence[str] | None = None) -> int:
    # Direct execution places tools/converter, rather than tools, on sys.path.
    tools_dir = Path(__file__).resolve().parents[1]
    if str(tools_dir) in sys.path:
        sys.path.remove(str(tools_dir))
    sys.path.insert(0, str(tools_dir))

    # minimalloc_py explores allocation states recursively on the host.
    sys.setrecursionlimit(10_000)

    from converter.cli import main as cli_main

    return cli_main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
