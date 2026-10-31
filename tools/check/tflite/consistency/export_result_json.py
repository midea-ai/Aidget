# Copyright (c) 2023-2026 Midea.
# SPDX-License-Identifier: Apache-2.0

"""
Convert result.txt (Aidget inference log) to result.json.

Usage:
  python tools/check/tflite/consistency/export_result_json.py [result.txt] [-o result.json]

If no args: read result.txt, write result.json in current dir.
"""

import argparse
import json
import sys
from pathlib import Path

if __package__:
    from .results import parse_result_txt
else:
    from results import parse_result_txt


def main():
    parser = argparse.ArgumentParser(description="Convert result.txt to result.json")
    parser.add_argument(
        "input", nargs="?", default="result.txt", help="Input result.txt path"
    )
    parser.add_argument(
        "-o",
        "--output",
        help="Output result.json path (default: result.json in same dir as input)",
    )
    args = parser.parse_args()

    inp = Path(args.input)
    if not inp.exists():
        print(f"Error: {inp} not found", file=sys.stderr)
        sys.exit(1)

    out = Path(args.output) if args.output else inp.parent / "result.json"
    cases = parse_result_txt(inp)
    if not cases:
        print("Error: no tensor results found in input", file=sys.stderr)
        sys.exit(1)

    out.write_text(
        json.dumps({"cases": cases}, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Wrote {len(cases)} case(s) to {out}")


if __name__ == "__main__":
    main()
