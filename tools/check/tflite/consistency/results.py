# Copyright (c) 2023-2026 Midea.
# SPDX-License-Identifier: Apache-2.0

"""Read Aidget tensor logs and JSON results without an inference dependency."""

import json
import re
from pathlib import Path

_OUTPUT_LINE = re.compile(r"\bOutput \d+ \(tensor (\d+)\): \[(.*)\]\s*$")


def parse_result_txt(filepath):
    cases = []
    case = None
    for line in Path(filepath).read_text(encoding="utf-8").splitlines():
        if "[tflite model]" in line:
            case = {
                "tflite_model": line.split("[tflite model]", 1)[1].strip(),
                "tensors": [],
            }
            cases.append(case)
        elif case is not None and (match := _OUTPUT_LINE.search(line)):
            index, values = match.groups()
            case["tensors"].append(
                {
                    "index": int(index),
                    "is_output": True,
                    "values": [float(value) for value in values.split(",")]
                    if values.strip()
                    else [],
                }
            )
        elif case is not None and "identifier[" in line:
            prefix, rest = line.split("identifier[", 1)
            index, values = rest.split("]", 1)
            case["tensors"].append(
                {
                    "index": int(index),
                    "is_output": "output" in prefix,
                    "values": [float(value) for value in values.split()],
                }
            )
    return [case for case in cases if case["tensors"]]


def load_result(filepath):
    path = Path(filepath)
    if path.suffix.lower() != ".json":
        return parse_result_txt(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and isinstance(data.get("cases"), list):
        return data["cases"]
    if isinstance(data, dict) and "tflite_model" in data and "tensors" in data:
        return [data]
    raise ValueError(f"Invalid result schema: {path}")
