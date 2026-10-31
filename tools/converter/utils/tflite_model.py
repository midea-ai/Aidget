# Copyright (c) 2023-2026 Midea.
# SPDX-License-Identifier: Apache-2.0

"""Small, shared helpers for reading TFLite FlatBuffer models."""

from __future__ import annotations

from pathlib import Path

from converter.utils import schema


def load_model(model_path: str | Path):
    """Load a TFLite FlatBuffer without creating a TensorFlow interpreter."""
    model_buffer = Path(model_path).read_bytes()
    return schema.Model.GetRootAsModel(model_buffer, 0)


def builtin_operator_code(model, operator) -> int:
    """Return the effective builtin opcode, including legacy FlatBuffers."""
    operator_code = model.OperatorCodes(operator.OpcodeIndex())
    return max(operator_code.BuiltinCode(), operator_code.DeprecatedBuiltinCode())


def builtin_operator_name(model, operator) -> str:
    """Return the schema name for an operator, or a stable fallback."""
    builtin_code = builtin_operator_code(model, operator)
    for name, value in schema.BuiltinOperator.__dict__.items():
        if name.isupper() and value == builtin_code:
            return name
    return f"UNKNOWN_{builtin_code}"


def tensor_dimensions(tensor) -> tuple[int, int, int, int]:
    """Normalize a TFLite tensor shape to Aidget's four dimensions."""
    shape = tuple(int(dimension) for dimension in tensor.ShapeAsNumpy())
    retained_shape = shape[-4:]
    return (1,) * (4 - len(retained_shape)) + retained_shape
