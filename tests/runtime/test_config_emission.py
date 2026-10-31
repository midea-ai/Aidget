# Copyright (c) 2023-2026 Midea.
# SPDX-License-Identifier: Apache-2.0

"""Host config emission preserves parameter bytes, packing and descriptor reuse."""

import shutil
import subprocess
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import flatbuffers
import numpy as np
import pytest
import tflite

from converter.utils.generate_op_config import OperatorConfigGenerator


def make_generator(
    name, dtype, *, generator_type=OperatorConfigGenerator, constant=True
):
    """Small FlatBuffer-shaped graph with real options and constant bytes."""
    builder = flatbuffers.Builder(128)
    option_name = {
        "ADD": "Add",
        "SUB": "Sub",
        "MUL": "Mul",
        "AVERAGE_POOL_2D": "Pool2D",
        "MAX_POOL_2D": "Pool2D",
    }.get(name)
    if option_name:
        getattr(tflite, option_name + "OptionsStart")(builder)
        if option_name in ("Add", "Sub", "Mul"):
            getattr(tflite, option_name + "OptionsAddFusedActivationFunction")(
                builder, 1
            )
        else:
            for field, value in (
                ("FilterHeight", 3),
                ("FilterWidth", 3),
                ("StrideH", 2),
                ("StrideW", 2),
                ("Padding", tflite.Padding.SAME),
                ("FusedActivationFunction", 3),
            ):
                getattr(tflite, option_name + "OptionsAdd" + field)(builder, value)
        table = getattr(tflite, option_name + "OptionsEnd")(builder)
        builder.Finish(table)
        raw = builder.Output()
        option_table = SimpleNamespace(Bytes=raw, Pos=int.from_bytes(raw[:4], "little"))
    else:
        option_table = None
    operator = Mock()
    operator.Inputs.side_effect = lambda index: index
    operator.Outputs.return_value = 2
    operator.BuiltinOptions.return_value = option_table
    numpy_type = {
        tflite.TensorType.FLOAT32: np.float32,
        tflite.TensorType.INT8: np.int8,
        tflite.TensorType.UINT8: np.uint8,
    }[dtype]
    weights = np.asarray([1, 2, 3, 4], dtype=numpy_type)
    tensors = []
    for index in range(3):
        tensor = Mock()
        shape = (
            [2, 5, 4, 3] if name in ("AVERAGE_POOL_2D", "MAX_POOL_2D") else [1, 1, 1, 4]
        )
        if index == 2 and name in ("AVERAGE_POOL_2D", "MAX_POOL_2D"):
            shape = [2, 3, 2, 3]
        tensor.Type.return_value = dtype
        tensor.Buffer.return_value = int(constant and index == 1)
        tensor.ShapeAsNumpy.return_value = np.asarray(shape, dtype=np.int32)
        tensor.Shape.side_effect = lambda axis, dims=shape: dims[axis]
        tensor.Quantization.return_value.Scale.return_value = 0.25
        tensor.Quantization.return_value.ZeroPoint.return_value = 3
        tensors.append(tensor)
    graph = Mock()
    graph.Operators.return_value = operator
    graph.Tensors.side_effect = lambda index: tensors[index]
    buffers = [Mock(), Mock()]
    buffers[0].DataAsNumpy.return_value = 0
    buffers[1].DataAsNumpy.return_value = weights.view(np.uint8)
    model = Mock()
    model.Subgraphs.return_value = graph
    model.Buffers.side_effect = lambda index: buffers[index]
    model.OperatorCodes.return_value.BuiltinCode.return_value = getattr(
        tflite.BuiltinOperator, name
    )
    model.OperatorCodes.return_value.DeprecatedBuiltinCode.return_value = 0
    return generator_type(model, "sample", False), weights


@pytest.mark.parametrize("name", ["ADD", "SUB", "MUL"])
@pytest.mark.parametrize(
    "dtype",
    [tflite.TensorType.FLOAT32, tflite.TensorType.INT8, tflite.TensorType.UINT8],
)
def test_binary_parameters_and_shared_constant(tmp_path, name, dtype):
    generator, weights = make_generator(name, dtype)
    model, params = StringIO(), StringIO()
    generator.generate_operator(model, params, 0)
    assert generator.params_offset == weights.nbytes
    assert generator.tensor_defined == [1]
    byte_lines = [
        line
        for line in params.getvalue().splitlines()
        if line and not line.startswith("//")
    ]
    encoded = [
        int(item.strip()) for item in "".join(byte_lines).split(",") if item.strip()
    ]
    assert bytes(encoded) == weights.tobytes()
    before = params.getvalue()
    generator.generate_operator(model, params, 1)
    assert params.getvalue() == before
    assert generator.params_offset == weights.nbytes
    assert model.getvalue().count("sample_tensor_1 =") == 1
    assert "<layer_name>" not in model.getvalue()
    if shutil.which("cc"):
        source = tmp_path / "config.c"
        source.write_text(
            '#include "aidget.h"\nunsigned char sample_params[] = {\n'
            + params.getvalue()
            + "};\n"
            + model.getvalue()
        )
        root = Path(__file__).resolve().parents[2]
        subprocess.run(
            [
                "cc",
                "-std=c99",
                "-fsyntax-only",
                f"-I{root / 'runtime/include'}",
                str(source),
            ],
            check=True,
        )
    if name == "MUL" and dtype != tflite.TensorType.FLOAT32:
        multiplier, shift = generator.calculate_quantized_scale_and_shift(0.25)
        assert f"= {multiplier}" in model.getvalue()
        assert f"= {shift}" in model.getvalue()
    elif name != "MUL":
        assert ".activation" in model.getvalue()


@pytest.mark.parametrize("name", ["ADD", "SUB", "MUL"])
def test_dynamic_operands_do_not_become_parameters(name):
    generator, _ = make_generator(name, tflite.TensorType.FLOAT32, constant=False)
    generator.generate_operator(StringIO(), StringIO(), 0)
    assert generator.params_offset == 0
    assert generator.tensor_defined == []


@pytest.mark.parametrize('rank', [2, 3, 4])
@pytest.mark.parametrize('axis', [-1, 0, 1])
def test_concat_axis_normalized_before_four_dimensional_padding(rank, axis):
    """Negative source axes must never become negative runtime shape indices."""
    gen, _ = make_generator('CONCATENATION', tflite.TensorType.FLOAT32)
    op = gen.subgraph.Operators(0)
    op.InputsLength.return_value = 2
    gen.subgraph.Tensors(0).ShapeAsNumpy.return_value = np.ones(rank, dtype=np.int32)
    gen._read_options = lambda *_: SimpleNamespace(Axis=lambda: axis)
    code = StringIO()
    gen.generate_concatenation_config(code, StringIO(), 0)
    assert f'.axis               = {axis % rank + 4 - rank}' in code.getvalue()


def test_grouped_conv_is_rejected_before_unsafe_kernel_selection():
    from converter.utils.capabilities import runtime_function

    gen, _ = make_generator('CONV_2D', tflite.TensorType.FLOAT32)
    op = gen.subgraph.Operators(0)
    op.OutputsLength.return_value = 1
    gen.subgraph.Tensors(1).Shape.side_effect = lambda axis: [8, 3, 3, 1][axis]
    with pytest.raises(ValueError, match='Grouped CONV_2D'):
        runtime_function(gen.model, gen.subgraph, op)
