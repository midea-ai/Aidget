# Copyright (c) 2023-2026 Midea.
# SPDX-License-Identifier: Apache-2.0

"""Preserve operator bindings, arena aliases and shared address initialization."""

from unittest.mock import Mock

import numpy as np
import pytest

from converter.utils.save_model_to_header import ModelHeaderGenerator

BINDING_CASES = [
    *[
        (name, [("input[0]", 0), ("input[1]", 1), ("output", 3)])
        for name in ("ADD", "ATAN2", "BATCH_MATMUL", "DIV", "MUL", "SUB")
    ],
    *[
        (name, [("input[0]", 0), ("input[1]", 1), ("input[2]", 2), ("output", 3)])
        for name in ("CONCATENATION", "PACK", "SQUARED_DIFFERENCE")
    ],
    ("SPLIT", [("input", 1), ("output[0]", 3), ("output[1]", 4)]),
    ("SPLIT_V", [("input", 0), ("output[0]", 3), ("output[1]", 4)]),
    ("UNPACK", [("outputs[0]", 3), ("outputs[1]", 4), ("input", 0)]),
    ("TRANSPOSE_CONV", [("input", 2), ("output", 3)]),
    *[
        (name, [("input", 0), ("output", 3)])
        for name in ("RESHAPE", "CONV_2D", "DEPTHWISE_CONV_2D", "RELU", "GATHER")
    ],
]


def make_header_generator(
    path, name, *, constant_positions=True, generator_type=ModelHeaderGenerator
):
    generator = generator_type.__new__(generator_type)
    generator.header_file = path
    generator.model_name = "sample"
    generator.input_indices = [0]
    generator.tensor_address = {0: 0, 1: 16, 3: 32, 4: 48}
    generator.empty_tensor_params_offset = {2: 0}
    generator.scratch_sizes = {0: 64}
    generator.scratch_addresses = {}
    generator.external_scratch = True
    generator.cmsis_nn = False
    generator.generator = Mock()
    generator.generator.get_operator_name.return_value = name
    operator = Mock()
    operator.Inputs.side_effect = lambda i: i
    operator.InputsLength.return_value = 3
    operator.Outputs.side_effect = lambda i: 3 + i
    operator.OutputsLength.return_value = 2
    generator.subgraph = Mock()
    generator.subgraph.OperatorsLength.return_value = 1
    generator.subgraph.Operators.return_value = operator
    generator.model = Mock()
    generator.model.Subgraphs.return_value = generator.subgraph
    generator.model.Buffers.return_value.DataAsNumpy.return_value = (
        np.array([0], dtype=np.int32) if constant_positions else 0
    )
    return generator


@pytest.mark.parametrize("name,bindings", BINDING_CASES)
def test_operator_tensor_bindings(tmp_path, name, bindings):
    path = tmp_path / "model.h"
    generator = make_header_generator(path, name)
    generator.write_address_initializer()
    source = path.read_text()
    assignments = [line.strip() for line in source.splitlines() if "_config." in line]
    expected = [
        f"sample_op_0_{name.lower()}_config.{member} = &sample_tensor_{index};"
        for member, index in bindings
    ]
    if name in {"CONV_2D", "DEPTHWISE_CONV_2D", "TRANSPOSE_CONV"}:
        expected.append(
            f"sample_op_0_{name.lower()}_config.p_temp_buffer = (void*)memory_pool.temp_buffer;"
        )
    assert assignments == expected
    assert source.count("sample_tensor_0.p_tensor =") == 1
    assert "sample_tensor_2.p_tensor = (void*)(sample_params + 0);" in source
    offset = 0 if name == "RESHAPE" else 32
    assert (
        f"sample_tensor_3.p_tensor = (void*)((int8_t*)memory_pool.tensor_memory_pool + {offset});"
        in source
    )
    assert ("sample_tensor_4.p_tensor =" in source) == (
        name in {"SPLIT", "SPLIT_V", "UNPACK"}
    )


def test_gather_dynamic_positions(tmp_path):
    path = tmp_path / "model.h"
    generator = make_header_generator(path, "GATHER", constant_positions=False)
    generator.write_address_initializer()
    source = path.read_text()
    assert "sample_op_0_gather_config.positions = &sample_tensor_1;" in source
    assert "sample_op_0_gather_config.input =" not in source


def test_arena_precedes_zero_parameters(tmp_path):
    path = tmp_path / "model.h"
    generator = make_header_generator(path, "RELU")
    generator.empty_tensor_params_offset[0] = 64
    generator.write_address_initializer()
    assert (
        "sample_tensor_0.p_tensor = (void*)((int8_t*)memory_pool.tensor_memory_pool + 0);"
        in path.read_text()
    )


def test_missing_tensor_address_is_rejected(tmp_path):
    generator = make_header_generator(tmp_path / "model.h", "RELU")
    del generator.tensor_address[3]
    with pytest.raises(ValueError, match="Tensor #3 has no arena or parameter address"):
        generator.write_address_initializer()


def test_shared_addresses_are_initialized_once(tmp_path):
    path = tmp_path / "model.h"
    generator = make_header_generator(path, "RELU")
    generator.subgraph.OperatorsLength.return_value = 2
    generator.write_address_initializer()
    source = path.read_text()
    for index in range(4):
        assert source.count(f"sample_tensor_{index}.p_tensor =") == 1
    for index in range(2):
        assert f"sample_op_{index}_relu_config.input = &sample_tensor_0;" in source
        assert f"sample_op_{index}_relu_config.output = &sample_tensor_3;" in source


def test_pooled_scratch_address(tmp_path):
    path = tmp_path / "model.h"
    generator = make_header_generator(path, "CONV_2D")
    generator.external_scratch = False
    generator.scratch_addresses = {0: 128}
    generator.write_address_initializer()
    assert (
        "p_temp_buffer = (void*)((uint8_t*)memory_pool.tensor_memory_pool + 128);"
        in path.read_text()
    )
