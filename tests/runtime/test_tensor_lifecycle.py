# Copyright (c) 2023-2026 Midea.
# SPDX-License-Identifier: Apache-2.0

"""Lifetime boundaries determine activation storage reuse."""

from unittest.mock import Mock

import numpy as np
import pytest
import tflite

from converter.utils.tensor_lifecycle import TensorLifecycle


def lifecycle_for(
    operations, inputs=(0,), outputs=(3,), lifecycle_type=TensorLifecycle
):
    lifecycle = lifecycle_type.__new__(lifecycle_type)
    lifecycle.preserve_inputs = False
    lifecycle.model = Mock()
    lifecycle.subgraph = Mock()
    operators = []
    for name, operands, results in operations:
        operator = Mock()
        operator.Inputs.side_effect = operands.__getitem__
        operator.InputsLength.return_value = len(operands)
        operator.Outputs.side_effect = results.__getitem__
        operator.OutputsLength.return_value = len(results)
        operator.test_name = name
        operators.append(operator)
    lifecycle.subgraph.Operators.side_effect = operators.__getitem__
    tensor = Mock()
    tensor.ShapeAsNumpy.return_value = np.array([1, 1, 1, 4])
    tensor.Type.return_value = tflite.TensorType.FLOAT32
    lifecycle.subgraph.Tensors.return_value = tensor
    lifecycle.get_operator_name = lambda model, op: op.test_name
    lifecycle.operators_length = len(operations)
    lifecycle.input_indices = list(inputs)
    lifecycle.output_indices = list(outputs)
    lifecycle.tensors_lifetime = []
    lifecycle.tensors_lifetime_selected = []
    return lifecycle


@pytest.mark.parametrize(
    "name,operands",
    [
        ("RELU", [1]),
        ("ADD", [0, 1]),
        ("SUB", [1, 0]),
        ("PACK", [0, 1, 0]),
        ("CONCATENATION", [0, 1, 0]),
        ("SPLIT", [-1, 1]),
        ("TRANSPOSE_CONV", [-1, -1, 1]),
    ],
)
def test_last_use_and_pinned_input(name, operands):
    lifecycle = lifecycle_for(
        [("RELU", [0], [1]), (name, operands, [2]), ("RELU", [2], [3])]
    )
    lifecycle.preserve_inputs = True
    lifecycle.trace_lifecycle()
    lifecycle.remove_reshape()
    assert [
        (row["index"], row["start"], row["end"])
        for row in lifecycle.tensors_lifetime_selected
    ] == [
        (0, 0, 3),
        (1, 0, 2),
        (2, 1, 3),
        (3, 2, 3),
    ]
    assert all(row["size"] == 16 for row in lifecycle.tensors_lifetime_selected)


def test_reshape_alias_does_not_allocate_storage(tmp_path):
    lifecycle = lifecycle_for(
        [("RELU", [0], [1]), ("RESHAPE", [1, -1], [2]), ("RELU", [2], [3])]
    )
    lifecycle.preserve_inputs = True
    lifecycle.trace_lifecycle()
    lifecycle.remove_reshape()
    path = tmp_path / "lifetime.csv"
    lifecycle.save_csv(path)
    assert path.read_bytes() == b"id,lower,upper,size\n0,0,3,16\n1,0,3,16\n3,2,3,16\n"


def test_multiple_inputs_and_unpack_outputs():
    lifecycle = lifecycle_for(
        [("ADD", [0, 1], [2]), ("UNPACK", [2], [3, 4])], inputs=(0, 1), outputs=(3, 4)
    )
    lifecycle.preserve_inputs = True
    lifecycle.trace_lifecycle()
    lifecycle.remove_reshape()
    assert [row["index"] for row in lifecycle.tensors_lifetime_selected] == [
        0,
        1,
        2,
        3,
        4,
    ]
    assert all(row["end"] == 2 for row in lifecycle.tensors_lifetime_selected)


@pytest.mark.parametrize("preserve", [False, True])
def test_input_last_use_with_branched_reshape_chain(preserve):
    lifecycle = lifecycle_for(
        [
            ("RESHAPE", [0, -1], [1]),
            ("RESHAPE", [1, -1], [2]),
            ("RELU", [2], [3]),
            ("RESHAPE", [0, -1], [4]),
            ("ADD", [3, 4], [5]),
            ("RELU", [5], [6]),
        ],
        outputs=(6,),
    )
    lifecycle.preserve_inputs = preserve
    lifecycle.trace_lifecycle()
    lifecycle.remove_reshape()
    rows = {row["index"]: row for row in lifecycle.tensors_lifetime_selected}
    assert set(rows) == {0, 3, 5, 6}
    assert rows[0]["end"] == (6 if preserve else 5)


def test_graph_output_alias_pins_input_and_unused_inputs_have_storage():
    lifecycle = lifecycle_for(
        [
            ("RESHAPE", [0, -1], [1]),
            ("RELU", [1], [2]),
            ("RELU", [2], [3]),
        ],
        inputs=(0, 7),
        outputs=(1, 3),
    )
    lifecycle.trace_lifecycle()
    lifecycle.remove_reshape()
    rows = {row["index"]: row for row in lifecycle.tensors_lifetime_selected}
    assert rows[0]["end"] == 3
    assert rows[7]["start"] == 0
    assert rows[7]["end"] == 1


def test_late_input_is_live_from_start_through_last_consumer():
    lifecycle = lifecycle_for(
        [
            ("RELU", [0], [2]),
            ("RELU", [2], [3]),
            ("ADD", [3, 1], [4]),
            ("RELU", [4], [5]),
        ],
        inputs=(0, 1),
        outputs=(5,),
    )
    lifecycle.trace_lifecycle()
    lifecycle.remove_reshape()
    rows = {row["index"]: row for row in lifecycle.tensors_lifetime_selected}
    assert (rows[0]["start"], rows[0]["end"]) == (0, 1)
    assert (rows[1]["start"], rows[1]["end"]) == (0, 3)
