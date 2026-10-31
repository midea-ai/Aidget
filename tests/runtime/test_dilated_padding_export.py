# Copyright (c) 2023-2026 Midea.
# SPDX-License-Identifier: Apache-2.0

"""Real TFLite exports must account for effective dilated filter extent."""

import re
from io import StringIO

import numpy as np
import pytest
import tflite

from converter.utils.generate_op_config import OperatorConfigGenerator


@pytest.mark.parametrize("depthwise", [False, True])
@pytest.mark.parametrize("dilation", [1, 2, 4])
def test_same_padding_includes_dilation(depthwise, dilation):
    tf = pytest.importorskip("tensorflow")
    weight = tf.constant(np.ones((3, 3, 2, 1 if depthwise else 3), dtype="float32"))

    @tf.function(input_signature=[tf.TensorSpec([1, 9, 11, 2], tf.float32)])
    def model(x):
        if depthwise:
            return tf.nn.depthwise_conv2d(
                x, weight, [1, 1, 1, 1], "SAME", dilations=[dilation, dilation]
            )
        return tf.nn.conv2d(
            x, weight, [1, 1, 1, 1], "SAME", dilations=[1, dilation, dilation, 1]
        )

    raw = tf.lite.TFLiteConverter.from_concrete_functions(
        [model.get_concrete_function()], model
    ).convert()
    graph = tflite.Model.GetRootAsModel(raw, 0)
    gen = OperatorConfigGenerator(graph, "sample", False)
    code, params = StringIO(), StringIO()
    for i in range(graph.Subgraphs(0).OperatorsLength()):
        gen.generate_operator(code, params, i)
    # Some converters legalize depthwise dilation using SPACE_TO_BATCH_ND.
    # Assert the actual emitted dilation/padding pair, rather than a source assumption.
    matches = re.findall(
        r"\.dilation_size\s*=\s*\{\.h = (\d+), \.w = (\d+)\},\s*\.padding_size\s*=\s*\{\.h = (\d+), \.w = (\d+)\}",
        code.getvalue(),
    )
    assert matches
    for dh, dw, ph, pw in matches:
        assert (int(ph), int(pw)) == (int(dh), int(dw))
