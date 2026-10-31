# Copyright (c) 2023-2026 Midea.
# SPDX-License-Identifier: Apache-2.0

"""Check shape and activation config fields without allocating model parameters."""

from io import StringIO
from types import SimpleNamespace

import flatbuffers
import numpy as np
import pytest
import tflite
from test_config_emission import make_generator

from converter.utils.generate_op_config import OperatorConfigGenerator

NAMES = ("LEAKY_RELU", "LOGISTIC", "PAD", "PACK", "UNPACK", "SLICE", "SUM", "TRANSPOSE")
DTYPES = (tflite.TensorType.FLOAT32, tflite.TensorType.INT8, tflite.TensorType.UINT8)


def shape_generator(name, dtype, rank=3, generator_type=OperatorConfigGenerator):
    generator, _ = make_generator(name, dtype, generator_type=generator_type)
    operator = generator.subgraph.Operators(0)
    operator.InputsLength.return_value = 2
    tensor = generator.subgraph.Tensors(0)
    tensor.ShapeAsNumpy.return_value = np.asarray([2] * rank, dtype=np.int32)
    constants = {
        "PAD": list(range(2 * rank)),
        "SLICE": list(range(rank)),
        "TRANSPOSE": list(reversed(range(rank))),
        "SUM": [1],
    }
    values = constants.get(name, [])
    # The base fixture uses a buffer lookup side effect.
    constant_buffer = generator.model.Buffers(1)
    constant_buffer.DataAsNumpy.return_value = np.asarray(values, dtype=np.int32).view(
        np.uint8
    )
    options = {
        "LEAKY_RELU": ("LeakyRelu", "Alpha", 0.125),
        "PACK": ("Pack", "ValuesCount", 2),
        "UNPACK": ("Unpack", "Num", 2),
    }
    if name in options:
        prefix, field, value = options[name]
        builder = flatbuffers.Builder(64)
        getattr(tflite, prefix + "OptionsStart")(builder)
        getattr(tflite, prefix + "OptionsAdd" + field)(builder, value)
        if name != "LEAKY_RELU":
            getattr(tflite, prefix + "OptionsAddAxis")(builder, 1)
        builder.Finish(getattr(tflite, prefix + "OptionsEnd")(builder))
        data = builder.Output()
        operator.BuiltinOptions.return_value = SimpleNamespace(
            Bytes=data, Pos=int.from_bytes(data[:4], "little")
        )
    return generator


def emit(generator):
    config, params = StringIO(), StringIO()
    generator.generate_operator(config, params, 0)
    assert params.getvalue() == ""
    assert generator.params_offset == 0
    assert generator.temp_buffer_size == 0
    assert generator.tensor_defined == []
    return "".join(config.getvalue().split())


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_config_fields(name, dtype):
    source = emit(shape_generator(name, dtype))
    suffix = "_q" if dtype != tflite.TensorType.FLOAT32 and name != "LEAKY_RELU" else ""
    assert (
        f"aidget_{name.lower()}{suffix}_config_tsample_op_0_{name.lower()}_config="
        in source
    )
    assert ".identifier=0" in source
    expected = {
        "LEAKY_RELU": "{.identifier=0};",
        "PAD": ".paddings={0,0,0,1,2,3,4,5}",
        "SLICE": ".begin={0,0,1,2}",
        "TRANSPOSE": ".perm={0,2,1,0}",
        "SUM": ".axis=2",
        "PACK": ".values_cnt=2,.axis=2",
        "UNPACK": ".num=2,.axis=2",
    }
    if name in expected:
        assert expected[name] in source
    elif suffix:
        assert (
            ".mInputRangeRadius=30,.mInputMultiplier=1073741824,.mInputLeftShift=26"
            in source
        )
    else:
        assert source.endswith("{.identifier=0};")


@pytest.mark.parametrize("rank", [2, 3, 4])
@pytest.mark.parametrize("name", ["PAD", "SLICE", "TRANSPOSE", "PACK", "UNPACK"])
def test_rank_mapping(name, rank):
    source = emit(shape_generator(name, tflite.TensorType.FLOAT32, rank))
    if name in ("PACK", "UNPACK"):
        assert f".axis={5 - rank}" in source
    else:
        field, count = {
            "PAD": ("paddings", 8),
            "SLICE": ("begin", 4),
            "TRANSPOSE": ("perm", 4),
        }[name]
        array = source.split(f".{field}={{")[1].split("}")[0]
        assert len(array.split(",")) == count
