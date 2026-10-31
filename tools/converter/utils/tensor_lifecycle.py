# Copyright (c) 2023-2026 Midea.
# SPDX-License-Identifier: Apache-2.0

import logging
import math

from converter.utils.tensor_data import tensor_element_size
from converter.utils.tflite_model import builtin_operator_name, load_model

logger = logging.getLogger(__name__)


class TensorLifecycle:
    def __init__(self, filepath, preserve_inputs=False):
        self.preserve_inputs = preserve_inputs
        self.filepath = filepath
        self.model = self.parse_model(filepath)
        self.subgraph = self.model.Subgraphs(0)
        self.operators_length = self.subgraph.OperatorsLength()
        self.tensors_lifetime = []
        self.tensors_lifetime_selected = []
        self.input_indices = [
            self.subgraph.Inputs(i) for i in range(self.subgraph.InputsLength())
        ]
        self.output_indices = [
            self.subgraph.Outputs(i) for i in range(self.subgraph.OutputsLength())
        ]

    def parse_model(self, filepath):
        return load_model(filepath)

    def get_operator_name(self, model, operator):
        return builtin_operator_name(model, operator)

    def get_tensor_size(self, output_tensor):
        return math.prod(output_tensor.ShapeAsNumpy()) * tensor_element_size(
            output_tensor.Type()
        )

    @staticmethod
    def _data_input_slots(operator, name):
        if name == "SPLIT":
            return (1,)
        if name == "TRANSPOSE_CONV":
            return (2,)
        if name in {
            "ADD",
            "ATAN2",
            "SUB",
            "MUL",
            "DIV",
            "BATCH_MATMUL",
            "GATHER",
            "PRELU",
            "SQUARED_DIFFERENCE",
        }:
            return range(min(operator.InputsLength(), 2))
        if name in {"CONCATENATION", "PACK"}:
            return range(operator.InputsLength())
        return (0,)

    def trace_lifecycle(self):
        # Retain first-match updates and insertion order, including repeated calls.
        by_index = {}
        for tensor in self.tensors_lifetime:
            by_index.setdefault(tensor["index"], tensor)

        def register(index, start):
            tensor = {
                "index": index,
                "start": start,
                "end": -1,
                "size": self.get_tensor_size(self.subgraph.Tensors(index)),
            }
            self.tensors_lifetime.append(tensor)
            by_index.setdefault(index, tensor)

        def end_lifetime(index, end):
            if index in by_index:
                by_index[index]["end"] = end

        # Callers populate every input before inference, including late/unused inputs.
        for index in self.input_indices:
            register(index, 0)
            end_lifetime(
                index, max(1, self.operators_length) if self.preserve_inputs else 1
            )

        graph_inputs = set(self.input_indices)
        for timeline in range(self.operators_length):
            operator = self.subgraph.Operators(timeline)
            name = self.get_operator_name(self.model, operator)
            # Graph inputs may also occupy parameter/shape slots.
            for slot in range(operator.InputsLength()):
                index = operator.Inputs(slot)
                if index in graph_inputs:
                    end_lifetime(index, timeline + 1)
            for slot in range(operator.OutputsLength()):
                register(operator.Outputs(slot), timeline)
            for slot in self._data_input_slots(operator, name):
                index = operator.Inputs(slot)
                end_lifetime(index, timeline + 1)

        pinned = self.output_indices + (
            self.input_indices if self.preserve_inputs else []
        )
        for index in pinned:
            end_lifetime(index, max(1, self.operators_length))

    def remove_reshape(self):
        # Group records without changing their order or duplicate-index behavior.
        by_index = {}
        for tensor in self.tensors_lifetime:
            by_index.setdefault(tensor["index"], []).append(tensor)
        operators = [self.subgraph.Operators(i) for i in range(self.operators_length)]
        reshapes = [
            op
            for op in operators
            if self.get_operator_name(self.model, op) == "RESHAPE"
        ]
        # Propagate backwards so chains and branches extend the owning allocation.
        for operator in reversed(reshapes):
            inputs = by_index.get(operator.Inputs(0), ())
            for output in by_index.get(operator.Outputs(0), ()):
                for tensor in inputs:
                    tensor["end"] = max(tensor["end"], output["end"])
                output["end"] = -1

        self.tensors_lifetime_selected.extend(
            tensor for tensor in self.tensors_lifetime if tensor["end"] != -1
        )

    def save_csv(self, output_csv_path):
        with open(output_csv_path, "w") as file:
            file.write("id,lower,upper,size\n")
            file.writelines(
                f"{tensor['index']},{tensor['start']},{tensor['end']},{tensor['size']}\n"
                for tensor in self.tensors_lifetime_selected
            )
        logger.debug("Model tensor lifetime saved to %s", output_csv_path)


def trace_tensor_lifecycle(
    tflite_filepath,
    inplace,
    output_csv_path="./models/generated/analysis/tensor_lifetime.csv",
    external_scratch=False,
    neon=False,
    preserve_inputs=False,
    hybrid_fp32=False,
    cmsis_nn=False,
    esp_nn=False,
    conv_direct=False,
    esp_nn_native=False,
    workspace_overrides=None,
):
    tensor_lifecycle = TensorLifecycle(tflite_filepath, preserve_inputs=preserve_inputs)
    tensor_lifecycle.trace_lifecycle()
    tensor_lifecycle.remove_reshape()
    if not external_scratch:
        from converter.utils.scratch import scratch_sizes

        sizes = scratch_sizes(
            tensor_lifecycle.model,
            neon,
            hybrid_fp32,
            cmsis_nn,
            esp_nn,
            conv_direct,
            esp_nn_native,
            workspace_overrides,
        )
        if sizes:
            # Uniform 16-byte units preserve scratch alignment for every allocator.
            for tensor in tensor_lifecycle.tensors_lifetime_selected:
                tensor["size"] = (int(tensor["size"]) + 15) // 16 * 16
            for operator, size in sizes.items():
                tensor_lifecycle.tensors_lifetime_selected.append(
                    {
                        "index": tensor_lifecycle.subgraph.TensorsLength() + operator,
                        "start": operator,
                        "end": operator + 1,
                        "size": (size + 15) // 16 * 16,
                    }
                )
    tensor_lifecycle.save_csv(output_csv_path)
