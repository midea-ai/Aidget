# Copyright (c) 2023-2026 Midea.
# SPDX-License-Identifier: Apache-2.0

import logging
import math

from converter.utils import schema
from converter.utils.tflite_model import builtin_operator_name, load_model

logger = logging.getLogger(__name__)


class ModelAnalyzer:
    def __init__(self, filepath):
        self.filepath = filepath
        self.model = self.parse_model(filepath)
        self.subgraph = self.model.Subgraphs(0)

    def parse_model(self, filepath):
        return load_model(filepath)

    def get_operator_name(self, model, operator):
        return builtin_operator_name(model, operator)

    def get_params_flops(self, model, operator):
        params, flops = 0, 0

        def get_tensor_size(tensor):
            return math.prod(tensor.ShapeAsNumpy())

        op_code = model.OperatorCodes(operator.OpcodeIndex())
        op_code_builtin_op = max(op_code.BuiltinCode(), op_code.DeprecatedBuiltinCode())
        subgraph = model.Subgraphs(0)

        def input_tensor(i):
            return subgraph.Tensors(operator.Inputs(i))

        def output_tensor():
            return subgraph.Tensors(operator.Outputs(0))

        def tensor_size(i):
            return get_tensor_size(input_tensor(i))

        if op_code_builtin_op in {
            schema.BuiltinOperator.ADD,
            schema.BuiltinOperator.SUB,
            schema.BuiltinOperator.MUL,
            schema.BuiltinOperator.DIV,
            schema.BuiltinOperator.BATCH_MATMUL,
        }:
            flops = tensor_size(0)
            params = tensor_size(1)

        elif op_code_builtin_op in {
            schema.BuiltinOperator.CONV_2D,
            schema.BuiltinOperator.TRANSPOSE_CONV,
            schema.BuiltinOperator.DEPTHWISE_CONV_2D,
        }:
            output_shape = output_tensor().ShapeAsNumpy()[-3:]
            filter_shape = input_tensor(1).ShapeAsNumpy()[-3:]
            output_height, output_width, output_channels = output_shape
            filter_height, filter_width = filter_shape[:2]

            params = get_tensor_size(input_tensor(1))
            if operator.InputsLength() > 2:
                params += output_channels

            if op_code_builtin_op == schema.BuiltinOperator.DEPTHWISE_CONV_2D:
                flops = (
                    output_width
                    * output_height
                    * filter_width
                    * filter_height
                    * output_channels
                    * 2
                )
            else:
                input_channels = filter_shape[2]
                flops = (
                    output_width
                    * output_height
                    * filter_width
                    * filter_height
                    * input_channels
                    * output_channels
                    * 2
                )

        elif op_code_builtin_op in {
            schema.BuiltinOperator.DEQUANTIZE,
            schema.BuiltinOperator.QUANTIZE,
        }:
            flops = tensor_size(0) * 2
            params = 2

        elif op_code_builtin_op == schema.BuiltinOperator.FULLY_CONNECTED:
            input_tensor = subgraph.Tensors(operator.Inputs(0))
            filter_tensor = subgraph.Tensors(operator.Inputs(1))
            input_shape = input_tensor.ShapeAsNumpy()

            input_size = (
                math.prod(input_shape[-3:-1])
                if len(input_shape) > 2
                else input_shape[-2]
            )
            filter_out, filter_in = filter_tensor.ShapeAsNumpy()[-2:]

            flops = input_size * filter_in * filter_out * 2
            params = filter_in * filter_out
            if operator.InputsLength() > 2:  # Check if the operator has a bias
                params += filter_out

        elif op_code_builtin_op in {schema.BuiltinOperator.AVERAGE_POOL_2D}:
            input_shape = input_tensor(0).ShapeAsNumpy()[-3:]
            flops = math.prod(input_shape)
            params = 4

        elif op_code_builtin_op in {
            schema.BuiltinOperator.ATAN2,
            schema.BuiltinOperator.COS,
            schema.BuiltinOperator.ELU,
            schema.BuiltinOperator.LEAKY_RELU,
            schema.BuiltinOperator.MEAN,
            schema.BuiltinOperator.POW,
            schema.BuiltinOperator.RELU,
            schema.BuiltinOperator.SIN,
            schema.BuiltinOperator.SQRT,
            schema.BuiltinOperator.SUM,
            schema.BuiltinOperator.TANH,
        }:
            flops = tensor_size(0)

        elif op_code_builtin_op in {
            schema.BuiltinOperator.RSQRT,
            schema.BuiltinOperator.SQUARED_DIFFERENCE,
        }:
            flops = tensor_size(0) * 2

        elif op_code_builtin_op in {
            schema.BuiltinOperator.LOGISTIC,
            schema.BuiltinOperator.SOFTMAX,
        }:
            flops = tensor_size(0) * 3

        elif op_code_builtin_op == schema.BuiltinOperator.LOG_SOFTMAX:
            flops = tensor_size(0) * 4

        else:
            flops = 0
            params = 0

        return params, flops

    def save_csv(self, output_csv_path):
        """
        Save model analysis to a CSV file, including layer-wise MACs, parameters, and output shapes.

        Args:
            model: The model containing operator codes and tensors.
            output_csv_path (str): Path to save the output CSV file.
        """
        import csv

        with open(output_csv_path, "w", newline="") as csvfile:
            csv_writer = csv.writer(csvfile)
            # Write header row
            csv_writer.writerow(
                ["idx", "Layer (type)", "Output Shape", "Param", "MACs"]
            )

            params_total, flops_total = 0, 0  # Totals for parameters and MACs
            subgraph = self.model.Subgraphs(0)
            input_indices = {subgraph.Inputs(i) for i in range(subgraph.InputsLength())}

            # Write input tensors
            for i in range(subgraph.TensorsLength()):
                if i in input_indices:
                    tensor = subgraph.Tensors(i)
                    shape = [tensor.Shape(k) for k in range(tensor.ShapeLength())]
                    csv_writer.writerow([f"[tensor]{i}", "Input", str(shape), "", ""])

            # Write operators' information
            for i in range(subgraph.OperatorsLength()):
                operator = subgraph.Operators(i)
                operator_name = str(self.get_operator_name(self.model, operator))

                # Get output tensor shape
                output_tensor = subgraph.Tensors(operator.Outputs(0))
                output_shape = [
                    output_tensor.Shape(k) for k in range(output_tensor.ShapeLength())
                ]

                # Compute params and MACs
                params, flops = self.get_params_flops(self.model, operator)
                params_total += int(params)
                flops_total += int(flops)

                # Write operator details
                csv_writer.writerow(
                    [f"[op]{i}", operator_name, str(output_shape), params, flops]
                )

            # Write totals row
            csv_writer.writerow(["Total", "", "", params_total, flops_total])
            logger.debug("Model analysis saved to %s", output_csv_path)

    def plot_flops_distribution(self, output_csv, output_image_path, show_image):
        """
        Visualize MACs distribution and save the generated plot as an image.

        Args:
            output_csv (str): Path to the input CSV file containing layer-wise MACs information.
            output_image_path (str): Path to save the output plot image.
            show_image (bool): Whether to display the plot after generation.
        """
        try:
            from converter.utils.plotting import plot_model_analysis

            plot_model_analysis(output_csv, output_image_path, show_image)
            logger.debug("Model analysis image saved to %s", output_image_path)

        except FileNotFoundError:
            print(f"CSV file not found: {output_csv}")
        except (OSError, ValueError, ImportError, RuntimeError) as e:
            print(f"An error occurred during MACs analysis: {e}")


def analyze_model(
    tflite_filepath, output_dir="./models/generated/analysis", show_image=True
):
    model_analyzer = ModelAnalyzer(tflite_filepath)
    csv_path = f"{output_dir}/model_analysis.csv"
    image_path = f"{output_dir}/model_analysis.png"

    model_analyzer.save_csv(csv_path)
    model_analyzer.plot_flops_distribution(csv_path, image_path, show_image)
