# Copyright (c) 2023-2026 Midea.
# SPDX-License-Identifier: Apache-2.0

import math

import numpy as np
import tflite
from converter.utils import schema
from converter.utils.operator_codegen_support import OperatorCodegenSupport
from converter.utils.tflite_model import (
    builtin_operator_code,
    builtin_operator_name,
    tensor_dimensions,
)

OPERATOR_GENERATOR_METHODS = {
    schema.BuiltinOperator.ADD: "generate_binary_config",
    schema.BuiltinOperator.ARG_MAX: "generate_simple_config",
    schema.BuiltinOperator.ATAN2: "generate_simple_config",
    schema.BuiltinOperator.AVERAGE_POOL_2D: "generate_pool_config",
    schema.BuiltinOperator.BATCH_MATMUL: "generate_batch_matmul_config",
    schema.BuiltinOperator.CONCATENATION: "generate_concatenation_config",
    schema.BuiltinOperator.CONV_2D: "generate_conv_2d_config",
    schema.BuiltinOperator.COS: "generate_simple_config",
    schema.BuiltinOperator.DEPTHWISE_CONV_2D: "generate_depthwise_conv_2d_config",
    schema.BuiltinOperator.DEQUANTIZE: "generate_simple_config",
    schema.BuiltinOperator.DIV: "generate_div_config",
    schema.BuiltinOperator.ELU: "generate_simple_config",
    schema.BuiltinOperator.HARD_SWISH: "generate_simple_config",
    schema.BuiltinOperator.NEG: "generate_simple_config",
    schema.BuiltinOperator.RESIZE_BILINEAR: "generate_resize_bilinear_config",
    schema.BuiltinOperator.FULLY_CONNECTED: "generate_fully_connected_config",
    schema.BuiltinOperator.GELU: "generate_gelu_config",
    schema.BuiltinOperator.GATHER: "generate_gather_config",
    schema.BuiltinOperator.LEAKY_RELU: "generate_leaky_relu_config",
    schema.BuiltinOperator.LOG: "generate_simple_config",
    schema.BuiltinOperator.LOGISTIC: "generate_logistic_config",
    schema.BuiltinOperator.LOG_SOFTMAX: "generate_simple_config",
    schema.BuiltinOperator.MAX_POOL_2D: "generate_pool_config",
    schema.BuiltinOperator.MAXIMUM: "generate_scalar_config",
    schema.BuiltinOperator.MEAN: "generate_simple_config",
    schema.BuiltinOperator.MINIMUM: "generate_scalar_config",
    schema.BuiltinOperator.MUL: "generate_binary_config",
    schema.BuiltinOperator.PACK: "generate_pack_unpack_config",
    schema.BuiltinOperator.PAD: "generate_pad_config",
    schema.BuiltinOperator.PRELU: "generate_binary_config",
    schema.BuiltinOperator.POW: "generate_scalar_config",
    schema.BuiltinOperator.QUANTIZE: "generate_simple_config",
    schema.BuiltinOperator.RELU: "generate_simple_config",
    schema.BuiltinOperator.RESHAPE: "generate_simple_config",
    schema.BuiltinOperator.RSQRT: "generate_simple_config",
    schema.BuiltinOperator.SIN: "generate_simple_config",
    schema.BuiltinOperator.SLICE: "generate_slice_config",
    schema.BuiltinOperator.SOFTMAX: "generate_simple_config",
    schema.BuiltinOperator.SPLIT: "generate_split_config",
    schema.BuiltinOperator.SPLIT_V: "generate_split_v_config",
    schema.BuiltinOperator.SQUARED_DIFFERENCE: "generate_simple_config",
    schema.BuiltinOperator.SQRT: "generate_simple_config",
    schema.BuiltinOperator.STRIDED_SLICE: "generate_strided_slice_config",
    schema.BuiltinOperator.SUB: "generate_binary_config",
    schema.BuiltinOperator.SUM: "generate_sum_config",
    schema.BuiltinOperator.TANH: "generate_simple_config",
    schema.BuiltinOperator.TRANSPOSE: "generate_transpose_config",
    schema.BuiltinOperator.TRANSPOSE_CONV: "generate_transpose_conv_config",
    schema.BuiltinOperator.UNIDIRECTIONAL_SEQUENCE_LSTM: (
        "generate_unidirectional_sequence_lstm_config"
    ),
    schema.BuiltinOperator.UNPACK: "generate_pack_unpack_config",
}


class OperatorConfigGenerator(OperatorCodegenSupport):
    def __init__(
        self,
        model,
        model_name,
        neon,
        hybrid_fp32=False,
        conv_pack4=False,
        quantization_storage="const",
        integer_only=False,
    ):
        super().__init__(model_name)
        self.quantization_storage = quantization_storage
        self.integer_only = integer_only
        self.model = model
        self.neon = neon
        self.hybrid_fp32 = hybrid_fp32
        if neon and conv_pack4:
            raise ValueError("conv_pack4 and neon use different weight layouts")
        self.conv_pack4 = conv_pack4
        self.subgraph = model.Subgraphs(0)
        self.tensor_defined = []
        self.temp_buffer_size = 0

    def get_operator_name(self, operator):
        return builtin_operator_name(self.model, operator)

    def get_tensor_dimensions(self, tensor):
        return tensor_dimensions(tensor)

    def generate_operator(self, model_fp, params_fp, op_index):
        """Dispatch one TFLite operator to its Aidget config generator."""
        operator = self.subgraph.Operators(op_index)
        builtin_code = builtin_operator_code(self.model, operator)
        method_name = OPERATOR_GENERATOR_METHODS.get(builtin_code)
        if method_name is None:
            raise ValueError(
                f"Unsupported operator #{op_index}: {self.get_operator_name(operator)} ({builtin_code})"
            )

        if self.get_operator_name(operator) in {
            "CONCATENATION",
            "PACK",
            "FULLY_CONNECTED",
        }:
            slots = (
                (0,)
                if self.get_operator_name(operator) == "FULLY_CONNECTED"
                else range(operator.InputsLength())
            )
            for slot in slots:
                index = operator.Inputs(slot)
                tensor = self.subgraph.Tensors(index)
                data = self.model.Buffers(tensor.Buffer()).DataAsNumpy()
                if (
                    isinstance(data, np.ndarray)
                    and data.size
                    and index not in self.tensor_defined
                ):
                    self._write_constant_tensor(
                        model_fp, params_fp, op_index, index, data
                    )
        getattr(self, method_name)(model_fp, params_fp, op_index)
        return True

    def _write_config(self, model_fp, op_index, kind, **fields):
        """Emit one C initializer. Field order is also the review order."""
        operator = self.subgraph.Operators(op_index)
        layer_name = f"{self.model_name}_op_{op_index}_{self.get_operator_name(operator)}".lower()
        values = {"identifier": op_index, **fields}
        initializer = ",\n".join(
            f"    .{key:<18} = {value}" for key, value in values.items()
        )
        model_fp.write(
            f"\naidget_{kind}_config_t {layer_name}_config = {{\n{initializer}\n}};\n"
        )

    @staticmethod
    def _config_suffix(tensor_type):
        if tensor_type == tflite.TensorType.FLOAT32:
            return ""
        if tensor_type in (tflite.TensorType.INT8, tflite.TensorType.UINT8):
            return "_q"
        raise ValueError(f"Unsupported input tensor type: {tensor_type}")

    @staticmethod
    def _read_options(operator, options_type):
        table = operator.BuiltinOptions()
        options = options_type()
        options.Init(table.Bytes, table.Pos)
        return options

    def _read_int32_input(self, operator, slot):
        tensor = self.subgraph.Tensors(operator.Inputs(slot))
        return np.frombuffer(
            self.model.Buffers(tensor.Buffer()).DataAsNumpy(), dtype=np.int32
        )

    @staticmethod
    def _c_array(values):
        return "{" + ", ".join(map(str, values)) + "}"

    def generate_simple_config(self, model_fp, params_fp, op_index):
        """Identifier-only configurations share one emission path."""
        operator = self.subgraph.Operators(op_index)
        name = self.get_operator_name(operator).lower()
        kind = name
        if (
            name == "mean"
            and self.subgraph.Tensors(operator.Inputs(0)).Type()
            == tflite.TensorType.FLOAT32
        ):
            rank = self.subgraph.Tensors(operator.Inputs(0)).ShapeLength()
            axes = sorted(
                set(int(axis) % rank for axis in self._read_int32_input(operator, 1))
            )
            if not axes or (
                axes != list(range(axes[0], rank))
                and not (rank == 4 and axes == [1, 2])
            ):
                raise ValueError(
                    "MEAN: floating-point reduction requires trailing axes or NHWC spatial axes [1,2]"
                )
        if name in {
            "relu",
            "hard_swish",
            "reshape",
            "rsqrt",
            "sqrt",
            "squared_difference",
            "elu",
            "mean",
            "softmax",
            "tanh",
            "quantize",
        }:
            suffix = self._config_suffix(
                self.subgraph.Tensors(operator.Inputs(0)).Type()
            )
            kind = (
                ("requantize" if suffix else "quantize")
                if name == "quantize"
                else name + suffix
            )
        self._write_config(model_fp, op_index, kind)

    def _write_constant_tensor(self, model_fp, params_fp, op_index, tensor_index, data):
        """Serialize a constant once, without changing its packing or alignment."""
        tensor = self.subgraph.Tensors(tensor_index)
        suffix = self._config_suffix(tensor.Type())
        dtype = np.float32 if not suffix else np.int8
        weights = np.frombuffer(data, dtype=dtype)
        operator = self.subgraph.Operators(op_index)
        layer_name = (
            f"{self.model_name}_OP_{op_index}_{self.get_operator_name(operator)}"
        )
        address = self.process_shared_weights(layer_name, weights, params_fp)
        shape = ", ".join(str(dim) for dim in self.get_tensor_dimensions(tensor))
        fields = [f".identifier = {tensor_index}", f".tensor_shape = {{{shape}}}"]
        if suffix:
            quant = tensor.Quantization()
            fields.extend(
                [f".zero_point = {quant.ZeroPoint(0)}", f".scale = {quant.Scale(0)}"]
            )
        fields.append(f".p_tensor = (void*){address}")
        model_fp.write(
            f"\naidget_tensor{suffix}_t {self.model_name}_tensor_{tensor_index} = "
            "{" + ", ".join(fields) + "};\n"
        )
        self.tensor_defined.append(tensor_index)

    def generate_binary_config(self, model_fp, params_fp, op_index):
        """ADD/SUB activation and MUL quantization keep their existing policies."""
        operator = self.subgraph.Operators(op_index)
        name = self.get_operator_name(operator).lower()
        input_tensor = self.subgraph.Tensors(operator.Inputs(0))
        suffix = self._config_suffix(input_tensor.Type())
        # Preserve which operands each existing generator serializes, including
        # its treatment of zero buffers. Packing changes require separate tests.
        for slot in range(2):
            index = operator.Inputs(slot)
            tensor = self.subgraph.Tensors(index)
            if index in self.tensor_defined:
                continue
            data = self.model.Buffers(tensor.Buffer()).DataAsNumpy()
            if name == "add":
                selected = isinstance(data, np.ndarray)
            else:
                selected = tensor.Buffer() != 0 and np.any(data != 0)
            if selected:
                self._write_constant_tensor(model_fp, params_fp, op_index, index, data)

        fields = {}
        if name in ("add", "sub"):
            options_type = tflite.AddOptions if name == "add" else tflite.SubOptions
            fields["activation"] = self._read_options(
                operator, options_type
            ).FusedActivationFunction()
        elif suffix:
            input_0 = input_tensor.Quantization().Scale(0)
            input_1 = self.subgraph.Tensors(operator.Inputs(1)).Quantization().Scale(0)
            output = self.subgraph.Tensors(operator.Outputs(0)).Quantization().Scale(0)
            fields["scale_factor"], fields["scale_shift"] = (
                self.calculate_quantized_scale_and_shift(input_0 * input_1 / output)
            )
        self._write_config(model_fp, op_index, name + suffix, **fields)

    def generate_pool_config(self, model_fp, params_fp, op_index):
        operator = self.subgraph.Operators(op_index)
        name = self.get_operator_name(operator).lower()
        input_tensor = self.subgraph.Tensors(operator.Inputs(0))
        output_tensor = self.subgraph.Tensors(operator.Outputs(0))
        options = self._read_options(operator, tflite.Pool2DOptions)
        ph = pw = 0
        if options.Padding() == tflite.Padding.SAME:
            ph = (
                max(
                    0,
                    (output_tensor.Shape(1) - 1) * options.StrideH()
                    + options.FilterHeight()
                    - input_tensor.Shape(1),
                )
                // 2
            )
            pw = (
                max(
                    0,
                    (output_tensor.Shape(2) - 1) * options.StrideW()
                    + options.FilterWidth()
                    - input_tensor.Shape(2),
                )
                // 2
            )
        suffix = (
            self._config_suffix(input_tensor.Type())
            if name == "average_pool_2d"
            else ""
        )
        self._write_config(
            model_fp,
            op_index,
            name + suffix,
            filter_size=f"{{.h = {options.FilterHeight()}, .w = {options.FilterWidth()}}}",
            stride_size=f"{{.h = {options.StrideH()}, .w = {options.StrideW()}}}",
            padding_size=f"{{.h = {ph}, .w = {pw}}}",
            activation=options.FusedActivationFunction(),
        )

    def generate_scalar_config(self, model_fp, params_fp, op_index):
        operator = self.subgraph.Operators(op_index)
        name = self.get_operator_name(operator).lower()
        tensor = self.subgraph.Tensors(operator.Inputs(1))
        data = self.model.Buffers(tensor.Buffer()).DataAsNumpy()
        value = np.frombuffer(data, dtype=np.float32)[0]
        field = "exponent" if name == "pow" else "num"
        self._write_config(model_fp, op_index, name, **{field: value})

    def generate_gelu_config(self, model_fp, params_fp, op_index):
        options = self._read_options(
            self.subgraph.Operators(op_index), tflite.GeluOptions
        )
        self._write_config(
            model_fp, op_index, "gelu", approximate=int(options.Approximate())
        )

    def generate_batch_matmul_config(self, model_fp, params_fp, op_index):
        operator = self.subgraph.Operators(op_index)
        options = self._read_options(operator, tflite.BatchMatMulOptions)
        constant_second = False
        for slot in range(2):
            index = operator.Inputs(slot)
            tensor = self.subgraph.Tensors(index)
            data = self.model.Buffers(tensor.Buffer()).DataAsNumpy()
            if isinstance(data, np.ndarray) and data.size:
                if slot == 1:
                    constant_second = True
                if index not in self.tensor_defined:
                    self._write_constant_tensor(
                        model_fp, params_fp, op_index, index, data
                    )
        self._write_config(
            model_fp,
            op_index,
            "batch_matmul",
            input_1_is_weight=int(constant_second),
            adj_x=int(options.AdjX()),
            adj_y=int(options.AdjY()),
        )

    def generate_resize_bilinear_config(self, model_fp, params_fp, op_index):
        operator = self.subgraph.Operators(op_index)
        options = self._read_options(operator, tflite.ResizeBilinearOptions)
        if options.AlignCorners() and options.HalfPixelCenters():
            raise ValueError("RESIZE_BILINEAR: incompatible coordinate modes")
        self._write_config(
            model_fp,
            op_index,
            "resize_bilinear",
            align_corners=str(bool(options.AlignCorners())).lower(),
            half_pixel_centers=str(bool(options.HalfPixelCenters())).lower(),
        )

    def generate_concatenation_config(self, model_fp, params_fp, op_index):
        operator = self.subgraph.Operators(op_index)
        input_tensor = self.subgraph.Tensors(operator.Inputs(0))
        config = """"""
        if input_tensor.Type() == tflite.TensorType.FLOAT32:
            config = """
aidget_concatenation_config_t <layer_name>_config = {
    .identifier         = <identifier>,
    .input_num          = <input_num>,
    .axis               = <axis>
};"""
        elif input_tensor.Type() in [tflite.TensorType.INT8, tflite.TensorType.UINT8]:
            config = """
aidget_concatenation_q_config_t <layer_name>_config = {
    .identifier         = <identifier>,
    .input_num          = <input_num>,
    .axis               = <axis>
};"""
        op_name = str(self.get_operator_name(operator))
        layer_name = f"{self.model_name}_OP_{op_index}_{op_name}"
        input_num = operator.InputsLength()
        config = config.replace("<layer_name>", layer_name.lower())
        config = config.replace("<identifier>", str(op_index))
        config = config.replace("<input_num>", str(input_num))

        concat_option = self._read_options(operator, tflite.ConcatenationOptions)

        shape_length = len(input_tensor.ShapeAsNumpy())
        axis_adjust_dict = {4: 0, 3: 1, 2: 2, 5: -1}
        config = config.replace(
            "<axis>",
            str(
                int(concat_option.Axis()) % shape_length
                + axis_adjust_dict[shape_length]
            ),
        )

        model_fp.write(config + "\n")

    def generate_conv_2d_config(self, model_fp, params_fp, op_index):
        model = self.model
        model_name = self.model_name
        subgraph = model.Subgraphs(0)
        operator = subgraph.Operators(op_index)
        op_name = self.get_operator_name(operator)
        layer_name = f"{model_name}_OP_{op_index}_{op_name}"
        input_tensor, output_tensor = (
            subgraph.Tensors(operator.Inputs(0)),
            subgraph.Tensors(operator.Outputs(0)),
        )
        weight_tensor = subgraph.Tensors(operator.Inputs(1))
        weight_buffer = model.Buffers(weight_tensor.Buffer())
        weight_type = weight_tensor.Type()
        quantized_types = {tflite.TensorType.INT8, tflite.TensorType.UINT8}
        weight_is_quantized = weight_type in quantized_types
        is_quantized = (
            input_tensor.Type() in quantized_types
            and output_tensor.Type() in quantized_types
        )
        is_hybrid = (
            input_tensor.Type() == tflite.TensorType.FLOAT32
            and output_tensor.Type() == tflite.TensorType.FLOAT32
            and weight_is_quantized
        )

        if is_hybrid and weight_type != tflite.TensorType.INT8:
            raise ValueError("Hybrid CONV_2D currently requires INT8 weights")
        if weight_is_quantized and not (is_quantized or is_hybrid):
            raise ValueError(
                "Unsupported CONV_2D activation and quantized weight combination"
            )

        expand_hybrid = is_hybrid and self.hybrid_fp32
        if expand_hybrid:
            is_hybrid = False

        # Packed layouts always contain bias lanes, including bias-free operators.
        biases = np.zeros(
            int(weight_tensor.Shape(0)),
            dtype=np.int32 if weight_is_quantized else np.float32,
        )
        if operator.InputsLength() > 2 and operator.Inputs(2) >= 0:
            has_bias = True
            bias_tensor = subgraph.Tensors(operator.Inputs(2))
            biases = np.frombuffer(
                model.Buffers(bias_tensor.Buffer()).DataAsNumpy(),
                dtype=(
                    np.float32
                    if bias_tensor.Type() == tflite.TensorType.FLOAT32
                    else np.int32
                ),
            )
            if not self.neon or is_hybrid:
                p_weight = self.process_weights(layer_name, biases, "bias", params_fp)
        else:
            has_bias = False

        if weight_type in {tflite.TensorType.FLOAT32}:
            weights = np.frombuffer(weight_buffer.DataAsNumpy(), dtype=np.float32)
        elif weight_type in {tflite.TensorType.INT8}:
            weights = np.frombuffer(weight_buffer.DataAsNumpy(), dtype=np.int8)
        elif weight_type in {tflite.TensorType.UINT8}:
            weights = np.frombuffer(weight_buffer.DataAsNumpy(), dtype=np.uint8)
        else:
            raise ValueError(f"Unsupported CONV_2D weight type: {weight_type}")

        if expand_hybrid:
            from converter.utils.hybrid import expand_conv_weights

            weights = expand_conv_weights(weights, weight_tensor)

        if self.conv_pack4 and not is_hybrid and not is_quantized:
            weights = self.pack_four_rows(weights, int(weight_tensor.Shape(0)))

        if self.neon and not is_hybrid:
            reordering = "true"
            if not is_quantized:
                weight_shape = weight_tensor.ShapeAsNumpy()
                nc = weight_shape[0]
                kc = weight_shape[1] * weight_shape[2] * weight_shape[3]
                weights_reordering = self.weight_reorder(
                    weights, kc, nc, nr=8, transpose=True
                )
                p_weight = self.process_weights_xnn_f32(
                    layer_name, biases, weights_reordering, nc, kc, params_fp
                )
            else:
                weight_shape = weight_tensor.ShapeAsNumpy()
                nc = weight_shape[0]
                kc = weight_shape[1] * weight_shape[2] * weight_shape[3]

                input_scale = input_tensor.Quantization().Scale(0)
                output_scale = output_tensor.Quantization().Scale(0)
                weight_scale = weight_tensor.Quantization().Scale(0)

                weights_reordering = self.weight_reorder(
                    weights, kc, nc, nr=8, transpose=True
                )
                weights_reordering_t = self.weight_transpose_8x8(
                    weights_reordering, kc, nc
                )

                weight_matrix = weights.reshape(nc, kc)
                input_zero_point = input_tensor.Quantization().ZeroPoint(0)
                input_zero_point_array = np.full(kc, input_zero_point)
                intermediate_result = input_zero_point_array @ weight_matrix.T
                biases_add_zb = (-intermediate_result + biases).astype(np.int32)
                combined_scale = input_scale * weight_scale / output_scale
                p_weight = self.process_weights_xnn_qc8w(
                    layer_name,
                    biases_add_zb,
                    weights_reordering_t,
                    combined_scale,
                    nc,
                    kc,
                    params_fp,
                )

        else:
            reordering = "false"
            if not has_bias:
                p_weight = self.process_weights(
                    layer_name, weights, "weight", params_fp
                )
            else:
                self.process_weights(layer_name, weights, "weight", params_fp)

        # Gather operator parameters
        conv_options = tflite.Conv2DOptions()
        conv_options.Init(
            operator.BuiltinOptions().Bytes, operator.BuiltinOptions().Pos
        )
        activation = conv_options.FusedActivationFunction()
        stride_h, stride_w = conv_options.StrideH(), conv_options.StrideW()
        dilation_h, dilation_w = (
            conv_options.DilationHFactor(),
            conv_options.DilationWFactor(),
        )
        padding = conv_options.Padding()

        # Compute padding sizes
        input_height, input_width = input_tensor.ShapeAsNumpy()[1:3]
        output_height, output_width = output_tensor.ShapeAsNumpy()[1:3]
        filter_shape = weight_tensor.ShapeAsNumpy()
        filter_height, filter_width = filter_shape[1:3]
        grouped = filter_shape[3] != input_tensor.ShapeAsNumpy()[3]
        if grouped:
            raise ValueError(
                "Grouped CONV_2D is not supported by the selected runtime kernels"
            )
        if padding == 0:  # SAME
            pad_h = (
                max(
                    (output_height - 1) * stride_h
                    + (filter_height - 1) * dilation_h
                    + 1
                    - input_height,
                    0,
                )
                // 2
            )
            pad_w = (
                max(
                    (output_width - 1) * stride_w
                    + (filter_width - 1) * dilation_w
                    + 1
                    - input_width,
                    0,
                )
                // 2
            )
        else:  # VALID
            pad_h, pad_w = 0, 0

        if is_quantized:
            # Handle quantization-specific parameters
            filter_zero_point = weight_tensor.Quantization().ZeroPoint(0)
            output_scale = output_tensor.Quantization().Scale(0)
            bias_scales = bias_tensor.Quantization().ScaleAsNumpy()
            scale_factors, scale_shifts = [], []

            for bias_scale in bias_scales:
                scale_factor, scale_shift = self.calculate_quantized_scale_and_shift(
                    bias_scale / output_scale
                )
                scale_factors.append(scale_factor)
                scale_shifts.append(scale_shift)

            bias_scales = np.frombuffer(
                bias_tensor.Quantization().ScaleAsNumpy(), dtype=np.float32
            )
            biases_array_name = f"{layer_name.lower()}_biases"
            if self.integer_only:
                biases_array_name = "NULL"
            else:
                self.write_static_array(
                    "float", biases_array_name, bias_scales, model_fp
                )

            scale_factor_array_name = f"{layer_name.lower()}_scale_factor"
            self.write_static_array(
                "int32_t", scale_factor_array_name, scale_factors, model_fp
            )

            scale_shift_array_name = f"{layer_name.lower()}_scale_shift"
            self.write_static_array(
                "int32_t", scale_shift_array_name, scale_shifts, model_fp
            )

            config = f"""
aidget_conv_2d_q_config_t {layer_name.lower()}_config = {{
    .identifier         = {op_index},
    .p_weight           = {p_weight},
    .filter_size        = {{.h = {filter_height}, .w = {filter_width}}},
    .stride_size        = {{.h = {stride_h}, .w = {stride_w}}},
    .dilation_size      = {{.h = {dilation_h}, .w = {dilation_w}}},
    .padding_size       = {{.h = {pad_h}, .w = {pad_w}}},
    .bias_scale         = {biases_array_name},
    .scale_factor       = {scale_factor_array_name},
    .scale_shift        = {scale_shift_array_name},
    .filter_zero_point  = {filter_zero_point},
    .per_tensor         = {1 if len(bias_scales) == 1 else 0},
    .has_bias           = {"true" if has_bias else "false"},
    .reordering         = {reordering},
    .activation         = {activation}
}};
"""
        else:
            if is_hybrid:
                weight_scales = weight_tensor.Quantization().ScaleAsNumpy()
                if not isinstance(weight_scales, np.ndarray) or weight_scales.size == 0:
                    raise ValueError("Hybrid CONV_2D weights are missing scales")
                weight_scales_name = f"{layer_name.lower()}_weight_scales"
                self.write_static_array(
                    "float", weight_scales_name, weight_scales, model_fp
                )
                filter_zero_point = weight_tensor.Quantization().ZeroPoint(0)
                weight_scale_count = len(weight_scales)
            else:
                weight_scales_name = "NULL"
                filter_zero_point = 0
                weight_scale_count = 1
            config = f"""
aidget_conv_2d_config_t {layer_name.lower()}_config = {{
    .identifier         = {op_index},
    .p_weight           = {p_weight},
    .filter_size        = {{.h = {filter_height}, .w = {filter_width}}},
    .stride_size        = {{.h = {stride_h}, .w = {stride_w}}},
    .dilation_size      = {{.h = {dilation_h}, .w = {dilation_w}}},
    .padding_size       = {{.h = {pad_h}, .w = {pad_w}}},
    .weight_scales      = {weight_scales_name},
    .filter_zero_point  = {filter_zero_point},
    .per_tensor         = {1 if weight_scale_count == 1 else 0},
    .hybrid             = {"true" if is_hybrid else "false"},
    .has_bias           = {"true" if has_bias else "false"},
    .reordering         = {reordering},
    .activation         = {activation}
}};
"""
        model_fp.write(config)

    def generate_depthwise_conv_2d_config(self, model_fp, params_fp, op_index):
        model = self.model
        model_name = self.model_name
        subgraph = model.Subgraphs(0)
        operator = subgraph.Operators(op_index)
        op_name = self.get_operator_name(operator)
        layer_name = f"{model_name}_OP_{op_index}_{op_name}"

        # Extract biases if present
        if operator.InputsLength() > 2:
            has_bias = True
            bias_tensor = subgraph.Tensors(operator.Inputs(2))
            biases = np.frombuffer(
                model.Buffers(bias_tensor.Buffer()).DataAsNumpy(),
                dtype=(
                    np.float32
                    if bias_tensor.Type() == tflite.TensorType.FLOAT32
                    else np.int32
                ),
            )
            p_bias = self.process_weights(layer_name, biases, "bias", params_fp)
        else:
            has_bias = False

        # Extract weights
        weight_tensor = subgraph.Tensors(operator.Inputs(1))
        weights = np.frombuffer(
            model.Buffers(weight_tensor.Buffer()).DataAsNumpy(),
            dtype=(
                np.float32
                if weight_tensor.Type() == tflite.TensorType.FLOAT32
                else np.int8
            ),
        )
        weight_type = weight_tensor.Type()
        is_quantized = weight_type in [tflite.TensorType.INT8, tflite.TensorType.UINT8]
        p_weight = self.process_weights(layer_name, weights, "weight", params_fp)

        # Gather operator parameters
        depthwise_conv_options = tflite.DepthwiseConv2DOptions()
        depthwise_conv_options.Init(
            operator.BuiltinOptions().Bytes, operator.BuiltinOptions().Pos
        )
        activation = depthwise_conv_options.FusedActivationFunction()
        stride_h, stride_w = (
            depthwise_conv_options.StrideH(),
            depthwise_conv_options.StrideW(),
        )
        dilation_h, dilation_w = (
            depthwise_conv_options.DilationHFactor(),
            depthwise_conv_options.DilationWFactor(),
        )
        padding = depthwise_conv_options.Padding()
        depth_multiplier = depthwise_conv_options.DepthMultiplier()

        # Compute padding sizes
        input_tensor, output_tensor = (
            subgraph.Tensors(operator.Inputs(0)),
            subgraph.Tensors(operator.Outputs(0)),
        )
        input_height, input_width = input_tensor.ShapeAsNumpy()[1:3]
        output_height, output_width = output_tensor.ShapeAsNumpy()[1:3]
        filter_height, filter_width = weight_tensor.ShapeAsNumpy()[1:3]
        if padding == 0:  # SAME
            pad_h = (
                max(
                    (output_height - 1) * stride_h
                    + (filter_height - 1) * dilation_h
                    + 1
                    - input_height,
                    0,
                )
                // 2
            )
            pad_w = (
                max(
                    (output_width - 1) * stride_w
                    + (filter_width - 1) * dilation_w
                    + 1
                    - input_width,
                    0,
                )
                // 2
            )
        else:  # VALID
            pad_h, pad_w = 0, 0

        if is_quantized:
            # Handle quantization-specific parameters
            filter_zero_point = weight_tensor.Quantization().ZeroPoint(0)
            output_scale = output_tensor.Quantization().Scale(0)
            bias_scales = bias_tensor.Quantization().ScaleAsNumpy()
            scale_factors, scale_shifts = [], []

            for bias_scale in bias_scales:
                scale_factor, scale_shift = self.calculate_quantized_scale_and_shift(
                    bias_scale / output_scale
                )
                scale_factors.append(scale_factor)
                scale_shifts.append(scale_shift)

            bias_scale_array_name = f"{layer_name.lower()}_bias_scale"
            if self.integer_only:
                bias_scale_array_name = "NULL"
            else:
                self.write_static_array(
                    "float", bias_scale_array_name, bias_scales, model_fp
                )

            scale_factor_array_name = f"{layer_name.lower()}_scale_factor"
            self.write_static_array(
                "int32_t", scale_factor_array_name, scale_factors, model_fp
            )

            scale_shift_array_name = f"{layer_name.lower()}_scale_shift"
            self.write_static_array(
                "int32_t", scale_shift_array_name, scale_shifts, model_fp
            )

            config = f"""
aidget_depthwise_conv_2d_q_config_t {layer_name.lower()}_config = {{
    .identifier         = {op_index},
    .p_weight           = {p_weight if not has_bias else p_bias},
    .filter_size        = {{.h = {filter_height}, .w = {filter_width}}},
    .stride_size        = {{.h = {stride_h}, .w = {stride_w}}},
    .dilation_size      = {{.h = {dilation_h}, .w = {dilation_w}}},
    .padding_size       = {{.h = {pad_h}, .w = {pad_w}}},
    .bias_scale         = {bias_scale_array_name},
    .scale_factor       = {scale_factor_array_name},
    .scale_shift        = {scale_shift_array_name},
    .filter_zero_point  = {filter_zero_point},
    .depth_multiplier   = {depth_multiplier},
    .per_tensor         = {1 if len(bias_scales) == 1 else 0},
    .has_bias           = {"true" if has_bias else "false"},
    .activation         = {activation}
}};
"""
        else:
            config = f"""
aidget_depthwise_conv_2d_config_t {layer_name.lower()}_config = {{
    .identifier         = {op_index},
    .p_weight           = {p_weight if not has_bias else p_bias},
    .filter_size        = {{.h = {filter_height}, .w = {filter_width}}},
    .stride_size        = {{.h = {stride_h}, .w = {stride_w}}},
    .dilation_size      = {{.h = {dilation_h}, .w = {dilation_w}}},
    .padding_size       = {{.h = {pad_h}, .w = {pad_w}}},
    .depth_multiplier   = {depth_multiplier},
    .has_bias           = {"true" if has_bias else "false"},
    .activation         = {activation}
}};
"""
        model_fp.write(config + "\n")

    def generate_div_config(self, model_fp, params_fp, op_index):
        model = self.model
        model_name = self.model_name
        subgraph = model.Subgraphs(0)
        operator = subgraph.Operators(op_index)
        config = """
aidget_div_config_t <layer_name>_config = {
    .identifier         = <identifier>
};"""
        op_name = str(self.get_operator_name(operator))
        layer_name = f"{model_name}_OP_{op_index}_{op_name}"
        config = config.replace("<layer_name>", layer_name.lower())
        config = config.replace("<identifier>", str(op_index))

        tensor_second = subgraph.Tensors(operator.Inputs(1))
        if tensor_second.Buffer() != 0:
            tensor_index = operator.Inputs(1)  # Weights are the second operator input.
            weight_tensor = subgraph.Tensors(tensor_index)
            weight_buffer = model.Buffers(weight_tensor.Buffer())
            weights = np.frombuffer(weight_buffer.DataAsNumpy(), dtype=np.float32)
            p_weight = self.process_weights(layer_name, weights, "weight", params_fp)
            config = config.replace("<p_weight>", p_weight)

            tensor_info = ""
            if tensor_second.Type() == tflite.TensorType.FLOAT32:
                tensor_info = (
                    "\naidget_tensor_t   "
                    + model_name
                    + "_tensor_<tensor_location> = {.identifier = <tensor_location>, .tensor_shape = <tensor_shape>, .p_tensor = <p_tensor>};\n"
                )
            elif tensor_second.Type() in [
                tflite.TensorType.INT8,
                tflite.TensorType.UINT8,
            ]:
                tensor_info = (
                    "\naidget_tensor_q_t "
                    + model_name
                    + "_tensor_<tensor_location> = {.identifier = <tensor_location>, .tensor_shape = <tensor_shape>, \
                        .zero_point = <zero_point>, .scale = <scale>, .p_tensor = <p_tensor>};\n"
                )
                zero_point = tensor_second.Quantization().ZeroPoint(0)
                scale = tensor_second.Quantization().Scale(0)
                tensor_info = tensor_info.replace("<zero_point>", str(zero_point))
                tensor_info = tensor_info.replace("<scale>", str(scale))

            tensor_info = tensor_info.replace(
                "<tensor_location>", str(operator.Inputs(1))
            )
            if len(tensor_second.ShapeAsNumpy()) == 1:
                channel = tensor_second.ShapeAsNumpy()[-1:][0]
                tensor_info = tensor_info.replace(
                    "<tensor_shape>", f"{{1, 1, 1,  {str(channel)}}}"
                )
            else:
                batch, height, width, channel = self.get_tensor_dimensions(
                    tensor_second
                )
                tensor_info = tensor_info.replace(
                    "<tensor_shape>",
                    f"{{{str(batch)}, {str(height)}, {str(width)}, {str(channel)}}}",
                )

            tensor_info = tensor_info.replace("<p_tensor>", "(void*)" + p_weight)
            model_fp.write(tensor_info)
        model_fp.write(config + "\n")

    def generate_fully_connected_config(self, model_fp, params_fp, op_index):
        model = self.model
        model_name = self.model_name
        subgraph = model.Subgraphs(0)
        operator = subgraph.Operators(op_index)
        op_name = self.get_operator_name(operator)
        layer_name = f"{model_name}_OP_{op_index}_{op_name}"
        weight_tensor = subgraph.Tensors(operator.Inputs(1))
        if weight_tensor.Type() == tflite.TensorType.FLOAT32:
            config = f"""
aidget_fully_connected_config_t {layer_name.lower()}_config = {{
    .identifier         = {op_index},
    .p_weight           = <p_weight>,
    .input_nodes        = <input_nodes>,
    .output_nodes       = <output_nodes>,
    .has_bias           = <has_bias>,
    .reordering         = <reordering>,
    .activation         = <activation>
}};"""
        elif weight_tensor.Type() in [tflite.TensorType.INT8, tflite.TensorType.UINT8]:
            config = f"""
aidget_fully_connected_q_config_t {layer_name.lower()}_config = {{
    .identifier         = {op_index},
    .p_weight           = <p_weight>,
    .input_nodes        = <input_nodes>,
    .output_nodes       = <output_nodes>,
    .weight_scale       = <weight_scale>,
    .bias_scale         = <bias_scale>,
    .scale_factor       = <scale_factor>,
    .scale_shift        = <scale_shift>,
    .has_bias           = <has_bias>,
    .reordering         = <reordering>,
    .activation         = <activation>
}};"""
        tensor_index = operator.Inputs(1)
        weight_tensor = subgraph.Tensors(tensor_index)
        weight_buffer = model.Buffers(weight_tensor.Buffer())
        config = config.replace("<input_nodes>", str(weight_tensor.ShapeAsNumpy()[1]))
        config = config.replace("<output_nodes>", str(weight_tensor.ShapeAsNumpy()[0]))
        biases = np.zeros(
            int(weight_tensor.Shape(0)),
            dtype=np.float32 if weight_tensor.Type() == tflite.TensorType.FLOAT32 else np.int32,
        )

        if weight_tensor.Type() == tflite.TensorType.FLOAT32:
            weights = np.frombuffer(weight_buffer.DataAsNumpy(), dtype=np.float32)
        elif weight_tensor.Type() in [tflite.TensorType.INT8, tflite.TensorType.UINT8]:
            weights = np.frombuffer(weight_buffer.DataAsNumpy(), dtype=np.int8)

        if operator.InputsLength() > 2:
            tensor_index = operator.Inputs(2)
            if tensor_index >= 0:
                has_bias = True
                bias_tensor = subgraph.Tensors(tensor_index)
                bias_buffer = model.Buffers(bias_tensor.Buffer())
                if bias_tensor.Type() == tflite.TensorType.FLOAT32:
                    biases = np.frombuffer(bias_buffer.DataAsNumpy(), dtype=np.float32)
                elif bias_tensor.Type() in [tflite.TensorType.INT32]:
                    biases = np.frombuffer(bias_buffer.DataAsNumpy(), dtype=np.int32)
                    scale = bias_tensor.Quantization().Scale(0)
                    config = config.replace("<bias_scale>", str(scale))
                if (
                    bias_tensor.Type() == tflite.TensorType.FLOAT32
                    and not self.neon
                    and not np.any(biases)
                ):
                    has_bias = False
                if not self.neon and has_bias:
                    p_bias = self.process_weights(layer_name, biases, "bias", params_fp)
                    config = config.replace("<p_weight>", p_bias)
            else:
                has_bias = False
        else:
            has_bias = False

        if has_bias:
            config = config.replace("<has_bias>", str("true"))
        else:
            config = config.replace("<has_bias>", str("false"))

        if weight_tensor.Type() in [tflite.TensorType.INT8, tflite.TensorType.UINT8]:
            weight_scale = weight_tensor.Quantization().Scale(0)
            config = config.replace("<weight_scale>", str(weight_scale))

            input_tensor = subgraph.Tensors(operator.Inputs(0))
            input_scale = input_tensor.Quantization().Scale(0)

            output_tensor = subgraph.Tensors(operator.Outputs(0))
            output_scale = output_tensor.Quantization().Scale(0)

            scale_factor, scale_shift = self.calculate_quantized_scale_and_shift(
                input_scale * weight_scale / output_scale
            )
            config = config.replace("<scale_factor>", str(scale_factor))
            config = config.replace("<scale_shift>", str(scale_shift))

        if self.neon:
            config = config.replace("<reordering>", str("true"))
            weight_shape = weight_tensor.ShapeAsNumpy()
            kc = weight_shape[1]
            nc = weight_shape[0]
            if weight_tensor.Type() == tflite.TensorType.FLOAT32:
                weights_reordering = self.weight_reorder(
                    weights, kc, nc, nr=8, transpose=True
                )
                p_weight = self.process_weights_xnn_f32(
                    layer_name, biases, weights_reordering, nc, kc, params_fp
                )
                config = config.replace("<p_weight>", p_weight)
            else:
                weights_reordering = self.weight_reorder(
                    weights, kc, nc, nr=8, transpose=True
                )
                weights_reordering_t = self.weight_transpose_8x8(
                    weights_reordering, kc, nc
                )
                weight_matrix = weights.reshape(nc, kc)
                input_zero_point = input_tensor.Quantization().ZeroPoint(0)
                input_zero_point_array = np.full(kc, input_zero_point)
                intermediate_result = input_zero_point_array @ weight_matrix.T
                biases_add_zb = (-intermediate_result + biases).astype(np.int32)
                combined_scale = input_scale * weight_scale / output_scale
                p_weight = self.process_weights_xnn_qc8w(
                    layer_name,
                    biases_add_zb,
                    weights_reordering_t,
                    combined_scale,
                    nc,
                    kc,
                    params_fp,
                )
                config = config.replace("<p_weight>", p_weight)
        else:
            config = config.replace("<reordering>", str("false"))
            p_weight = (
                self.process_weights(layer_name, weights, "weight", params_fp)
                if has_bias
                else self.process_shared_weights(layer_name, weights, params_fp)
            )
            if not has_bias:
                config = config.replace("<p_weight>", p_weight)

        fc_options = self._read_options(operator, tflite.FullyConnectedOptions)
        activation = fc_options.FusedActivationFunction()
        config = config.replace("<activation>", str(activation))
        model_fp.write(config + "\n")

    def generate_gather_config(self, model_fp, params_fp, op_index):
        # to do :position batch_nums
        model = self.model
        model_name = self.model_name
        subgraph = model.Subgraphs(0)
        operator = subgraph.Operators(op_index)
        input_tensor = subgraph.Tensors(operator.Inputs(0))
        config = """"""
        if input_tensor.Type() == tflite.TensorType.FLOAT32:
            config = """
aidget_gather_config_t <layer_name>_config = {
    .identifier         = <identifier>,
    .input              = <input>,
    .positions          = <positions>,
    .axis               = <axis>
};"""
        elif input_tensor.Type() in [tflite.TensorType.INT8, tflite.TensorType.UINT8]:
            config = """
aidget_gather_q_config_t <layer_name>_config = {
    .identifier         = <identifier>,
    .input              = <input>,
    .positions          = <positions>,
    .axis               = <axis>
};"""
        op_name = str(self.get_operator_name(operator))
        layer_name = f"{model_name}_OP_{op_index}_{op_name}"
        config = config.replace("<layer_name>", layer_name.lower())
        config = config.replace("<identifier>", str(op_index))
        positions_tensor = model.Subgraphs(0).Tensors(operator.Inputs(1))
        positions_buffer = model.Buffers(positions_tensor.Buffer())
        if isinstance(positions_buffer.DataAsNumpy(), np.ndarray):
            config = config.replace("<input>", "NULL")
            tensor_index = operator.Inputs(1)
            if tensor_index not in self.tensor_defined:
                positions_array = np.frombuffer(
                    positions_buffer.DataAsNumpy(), dtype=np.int32
                )
                p_weight = self.process_weights(
                    layer_name, positions_array, "weight", params_fp
                )
                shape_str = self._c_array(self.get_tensor_dimensions(positions_tensor))
                tensor_info = (
                    f"\naidget_tensor_t {self.model_name}_tensor_{tensor_index} = "
                    f"{{.identifier = {tensor_index}, .tensor_shape = {shape_str}, .p_tensor = {p_weight}}};\n"
                )
                model_fp.write(tensor_info)
                self.tensor_defined.append(tensor_index)

            config = config.replace(
                "<positions>", "&" + self.model_name + "_tensor_" + str(tensor_index)
            )
        else:
            config = config.replace("<positions>", "NULL")
            tensor_index = operator.Inputs(0)
            if tensor_index not in self.tensor_defined:
                weight_tensor = model.Subgraphs(0).Tensors(operator.Inputs(0))
                weights = np.frombuffer(
                    model.Buffers(weight_tensor.Buffer()).DataAsNumpy(),
                    dtype=np.float32,
                )
                p_weight = self.process_shared_weights(layer_name, weights, params_fp)
                tensor_shape = self.get_tensor_dimensions(weight_tensor)
                batch, height, width, channel = tensor_shape
                shape_str = f"{{{batch}, {height}, {width}, {channel}}}"
                tensor_info = (
                    f"\naidget_tensor_t {self.model_name}_tensor_{tensor_index} = "
                    f"{{.identifier = {tensor_index}, .tensor_shape = {shape_str}, .p_tensor = {p_weight}}};\n"
                )
                model_fp.write(tensor_info)
                self.tensor_defined.append(tensor_index)
            config = config.replace(
                "<input>", "&" + self.model_name + "_tensor_" + str(tensor_index)
            )

        gather_option = self._read_options(operator, tflite.GatherOptions)
        if (
            gather_option.BatchDims() != 0
            or positions_tensor.Type() != tflite.TensorType.INT32
        ):
            raise ValueError("GATHER requires INT32 positions and batch_dims=0")
        shape_length = len(input_tensor.ShapeAsNumpy())
        axis_adjust_dict = {4: 0, 3: 1, 2: 2, 5: -1}
        config = config.replace(
            "<axis>",
            str(gather_option.Axis() % shape_length + axis_adjust_dict[shape_length]),
        )

        model_fp.write(config + "\n")

    def generate_leaky_relu_config(self, model_fp, params_fp, op_index):
        # The runtime uses fixed alpha=0.1; preflight rejects other coefficients.
        self._write_config(model_fp, op_index, "leaky_relu")

    def generate_logistic_config(self, model_fp, params_fp, op_index):
        operator = self.subgraph.Operators(op_index)
        tensor = self.subgraph.Tensors(operator.Inputs(0))
        suffix = self._config_suffix(tensor.Type())
        fields = {}
        if suffix:
            integer_bits = 4
            real_scale = tensor.Quantization().Scale(0) * (1 << (31 - integer_bits))
            fraction, shift = math.frexp(real_scale)
            fields = {
                "mInputRangeRadius": self.calculate_input_radius(
                    integer_bits, shift, 31
                ),
                "mInputMultiplier": round(fraction * (1 << 31)),
                "mInputLeftShift": shift,
            }
        self._write_config(model_fp, op_index, "logistic" + suffix, **fields)

    def generate_pad_config(self, model_fp, params_fp, op_index):
        operator = self.subgraph.Operators(op_index)
        tensor = self.subgraph.Tensors(operator.Inputs(0))
        paddings = self._read_int32_input(operator, 1).tolist()
        if len(paddings) not in (2, 4, 6, 8):
            raise ValueError("PAD: unsupported padding shape")
        self._write_config(
            model_fp,
            op_index,
            "pad" + self._config_suffix(tensor.Type()),
            paddings=self._c_array([0] * (8 - len(paddings)) + paddings),
        )

    def generate_slice_config(self, model_fp, param_fp, op_index):
        operator = self.subgraph.Operators(op_index)
        tensor = self.subgraph.Tensors(operator.Inputs(0))
        begin = self._read_int32_input(operator, 1).tolist()
        if len(begin) not in (2, 3, 4, 5):
            raise ValueError("SLICE: unsupported index shape")
        self._write_config(
            model_fp,
            op_index,
            "slice" + self._config_suffix(tensor.Type()),
            begin=self._c_array([0] * (4 - len(begin)) + begin[-4:]),
        )

    def quantize_multiplier_greater_than_one(self, double_multiplier):
        quantized_multiplier = 0
        shift = 0
        if double_multiplier == 0.0:
            return quantized_multiplier, shift
        q, shift = math.frexp(double_multiplier)
        q_fixed = round(q * (1 << 31))
        if q_fixed == (1 << 31):
            q_fixed //= 2
            shift += 1
        if shift < -31:
            shift = 0
            q_fixed = 0
        quantized_multiplier = int(q_fixed)
        return quantized_multiplier, shift

    def generate_split_config(self, model_fp, params_fp, op_index):
        operator = self.subgraph.Operators(op_index)
        input_tensor = self.subgraph.Tensors(operator.Inputs(1))
        config_template = """
aidget_split{q_suffix}_config_t {layer_name}_config = {{
    .identifier         = {identifier},
    .num_splits         = {num_splits},
    .axis               = {axis}
}};"""

        q_suffix = (
            "_q"
            if input_tensor.Type() in [tflite.TensorType.INT8, tflite.TensorType.UINT8]
            else ""
        )

        op_name = self.get_operator_name(operator)
        layer_name = f"{self.model_name}_op_{op_index}_{op_name.lower()}"
        axis_tensor = self.model.Subgraphs(0).Tensors(operator.Inputs(0))
        axis_array = np.frombuffer(
            self.model.Buffers(axis_tensor.Buffer()).DataAsNumpy(), dtype=np.int32
        )
        shape_length = len(input_tensor.ShapeAsNumpy())
        axis_adjust_dict = {4: 0, 3: 1, 2: 2, 5: -1}

        axis = (
            3 if axis_array[0] == -1 else axis_array[0] + axis_adjust_dict[shape_length]
        )

        split_options = self._read_options(operator, tflite.SplitOptions)
        num_splits = split_options.NumSplits()

        model_fp.write(
            config_template.format(
                q_suffix=q_suffix,
                layer_name=layer_name,
                identifier=op_index,
                num_splits=num_splits,
                axis=axis,
            )
        )
        model_fp.write("\n")

    def generate_split_v_config(self, model_fp, params_fp, op_index):
        operator = self.subgraph.Operators(op_index)
        input_tensor = self.subgraph.Tensors(operator.Inputs(0))
        config = """"""
        if input_tensor.Type() == tflite.TensorType.FLOAT32:
            config = """
aidget_split_v_config_t <layer_name>_config = {
    .identifier         = <identifier>,
    .num_splits         = <num_splits>,
    .axis               = <axis>
};"""
        elif input_tensor.Type() in [tflite.TensorType.INT8, tflite.TensorType.UINT8]:
            config = """
aidget_split_v_q_config_t <layer_name>_config = {
    .identifier         = <identifier>,
    .num_splits         = <num_splits>,
    .axis               = <axis>
};"""
        op_name = str(self.get_operator_name(operator))
        layer_name = f"{self.model_name}_OP_{op_index}_{op_name}"
        config = config.replace("<layer_name>", layer_name.lower())
        config = config.replace("<identifier>", str(op_index))
        axis_tensor_idx = operator.Inputs(2)  # Get the index of the axis tensor
        axis_tensor = self.model.Subgraphs(0).Tensors(
            axis_tensor_idx
        )  # Get the axis tensor
        axis_buffer = self.model.Buffers(
            axis_tensor.Buffer()
        )  # Get the buffer of the axis tensor
        axis_array = np.frombuffer(
            axis_buffer.DataAsNumpy(), dtype=np.int32
        )  # Convert the buffer to a numpy array
        shape_length = len(input_tensor.ShapeAsNumpy())
        axis_adjust_dict = {4: 0, 3: 1, 2: 2, 5: -1}
        if axis_array[0] == -1:
            config = config.replace("<axis>", str(3))
        else:
            config = config.replace(
                "<axis>", str(axis_array[0] + axis_adjust_dict[shape_length])
            )

        split_v_options = self._read_options(operator, tflite.SplitVOptions)
        num_splits = split_v_options.NumSplits()
        config = config.replace("<num_splits>", str(num_splits))

        model_fp.write(config + "\n")

    def generate_strided_slice_config(self, model_fp, params_fp, op_index):
        operator = self.subgraph.Operators(op_index)
        tensor = self.subgraph.Tensors(operator.Inputs(0))
        shape = tensor.ShapeAsNumpy().tolist()
        options = self._read_options(operator, tflite.StridedSliceOptions)
        if options.EllipsisMask() or options.NewAxisMask():
            raise ValueError("STRIDED_SLICE: ellipsis/new-axis masks are unsupported")
        begin, end, strides = [
            self._read_int32_input(operator, i).tolist() for i in (1, 2, 3)
        ]
        if not (len(begin) == len(end) == len(strides) == len(shape) <= 4):
            raise ValueError(
                "STRIDED_SLICE: index rank must match input rank (at most 4)"
            )
        for axis, size in enumerate(shape):
            step = strides[axis]
            if step == 0:
                raise ValueError("STRIDED_SLICE: zero stride")
            if options.ShrinkAxisMask() & (1 << axis):
                start = begin[axis] + (size if begin[axis] < 0 else 0)
                if not 0 <= start < size:
                    raise ValueError("STRIDED_SLICE: shrink index out of bounds")
                begin[axis], end[axis], strides[axis] = start, start + 1, 1
            else:
                start = None if options.BeginMask() & (1 << axis) else begin[axis]
                stop = None if options.EndMask() & (1 << axis) else end[axis]
                begin[axis], end[axis], strides[axis] = slice(
                    start, stop, step
                ).indices(size)
        padding = 4 - len(shape)
        self._write_config(
            model_fp,
            op_index,
            "strided_slice" + self._config_suffix(tensor.Type()),
            begin=self._c_array([0] * padding + begin),
            end=self._c_array([1] * padding + end),
            strides=self._c_array([1] * padding + strides),
        )

    def generate_sum_config(self, model_fp, params_fp, op_index):
        operator = self.subgraph.Operators(op_index)
        tensor = self.subgraph.Tensors(operator.Inputs(0))
        axis = self._read_int32_input(operator, 1)[0]
        axis_adjust = {4: 0, 3: 1, 2: 2, 5: -1}
        self._write_config(
            model_fp,
            op_index,
            "sum" + self._config_suffix(tensor.Type()),
            axis=axis + axis_adjust[len(tensor.ShapeAsNumpy())],
        )

    def generate_transpose_config(self, model_fp, params_fp, op_index):
        operator = self.subgraph.Operators(op_index)
        tensor = self.subgraph.Tensors(operator.Inputs(0))
        perm = self._read_int32_input(operator, 1).tolist()
        if len(perm) not in (2, 3, 4, 5):
            raise ValueError("TRANSPOSE: unsupported permutation")
        # Preserve the existing mapping to the runtime's four-dimensional layout.
        perm = (
            [p - 1 for p in perm[1:]]
            if len(perm) == 5
            else [0] * (4 - len(perm)) + perm
        )
        self._write_config(
            model_fp,
            op_index,
            "transpose" + self._config_suffix(tensor.Type()),
            perm=self._c_array(perm),
        )

    def generate_transpose_conv_config(self, model_fp, params_fp, op_index):
        model = self.model
        subgraph = model.Subgraphs(0)
        operator = subgraph.Operators(op_index)
        weight_tensor = subgraph.Tensors(operator.Inputs(1))
        config = """"""
        if weight_tensor.Type() == tflite.TensorType.FLOAT32:
            config = """
aidget_transpose_conv_config_t <layer_name>_config = {
    .identifier         = <identifier>,
    .p_weight           = <p_weight>,
    .filter_size        = <filter_size>,
    .stride_size        = <stride_size>,
    .dilation_size      = <dilation_size>,
    .padding_size       = <padding_size>,
    .has_bias           = <has_bias>,
    .reordering         = <reordering>,
    .activation         = <activation>
};"""
        elif weight_tensor.Type() in [tflite.TensorType.INT8, tflite.TensorType.UINT8]:
            config = """
aidget_transpose_conv_q_config_t <layer_name>_config = {
    .identifier         = <identifier>,
    .p_weight           = <p_weight>,
    .filter_size        = <filter_size>,
    .stride_size        = <stride_size>,
    .dilation_size      = <dilation_size>,
    .padding_size       = <padding_size>,
    .weight_scale       = <weight_scale>,
    .bias_scale         = <bias_scale>,
    .bias_zero_point    = <bias_zero_point>,
    .scale_factor       = <scale_factor>,
    .scale_shift        = <scale_shift>,
    .has_bias           = <has_bias>,
    .reordering         = <reordering>,
    .activation         = <activation>
};"""
        op_name = str(self.get_operator_name(operator))
        layer_name = f"{self.model_name}_OP_{op_index}_{op_name}"
        config = config.replace("<layer_name>", layer_name.lower())
        config = config.replace("<identifier>", str(op_index))

        if operator.InputsLength() > 3:
            has_bias = True
            tensor_index = operator.Inputs(3)
            bias_tensor = subgraph.Tensors(tensor_index)
            bias_buffer = model.Buffers(bias_tensor.Buffer())
            if bias_tensor.Type() == tflite.TensorType.FLOAT32:
                biases = np.frombuffer(bias_buffer.DataAsNumpy(), dtype=np.float32)
            elif bias_tensor.Type() in [tflite.TensorType.INT32]:
                biases = np.frombuffer(bias_buffer.DataAsNumpy(), dtype=np.int32)
                zero_point = bias_tensor.Quantization().ZeroPoint(0)
                scale = bias_tensor.Quantization().Scale(0)
                config = config.replace("<bias_zero_point>", str(zero_point))
                config = config.replace("<bias_scale>", str(scale))

            p_bias = self.process_weights(layer_name, biases, "bias", params_fp)
            config = config.replace("<p_weight>", p_bias)
        else:
            has_bias = False

        if has_bias:
            config = config.replace("<has_bias>", str("true"))
        else:
            config = config.replace("<has_bias>", str("false"))

        tensor_index = operator.Inputs(1)
        weight_tensor = subgraph.Tensors(tensor_index)
        weight_buffer = model.Buffers(weight_tensor.Buffer())
        if weight_tensor.Type() == tflite.TensorType.FLOAT32:
            weights = np.frombuffer(weight_buffer.DataAsNumpy(), dtype=np.float32)
            if self.neon:
                config = config.replace("<reordering>", str(1))
                weight_shape = weight_tensor.ShapeAsNumpy()
                kc = weight_shape[3]
                nc = weight_shape[0] * weight_shape[1] * weight_shape[2]
                weights_reordering = self.weight_reorder(
                    weights, kc, nc, nr=8, transpose=True
                )
                p_weight = self.process_weights(
                    layer_name, weights_reordering, "weight", params_fp
                )
                if not has_bias:
                    config = config.replace("<p_weight>", p_weight)
            else:
                config = config.replace("<reordering>", str(0))
                p_weight = self.process_weights(
                    layer_name, weights, "weight", params_fp
                )
                if not has_bias:
                    config = config.replace("<p_weight>", p_weight)
        elif weight_tensor.Type() in [tflite.TensorType.INT8, tflite.TensorType.UINT8]:
            config = config.replace("<reordering>", str(0))
            weights = np.frombuffer(weight_buffer.DataAsNumpy(), dtype=np.int8)
            p_weight = self.process_weights(layer_name, weights, "weight", params_fp)
            if not has_bias:
                config = config.replace("<p_weight>", p_weight)

        if weight_tensor.Type() in [tflite.TensorType.INT8, tflite.TensorType.UINT8]:
            weight_scale = weight_tensor.Quantization().Scale(0)
            config = config.replace("<weight_scale>", str(weight_scale))

            input_tensor = subgraph.Tensors(operator.Inputs(0))
            input_scale = input_tensor.Quantization().Scale(0)
            output_tensor = subgraph.Tensors(operator.Outputs(0))
            output_scale = output_tensor.Quantization().Scale(0)
            scale_factor, scale_shift = self.calculate_quantized_scale_and_shift(
                input_scale * weight_scale / output_scale
            )
            config = config.replace("<scale_factor>", str(scale_factor))
            config = config.replace("<scale_shift>", str(scale_shift))

        input_tensor = subgraph.Tensors(operator.Inputs(2))
        output_tensor = subgraph.Tensors(operator.Outputs(0))
        filter_tensor = subgraph.Tensors(operator.Inputs(1))

        input_height, input_width = input_tensor.ShapeAsNumpy()[1:3]
        output_height, output_width = output_tensor.ShapeAsNumpy()[1:3]
        filter_height, filter_width = filter_tensor.ShapeAsNumpy()[1:3]

        transpose_conv_options = self._read_options(
            operator, tflite.TransposeConvOptions
        )
        padding = transpose_conv_options.Padding()
        stride_h = transpose_conv_options.StrideH()
        stride_w = transpose_conv_options.StrideW()
        # 0 is NONE (no activation function), 1 is RELU, 2 is RELU_N1_TO_1, 3 is RELU6, 4 is TANH, and 5 is SIGN_BIT.
        # activation = transpose_conv_options.FusedActivationFunction()
        activation = 0

        config = config.replace("<activation>", str(activation))
        config = config.replace(
            "<filter_size>",
            str("{.h = " + str(filter_height) + ", .w = " + str(filter_width) + "}"),
        )
        config = config.replace(
            "<stride_size>",
            str("{.h = " + str(stride_h) + ", .w = " + str(stride_w) + "}"),
        )

        config = config.replace(
            "<dilation_size>", str("{.h = " + "1" + ", .w = " + "1" + "}")
        )

        if padding == 0:  # 0 means SAME; 1 means VALID.
            pad_along_height = max(
                (input_height - 1) * stride_h + filter_height - output_height, 0
            )
            pad_along_width = max(
                (input_width - 1) * stride_w + filter_width - output_width, 0
            )
            pad_top = pad_along_height // 2
            pad_left = pad_along_width // 2
            padding_size = "{.h = " + str(pad_top) + ", .w = " + str(pad_left) + "}"
            config = config.replace("<padding_size>", padding_size)
        else:
            config = config.replace("<padding_size>", "{.h = 0, .w = 0}")

        model_fp.write(config + "\n")

    def generate_unidirectional_sequence_lstm_config(
        self, model_fp, params_fp, op_index
    ):
        def process_weight_tensor(operator, input_idx, weight_name):
            weight_tensor = self.subgraph.Tensors(operator.Inputs(input_idx))
            weight_buffer = self.model.Buffers(weight_tensor.Buffer())
            dtype = (
                np.float32
                if weight_tensor.Type() == tflite.TensorType.FLOAT32
                else np.int8
            )
            if hasattr(weight_buffer.DataAsNumpy(), "dtype"):
                weights = np.frombuffer(weight_buffer.DataAsNumpy(), dtype=dtype)
            else:
                tensor_shape = weight_tensor.ShapeAsNumpy()
                weights = np.zeros(np.prod(tensor_shape), dtype=dtype)
            return self.process_weights(layer_name, weights, weight_name, params_fp)

        operator = self.subgraph.Operators(op_index)
        input_tensor = self.subgraph.Tensors(operator.Inputs(0))
        op_name = str(self.get_operator_name(operator))
        layer_name = f"{self.model_name}_OP_{op_index}_{op_name}".lower()
        config_template = """
aidget_unidirectional_sequence_lstm{type}_config_t {layer_name}_config = {{
    .identifier                 = {identifier},
    .input_input_weights        = {input_input_weights},
    .input_forget_weights       = {input_forget_weights},
    .input_cell_weights         = {input_cell_weights},
    .input_output_weights       = {input_output_weights},
    .recurrent_input_weights    = {recurrent_input_weights},
    .recurrent_forget_weights   = {recurrent_forget_weights},
    .recurrent_cell_weights     = {recurrent_cell_weights},
    .recurrent_output_weights   = {recurrent_output_weights},
    .input_gate_bias            = {input_gate_bias},
    .forget_gate_bias           = {forget_gate_bias},
    .cell_gate_bias             = {cell_gate_bias},
    .output_gate_bias           = {output_gate_bias},
    .output_state_in            = {output_state_in},
    .cell_state_in              = {cell_state_in},
    .cell_clip                  = {cell_clip},
    .activation                 = {activation},
    .proj_clip                  = {proj_clip},
    .asymmetric_quantize_inputs = {asymmetric_quantize_inputs}
}};"""
        lstm_option = self._read_options(operator, tflite.LSTMOptions)

        config_type = (
            "_q"
            if input_tensor.Type() in [tflite.TensorType.INT8, tflite.TensorType.UINT8]
            else ""
        )
        config = config_template.format(
            type=config_type,
            layer_name=layer_name,
            identifier=op_index,
            input_input_weights=process_weight_tensor(
                operator, 1, "input_input_weights"
            ),
            input_forget_weights=process_weight_tensor(
                operator, 2, "input_forget_weights"
            ),
            input_cell_weights=process_weight_tensor(operator, 3, "input_cell_weights"),
            input_output_weights=process_weight_tensor(
                operator, 4, "input_output_weights"
            ),
            recurrent_input_weights=process_weight_tensor(
                operator, 5, "recurrent_input_weights"
            ),
            recurrent_forget_weights=process_weight_tensor(
                operator, 6, "recurrent_forget_weights"
            ),
            recurrent_cell_weights=process_weight_tensor(
                operator, 7, "recurrent_cell_weights"
            ),
            recurrent_output_weights=process_weight_tensor(
                operator, 8, "recurrent_output_weights"
            ),
            input_gate_bias=process_weight_tensor(operator, 12, "input_gate_bias"),
            forget_gate_bias=process_weight_tensor(operator, 13, "forget_gate_bias"),
            cell_gate_bias=process_weight_tensor(operator, 14, "cell_gate_bias"),
            output_gate_bias=process_weight_tensor(operator, 15, "output_gate_bias"),
            output_state_in=process_weight_tensor(operator, 18, "output_state_in"),
            cell_state_in=process_weight_tensor(operator, 19, "cell_state_in"),
            cell_clip=str(int(lstm_option.CellClip())),
            activation=str(int(lstm_option.FusedActivationFunction())),
            proj_clip=str(int(lstm_option.ProjClip())),
            asymmetric_quantize_inputs=str(int(lstm_option.AsymmetricQuantizeInputs())),
        )
        model_fp.write(config + "\n")

    def generate_pack_unpack_config(self, model_fp, params_fp, op_index):
        operator = self.subgraph.Operators(op_index)
        unpack = self.get_operator_name(operator) == "UNPACK"
        tensor = self.subgraph.Tensors(operator.Inputs(0))
        options = self._read_options(
            operator, tflite.UnpackOptions if unpack else tflite.PackOptions
        )
        name = "unpack" if unpack else "pack"
        field = "num" if unpack else "values_cnt"
        count = options.Num() if unpack else options.ValuesCount()
        rank = len(tensor.ShapeAsNumpy())
        axis = options.Axis()
        if axis < 0:
            axis += rank if unpack else rank + 1
        axis += 4 - rank
        self._write_config(
            model_fp,
            op_index,
            name + self._config_suffix(tensor.Type()),
            **{field: count, "axis": axis},
        )
