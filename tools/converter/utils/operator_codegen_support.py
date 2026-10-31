# Copyright (c) 2023-2026 Midea.
# SPDX-License-Identifier: Apache-2.0

"""Shared quantization and parameter-packing support for operator codegen."""

import hashlib
import math

import numpy as np


class OperatorCodegenSupport:
    def __init__(self, model_name):
        self.model_name = model_name
        self.params_offset = 0
        self.alignment = 1
        self.shared_weights = {}
        self.quantization_storage = "const"
        self.auxiliary_parameters = []

    @staticmethod
    def calculate_input_radius(input_integer_bits, input_left_shift, total_signed_bits):
        max_input_rescaled = (
            1.0
            * ((1 << input_integer_bits) - 1)
            * (1 << (total_signed_bits - input_integer_bits))
            / (1 << input_left_shift)
        )
        return int(math.floor(max_input_rescaled))

    @staticmethod
    def calculate_quantized_scale_and_shift(double_scale):
        if double_scale == 0.0:
            return 0, 0

        fraction, shift = math.frexp(double_scale)
        quantized_scale = round(fraction * (1 << 31))
        if quantized_scale == (1 << 31):
            quantized_scale //= 2
            shift += 1

        # Match TFLite QuantizeMultiplier's representable shift range.
        if shift < -31:
            return 0, 0
        if shift > 30:
            return (1 << 31) - 1, 30
        return int(quantized_scale), shift

    def _write_parameter_block(self, layer_name, attr_name, values, params_fp):
        """Write bytes in their existing order; callers own padding and packing."""
        data = values.view(np.uint8)
        params_fp.write(
            f"\n// {layer_name.lower()}_{attr_name}  {self.params_offset}\n"
        )
        params_fp.write(", ".join(map(str, data)) + ", ")
        self.params_offset += len(data)

    def process_weights(self, layer_name, weights, attr_name, params_fp):
        start_offset = self.params_offset
        self._write_parameter_block(layer_name, attr_name, weights, params_fp)

        padding = (-self.params_offset) % self.alignment
        for _ in range(padding):
            params_fp.write("0, ")
        self.params_offset += padding

        params_fp.write(
            f"\n// {layer_name.lower()}_{attr_name}  {self.params_offset}\n"
        )
        return f"&{self.model_name.lower()}_params[{start_offset}]"

    def process_shared_weights(self, layer_name, weights, params_fp):
        """Reuse standalone immutable weight values; never split a bias/weight block."""
        key = (weights.dtype.str, weights.nbytes, hashlib.sha256(weights).digest())
        if key not in self.shared_weights:
            self.shared_weights[key] = self.process_weights(
                layer_name, weights, "weight", params_fp
            )
        return self.shared_weights[key]

    def process_weights_xnn_f32(self, layer_name, biases, weights, nc, kc, params_fp):
        return self._pack_xnn(layer_name, biases, weights, nc, kc, params_fp)

    def process_weights_xnn_qc8w(
        self, layer_name, biases, weights, scale, nc, kc, params_fp
    ):
        return self._pack_xnn(layer_name, biases, weights, nc, kc, params_fp, scale)

    def _pack_xnn(self, layer_name, biases, weights, nc, kc, params_fp, scale=None):
        """Pack eight-channel blocks: bias, weights, then optional float scales."""
        start_offset = self.params_offset
        aligned_nc = ((nc + 7) // 8) * 8
        bias_dtype = weights.dtype if scale is None else np.int32
        aligned_biases = np.zeros(aligned_nc, dtype=bias_dtype)
        aligned_biases[: len(biases)] = biases
        for index in range(0, aligned_nc, 8):
            self._write_parameter_block(
                layer_name,
                f"bias_{index}",
                aligned_biases[index : index + 8],
                params_fp,
            )
            self._write_parameter_block(
                layer_name,
                f"weight_{index}",
                weights[kc * index : kc * (index + 8)],
                params_fp,
            )
            if scale is not None:
                self._write_parameter_block(
                    layer_name,
                    f"scale_{index}",
                    np.full(8, scale, dtype=np.float32),
                    params_fp,
                )
        return f"&{self.model_name.lower()}_params[{start_offset}]"

    @staticmethod
    def weight_reorder(weights, kc, nc, nr, transpose):
        aligned_nc = ((nc + 7) // 8) * 8
        reordered = np.zeros(kc * aligned_nc, dtype=weights.dtype)
        index = 0
        for block_start in range(0, nc, nr):
            block_size = min(nr, nc - block_start)
            for row in range(kc):
                for block_offset in range(nr):
                    if block_offset >= block_size:
                        index += 1
                        continue

                    x_index = row if transpose else block_start + block_offset
                    y_index = block_start + block_offset if transpose else row
                    x_size = kc if transpose else nc
                    reordered[index] = weights[y_index * x_size + x_index]
                    index += 1
        return reordered

    @staticmethod
    def _transpose(rows, columns, source, destination):
        for row in range(rows):
            for column in range(columns):
                destination[column * rows + row] = source[row * columns + column]

    def weight_transpose_8x8(self, reordered_weights, kc, nc):
        aligned_nc = ((nc + 7) // 8) * 8
        transposed = np.zeros(kc * aligned_nc, dtype=reordered_weights.dtype)
        for channel in range(0, aligned_nc, 8):
            remaining_rows = kc
            for row in range(0, kc, 8):
                index = channel * kc + row * 8
                size = min(8, remaining_rows) * 8
                self._transpose(
                    min(8, remaining_rows),
                    8,
                    reordered_weights[index : index + size],
                    transposed[index : index + size],
                )
                remaining_rows -= 8
        return transposed

    @staticmethod
    def pack_four_rows(weights, rows):
        """Interleave full groups only; preserve unpacked tails and byte extent."""
        matrix = weights.reshape(rows, -1)
        full = rows // 4 * 4
        return np.concatenate(
            (
                matrix[:full]
                .reshape(-1, 4, matrix.shape[1])
                .transpose(0, 2, 1)
                .ravel(),
                matrix[full:].ravel(),
            )
        )

    def write_static_array(self, dtype, array_name, values, model_fp):
        storage = self.quantization_storage if dtype == "int32_t" else "const"
        self.auxiliary_parameters.append(
            {
                "name": array_name,
                "dtype": dtype,
                "elements": len(values),
                "bytes": len(values) * 4,
                "storage": storage,
            }
        )
        qualifier = "const " if storage == "const" else ""
        serialized_values = ", ".join(map(str, values))
        model_fp.write(
            f"static {qualifier}{dtype} {array_name}[] __attribute__((aligned(16))) = "
            f"{{{serialized_values}}};\n"
        )
