# Copyright (c) 2023-2026 Midea.
# SPDX-License-Identifier: Apache-2.0

import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path

import numpy as np

from converter.cli import create_parser
from converter.pipeline import ConversionOptions, ConversionPaths
from converter.utils.generate_op_config import (
    OPERATOR_GENERATOR_METHODS,
    OperatorConfigGenerator,
)
from converter.utils.operator_codegen_support import OperatorCodegenSupport
from converter.utils.tflite_model import tensor_dimensions


class ConverterStructureTests(unittest.TestCase):
    def test_neon_flag_uses_canonical_spelling(self):
        args = create_parser().parse_args(["model.tflite", "Example", "--neon"])

        self.assertTrue(args.neon)

    def test_legacy_neon_flags_are_rejected(self):
        for flag in ("--neon-enabled", "--neon_enabled"):
            with (
                self.subTest(flag=flag),
                redirect_stderr(StringIO()),
                self.assertRaises(SystemExit),
            ):
                create_parser().parse_args(["model.tflite", "Example", flag])

    def test_conversion_paths_are_derived_in_one_place(self):
        options = ConversionOptions(
            model_path="model.tflite",
            model_name="Example",
            output_dir="generated",
        )

        paths = ConversionPaths.from_options(options)

        self.assertEqual(paths.output_dir, Path("generated"))
        self.assertEqual(paths.analysis_dir, Path("generated/analysis/Example"))
        self.assertEqual(paths.header_file, Path("generated/Example.h"))
        self.assertEqual(paths.params_file, Path("generated/Example_params.h"))
        self.assertEqual(
            paths.tensor_lifetime_csv,
            Path("generated/analysis/Example/tensor_lifetime.csv"),
        )
        self.assertEqual(
            paths.tensor_offsets_csv,
            Path("generated/analysis/Example/tensor_lifetime_offset.csv"),
        )

    def test_unknown_allocator_is_rejected_early(self):
        with self.assertRaisesRegex(ValueError, "Unknown allocation method"):
            ConversionOptions(
                model_path="model.tflite",
                model_name="Example",
                allocation_method="unknown",
            )

    def test_every_registered_operator_has_a_generator_method(self):
        missing_methods = [
            method_name
            for method_name in OPERATOR_GENERATOR_METHODS.values()
            if not hasattr(OperatorConfigGenerator, method_name)
        ]

        self.assertEqual(missing_methods, [])

    def test_parameter_alignment_is_serialized_without_hidden_runtime_storage(self):
        support = OperatorCodegenSupport("Example")
        support.alignment = 4
        params = StringIO()

        pointer = support.process_weights(
            "Example_OP_0_ADD",
            np.asarray([1, 2, 3], dtype=np.uint8),
            "weights",
            params,
        )

        self.assertEqual(pointer, "&example_params[0]")
        self.assertEqual(support.params_offset, 4)
        self.assertIn("1, 2, 3, 0, ", params.getvalue())

    def test_tensor_dimensions_match_aidget_layout(self):
        cases = (
            ([7], (1, 1, 1, 7)),
            ([2, 3], (1, 1, 2, 3)),
            ([2, 3, 4], (1, 2, 3, 4)),
            ([1, 2, 3, 4], (1, 2, 3, 4)),
            ([9, 1, 2, 3, 4], (1, 2, 3, 4)),
        )

        class Tensor:
            def __init__(self, shape):
                self._shape = shape

            def ShapeAsNumpy(self):
                return np.asarray(self._shape)

        for shape, expected in cases:
            with self.subTest(shape=shape):
                self.assertEqual(tensor_dimensions(Tensor(shape)), expected)


if __name__ == "__main__":
    unittest.main()
