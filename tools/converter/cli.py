# Copyright (c) 2023-2026 Midea.
# SPDX-License-Identifier: Apache-2.0

"""Command-line interface for the Aidget model converter."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from converter.pipeline import (
    ALLOCATION_METHODS,
    ConversionOptions,
    ConversionPaths,
    convert_model,
)


def create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convert a TFLite model into static Aidget C sources."
    )
    parser.add_argument("model", type=Path, help="Path to the input .tflite model")
    parser.add_argument("model_name", help="C symbol prefix for the generated model")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("models/generated"),
        help="Generated file directory (default: models/generated)",
    )
    parser.add_argument(
        "--alloc-method",
        default="minimalloc_py",
        choices=ALLOCATION_METHODS,
        help="Static tensor allocation method (default: minimalloc_py)",
    )
    parser.add_argument(
        "--inplace",
        action="store_true",
        help="Enable in-place tensor reuse",
    )
    parser.add_argument(
        "--neon",
        dest="neon",
        action="store_true",
        help="Use the legacy eight-channel packed weight layout (native C execution)",
    )
    parser.add_argument(
        "--weight-storage",
        choices=("writable", "const"),
        default="writable",
        help="Parameter C qualifier; default keeps writable storage",
    )
    parser.add_argument(
        "--external-scratch",
        action="store_true",
        help="Use a separate scratch region (e.g. fast SRAM); default reuses the tensor pool by operator lifetime",
    )
    parser.add_argument(
        "--preserve-inputs",
        action="store_true",
        help="Keep graph inputs intact after inference; default reuses storage after last use",
    )
    parser.add_argument(
        "--hybrid-fp32",
        action="store_true",
        help="Expand hybrid Conv2D INT8 weights to FP32 offline; changes arithmetic and increases weight storage",
    )
    parser.add_argument(
        "--integer-only",
        action="store_true",
        help="Omit unused floating requantization arrays; requires USE_TENSORFLOW_ROUNDING",
    )
    parser.add_argument(
        "--conv-pack4",
        action="store_true",
        help="Pack FP32 convolution weights offline; build with CONV_PACK4=1",
    )
    parser.add_argument(
        "--cmsis-nn",
        action="store_true",
        help="Use CMSIS-NN scalar/DSP kernels; compile with CMSIS_NN=1",
    )
    parser.add_argument(
        "--esp-nn",
        action="store_true",
        help="Use the official ESP-NN adapter; compile with ESP_NN=1",
    )
    parser.add_argument(
        "--conv-direct",
        action="store_true",
        help="Use workspace-free weight-stationary FP32 Conv2D; requires --conv-pack4 and CONV_DIRECT=1",
    )
    parser.add_argument(
        "--quantization-storage",
        choices=("const", "writable"),
        default="const",
        help="Placement qualifier for precomputed INT32 quantization arrays",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = create_parser().parse_args(argv)
    try:
        return run(args)
    except (ValueError, OSError) as error:
        print(f"Conversion failed: {error}", file=sys.stderr)
        return 1
    except ModuleNotFoundError as error:
        print(
            f"Missing Python dependency: {error.name}. Install requirements/converter.txt "
            "using the Python interpreter running this command.",
            file=sys.stderr,
        )
        return 1


def run(args) -> int:
    options = ConversionOptions(
        model_path=args.model,
        model_name=args.model_name,
        output_dir=args.out_dir,
        allocation_method=args.alloc_method,
        inplace=args.inplace,
        neon=args.neon,
        weight_storage=args.weight_storage,
        quantization_storage=args.quantization_storage,
        external_scratch=args.external_scratch,
        preserve_inputs=args.preserve_inputs,
        hybrid_fp32=args.hybrid_fp32,
        integer_only=args.integer_only,
        conv_pack4=args.conv_pack4,
        cmsis_nn=args.cmsis_nn,
        esp_nn=args.esp_nn,
        conv_direct=args.conv_direct,
    )
    paths = ConversionPaths.from_options(options)

    print(f"Model path: {options.model_path}")
    print(f"Model name: {options.model_name}")
    print(f"Output dir: {paths.output_dir}")
    print(f"Analysis dir: {paths.analysis_dir}")
    print(f"Alloc method: {options.allocation_method}")
    print(f"Inplace optimization: {'Enabled' if options.inplace else 'Disabled'}")
    print(f"Legacy eight-channel packing: {'Enabled' if options.neon else 'Disabled'}")
    print("-------------------------------------------------------------------")

    result = convert_model(options)
    # Report final destinations only after staged files have been published.
    print(f"Model: {result.paths.header_file}")
    print(f"Parameters: {result.paths.params_file}")
    print(f"Demo: {result.paths.output_dir / (options.model_name + '_demo.c')}")
    print(
        f"Tensor pool: {result.tensor_memory_pool_size} bytes; scratch: {result.temp_buffer_size} bytes"
    )
    build_options = (" CMSIS_NN=1" if options.cmsis_nn else "") + (
        " CONV_PACK4=1" if options.conv_pack4 else ""
    )
    print(
        f"Build: make MODEL={options.model_name} GENERATED_DIR={options.output_dir}{build_options}"
    )
    print(f"Resources: {result.paths.resource_report}")
    print("Done!")
    return 0
