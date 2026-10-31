# Copyright (c) 2023-2026 Midea.
# SPDX-License-Identifier: Apache-2.0

"""Host-side TFLite-to-Aidget conversion pipeline."""

from __future__ import annotations

import os
import re
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path

ALLOCATION_METHODS = (
    "greedy_esf",
    "greedy_edf",
    "greedy_llf",
    "minimalloc",
    "minimalloc_py",
)


@dataclass(frozen=True)
class ConversionOptions:
    """Inputs and optimization choices for one conversion."""

    model_path: Path
    model_name: str
    output_dir: Path = Path("models/generated")
    allocation_method: str = "minimalloc_py"
    inplace: bool = False
    neon: bool = False
    weight_storage: str = "writable"
    quantization_storage: str = "const"
    external_scratch: bool = False
    preserve_inputs: bool = False
    hybrid_fp32: bool = False
    conv_pack4: bool = False
    cmsis_nn: bool = False
    esp_nn: bool = False
    conv_direct: bool = False
    esp_nn_native: bool = False
    workspace_overrides: dict[int, int] | None = None
    integer_only: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "model_path", Path(self.model_path))
        object.__setattr__(self, "output_dir", Path(self.output_dir))
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", self.model_name):
            raise ValueError(
                "Model name must start with a letter and contain only letters, digits or underscores"
            )
        if self.esp_nn_native and not self.esp_nn:
            raise ValueError("esp_nn_native requires esp_nn")
        if self.conv_direct and not self.conv_pack4:
            raise ValueError("conv_direct requires conv_pack4")
        if self.esp_nn and (self.neon or self.cmsis_nn):
            raise ValueError(
                "esp_nn requires standard layout and cannot be combined with cmsis_nn"
            )
        if self.cmsis_nn and self.neon:
            raise ValueError("cmsis_nn requires standard weight layout (neon=False)")
        if self.conv_pack4 and self.neon:
            raise ValueError("conv_pack4 and neon use different weight layouts")
        if self.quantization_storage not in ("writable", "const"):
            raise ValueError("quantization_storage must be writable or const")
        if self.weight_storage not in ("writable", "const"):
            raise ValueError("weight_storage must be writable or const")
        if self.allocation_method not in ALLOCATION_METHODS:
            supported = ", ".join(ALLOCATION_METHODS)
            raise ValueError(
                f"Unknown allocation method {self.allocation_method!r}; "
                f"expected one of: {supported}"
            )


@dataclass(frozen=True)
class ConversionPaths:
    """All files and directories produced by a conversion."""

    output_dir: Path
    analysis_dir: Path
    header_file: Path
    params_file: Path
    tensor_lifetime_csv: Path
    tensor_offsets_csv: Path
    resource_report: Path

    @classmethod
    def from_options(cls, options: ConversionOptions) -> ConversionPaths:
        analysis_dir = options.output_dir / "analysis" / options.model_name
        return cls(
            output_dir=options.output_dir,
            analysis_dir=analysis_dir,
            header_file=options.output_dir / f"{options.model_name}.h",
            params_file=options.output_dir / f"{options.model_name}_params.h",
            tensor_lifetime_csv=analysis_dir / "tensor_lifetime.csv",
            tensor_offsets_csv=analysis_dir / "tensor_lifetime_offset.csv",
            resource_report=analysis_dir / "resources.json",
        )


@dataclass(frozen=True)
class ConversionResult:
    """Useful conversion outputs for callers embedding the pipeline."""

    paths: ConversionPaths
    tensor_memory_pool_size: int
    temp_buffer_size: int


def convert_model(options: ConversionOptions) -> ConversionResult:
    """Analyze, plan memory, and emit Aidget C sources for a TFLite model."""
    if not options.model_path.is_file():
        raise ValueError(
            f"Model file not found: {options.model_path}. Provide a .tflite file or run make demo to create a local example."
        )
    with options.model_path.open("rb") as source:
        header = source.read(8)
    if header[4:8] != b"TFL3":
        raise ValueError(f"Not a TFLite FlatBuffer (TFL3): {options.model_path}")
    # Keep CLI startup cheap; these dependencies include plotting and TFLite modules.
    from converter.utils.generate_op_config import OPERATOR_GENERATOR_METHODS
    from converter.utils.tflite_model import (
        builtin_operator_code,
        builtin_operator_name,
        load_model,
    )

    model = load_model(options.model_path)
    if model.SubgraphsLength() != 1:
        raise ValueError("Only single-subgraph TFLite models are supported")
    graph = model.Subgraphs(0)
    unsupported = [
        f"#{i} {builtin_operator_name(model, graph.Operators(i))}"
        for i in range(graph.OperatorsLength())
        if builtin_operator_code(model, graph.Operators(i))
        not in OPERATOR_GENERATOR_METHODS
    ]
    if unsupported:
        raise ValueError("Unsupported operators: " + ", ".join(unsupported))

    from converter.utils.capabilities import validate_graph

    validate_graph(model, neon=options.neon)

    from converter.utils.model_analysis import analyze_model
    from converter.utils.save_model_to_header import save_model_as_header_file
    from converter.utils.tensor_address_allocation import tensor_address_allocation
    from converter.utils.tensor_lifecycle import trace_tensor_lifecycle

    paths = ConversionPaths.from_options(options)
    # Complete generation in isolation. Invalid models must not overwrite a working model.
    with tempfile.TemporaryDirectory(prefix="aidget-convert-") as temporary:
        staged = ConversionPaths.from_options(
            replace(options, output_dir=Path(temporary))
        )
        staged.output_dir.mkdir(parents=True, exist_ok=True)
        staged.analysis_dir.mkdir(parents=True, exist_ok=True)

        analyze_model(
            str(options.model_path),
            output_dir=str(staged.analysis_dir),
            show_image=False,
        )
        trace_tensor_lifecycle(
            str(options.model_path),
            options.inplace,
            output_csv_path=str(staged.tensor_lifetime_csv),
            external_scratch=options.external_scratch,
            preserve_inputs=options.preserve_inputs,
            hybrid_fp32=options.hybrid_fp32,
            neon=options.neon,
            cmsis_nn=options.cmsis_nn,
            esp_nn=options.esp_nn,
            conv_direct=options.conv_direct,
            esp_nn_native=options.esp_nn_native,
            workspace_overrides=options.workspace_overrides,
        )
        memory_pool_size = tensor_address_allocation(
            method=options.allocation_method,
            analysis_dir=str(staged.analysis_dir),
        )
        temp_buffer_size = save_model_as_header_file(
            str(options.model_path),
            header_file=str(staged.header_file),
            params_file=str(staged.params_file),
            model_name=options.model_name,
            neon=options.neon,
            memory_pool_usage=memory_pool_size,
            tensor_csv=str(staged.tensor_offsets_csv),
            weight_storage=options.weight_storage,
            quantization_storage=options.quantization_storage,
            resource_report=staged.resource_report,
            external_scratch=options.external_scratch,
            preserve_inputs=options.preserve_inputs,
            hybrid_fp32=options.hybrid_fp32,
            integer_only=options.integer_only,
            conv_pack4=options.conv_pack4,
            cmsis_nn=options.cmsis_nn,
            esp_nn=options.esp_nn,
            conv_direct=options.conv_direct,
            esp_nn_native=options.esp_nn_native,
            workspace_overrides=options.workspace_overrides,
        )

        for source in sorted(staged.output_dir.rglob("*")):
            if source.is_file():
                target = paths.output_dir / source.relative_to(staged.output_dir)
                target.parent.mkdir(parents=True, exist_ok=True)
                # Replace each complete file atomically, even across filesystems.
                with tempfile.NamedTemporaryFile(
                    dir=target.parent, delete=False
                ) as pending:
                    pending.write(source.read_bytes())
                    pending_path = Path(pending.name)
                try:
                    os.replace(pending_path, target)
                finally:
                    pending_path.unlink(missing_ok=True)

    return ConversionResult(paths, memory_pool_size, temp_buffer_size)
