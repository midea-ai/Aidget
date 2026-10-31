# Copyright (c) 2023-2026 Midea.
# SPDX-License-Identifier: Apache-2.0

"""Conversion-time storage accounting; never adds bytes to the deployed model."""

import csv
import hashlib
import json
from pathlib import Path


def memory_reuse_summary(allocation_sizes, arena):
    """Compare disjoint storage for the planned allocations with their arena."""
    without_reuse = sum(int(size) for size in allocation_sizes)
    with_reuse = int(arena)
    saved = without_reuse - with_reuse
    return {
        "scope": "activation_arena",
        "without_reuse_bytes": without_reuse,
        "with_reuse_bytes": with_reuse,
        "saved_bytes": saved,
        "saved_percent": 100.0 * saved / without_reuse if without_reuse else None,
    }


def write_resource_report(
    path,
    source,
    name,
    storage,
    params,
    zeros,
    arena,
    scratch,
    graph,
    neon,
    scratch_mode="external",
    scratch_operators=None,
    preserve_inputs=False,
    hybrid_fp32=False,
    conv_pack4=False,
    cmsis_nn=False,
    esp_nn=False,
    conv_direct=False,
    esp_nn_native=False,
    auxiliary_parameters=None,
    integer_only=False,
    allocation_csv=None,
):
    params, zeros, arena, scratch = map(int, (params, zeros, arena, scratch))
    auxiliary_parameters = auxiliary_parameters or []
    aux_readonly = sum(
        a["bytes"] for a in auxiliary_parameters if a["storage"] == "const"
    )
    aux_writable = sum(
        a["bytes"] for a in auxiliary_parameters if a["storage"] == "writable"
    )
    reuse = None
    if allocation_csv is not None:
        with Path(allocation_csv).open(newline="") as source_csv:
            reuse = memory_reuse_summary(
                (row["size"] for row in csv.DictReader(source_csv)), arena
            )
    report = {
        "schema_version": 3,
        "int8_backend": (
            "esp-nn" if esp_nn else ("cmsis-nn-scalar-dsp" if cmsis_nn else "native")
        ),
        "esp_nn_conv_route": (
            "official-conv" if esp_nn_native else "bounded-fc-lowering"
        ),
        "quantization_parameters": "integer_only" if integer_only else "dual",
        "fp32_conv_kernel": "direct" if conv_direct else "im2col",
        "conv_weight_layout": "pack4" if conv_pack4 else "standard",
        "hybrid_conv_policy": "fp32" if hybrid_fp32 else "preserve",
        "reshape_execution": "diagnostics_only",
        "input_lifetime": "inference" if preserve_inputs else "last_use",
        "scratch_mode": scratch_mode,
        "auxiliary_parameters": auxiliary_parameters,
        "scratch_operators": scratch_operators or {},
        "model": name,
        "source_sha256": hashlib.sha256(Path(source).read_bytes()).hexdigest(),
        "weight_storage": storage,
        "neon": neon,
        "operators": graph.OperatorsLength(),
        "tensors": graph.TensorsLength(),
        "memory_reuse": reuse,
        "bytes": {
            "parameters_total": params + aux_readonly + aux_writable,
            "parameters_auxiliary_readonly": aux_readonly,
            "parameters_auxiliary_writable": aux_writable,
            "parameters_zero_initialized": zeros,
            "parameters_packed": params - zeros,
            "parameters_readonly": (params if storage == "const" else 0) + aux_readonly,
            "parameters_writable": (params if storage == "writable" else 0)
            + aux_writable,
            "activation_arena": arena,
            "scratch": scratch,
            "runtime_buffers": arena + scratch,
            "ram_lower_bound": arena
            + scratch
            + (params if storage == "writable" else 0)
            + aux_writable,
        },
        "target_measurements": {
            "code_bytes": None,
            "readonly_data_bytes": None,
            "initialized_data_bytes": None,
            "bss_bytes": None,
            "stack_peak_bytes": None,
        },
        "notes": [
            "Parameter totals include the packed blob and separately declared quantization arrays; auxiliary linker alignment is measured in the target ELF.",
            "RAM lower bound excludes descriptors/configs, stack, allocator overhead and linker alignment.",
            "const is a C qualifier; actual RAM/Flash placement and access speed depend on the linker and board.",
            "Target measurements require the final firmware ELF/map and stack measurements; null means unmeasured.",
            "Do not add parameter counts to linker section totals: the sections already include them.",
            (
                "memory_reuse compares the sum of planned allocation sizes with arena capacity, "
                "including any pooled workspace and recorded padding. It excludes weights, "
                "external scratch, stack and allocator/linker overhead; RESHAPE aliases are "
                "not counted again. A zero baseline has no defined savings percentage."
            ),
        ],
    }
    Path(path).write_text(json.dumps(report, indent=2) + "\n")
