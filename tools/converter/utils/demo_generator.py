# Copyright (c) 2023-2026 Midea.
# SPDX-License-Identifier: Apache-2.0

"""Generate a host smoke test with all model inputs/outputs and checked allocation."""

import json
import math
from pathlib import Path

from converter.utils.tensor_data import tensor_c_type


def generate_demo_c(model_name, model_path, memory_pool_usage, temp_buffer_size, subgraph, demo_path):
    inputs = []
    outputs = []
    for direction, snippets in (("input", inputs), ("output", outputs)):
        length = getattr(subgraph, direction.capitalize() + "sLength")()
        index_at = getattr(subgraph, direction.capitalize() + "s")
        for slot in range(length):
            index = index_at(slot)
            tensor = subgraph.Tensors(index)
            ctype = tensor_c_type(tensor.Type())
            count = math.prod(tensor.ShapeAsNumpy())
            name = f"{direction}_{slot}"
            snippets.append(
                f"    {ctype} *{name} = ({ctype}*)get_{model_name}_{direction}(memory_pool, {slot});"
            )
            if direction == "input":
                snippets.append(f"    for (size_t i = 0; i < {count}; ++i) {name}[i] = 1;")
            else:
                # int64_t must not be truncated to int; float logs retain round-trip precision.
                fmt, cast = ("%.9g", "double") if ctype == "float" else ("%lld", "long long")
                snippets.extend([
                    f'    printf("Output {slot} (tensor %d): [", get_{model_name}_output_tensor_id({slot}));',
                    f'    for (size_t i = 0; i < {count}; ++i) printf("%s{fmt}", i ? ", " : "", ({cast}){name}[i]);',
                    '    printf("]\\n");',
                ])
    allocations = []
    for field, size in (("tensor_memory_pool", memory_pool_usage), ("temp_buffer", temp_buffer_size)):
        if size > 0:
            allocations.extend([
                f"    memory_pool.{field} = aidget_memory_calloc_align({size}, AIDGET_MEMORY_ALIGN_DEFAULT);",
                f'    if (!memory_pool.{field}) {{ printf("{field} allocation failed!\\n"); goto cleanup; }}',
            ])
    source = f'''/* Generated host smoke test; inputs are raw, dtype-preserving ones. */
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include "aidget.h"
#include "aidget_interface.h"
#include "{model_name}.h"

int main(void) {{
    int status = EXIT_FAILURE;
    aidget_memory_pool_t memory_pool = {{0}};
    const char *version = aidget_get_version();
    printf("aidget_version = %s\\n", version);
    printf("[tflite model] %s\\n", {json.dumps(str(model_path), ensure_ascii=True)});
{chr(10).join(allocations)}
    {model_name}_address_initialize(memory_pool);
{chr(10).join(inputs)}
    if ({model_name}_model_run() != 0) {{ printf("Inference failed!\\n"); goto cleanup; }}
{chr(10).join(outputs)}
    status = EXIT_SUCCESS;
cleanup:
    if (memory_pool.temp_buffer) aidget_memory_free_align(memory_pool.temp_buffer);
    if (memory_pool.tensor_memory_pool) aidget_memory_free_align(memory_pool.tensor_memory_pool);
    return status;
}}
'''
    Path(demo_path).write_text(source)
