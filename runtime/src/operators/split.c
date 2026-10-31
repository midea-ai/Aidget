/*
 * Copyright (c) 2023-2026 Midea.
 * SPDX-License-Identifier: Apache-2.0
 */

/* split: operator implementation. */

#include <string.h>
#include "aidget.h"

int aidget_split(aidget_split_config_t *configs) {
    AIDGET_TIMER_BEGIN();

    aidget_tensor_t *input_tensor = configs->input;
    float *input_ptr = (float *)input_tensor->p_tensor;
    int8_t num_splits = configs->num_splits;
    int8_t axis = configs->axis;
    const int *input_shape = input_tensor->tensor_shape;

    int outer_size = 1;
    for (int i = 0; i < axis; ++i) {
        outer_size *= input_shape[i];
    }
    int base_inner_size = 1;
    for (int i = axis + 1; i < 4; ++i) {
        base_inner_size *= input_shape[i];
    }

    int copy_size[4];
    for (int i = 0; i < num_splits; i++) {
        copy_size[i] = base_inner_size * configs->output[i]->tensor_shape[axis];
    }

    for (int k = 0; k < outer_size; ++k) {
        for (int i = 0; i < num_splits; i++) {
            aidget_tensor_t *output_tensor = configs->output[i];
            float *output_ptr = (float *)output_tensor->p_tensor;
            output_ptr += (size_t)k * copy_size[i];
            memcpy(output_ptr, input_ptr, (size_t)copy_size[i] * sizeof(float));
            input_ptr += copy_size[i];
        }
    }

    AIDGET_TIMER_END(configs->identifier, "split");

    AIDGET_DUMP_TENSOR_F32(configs->identifier, "split", configs->output[0]);
    return 0;
}
