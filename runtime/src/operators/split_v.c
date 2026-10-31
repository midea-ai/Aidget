/*
 * Copyright (c) 2023-2026 Midea.
 * SPDX-License-Identifier: Apache-2.0
 */

/* split_v: operator implementation. */

#include <string.h>
#include "aidget.h"

int aidget_split_v(aidget_split_v_config_t *configs) {
    AIDGET_TIMER_BEGIN();

    float *input = (float *)configs->input->p_tensor;
    int8_t num_splits = configs->num_splits;
    int8_t axis = configs->axis;

    int outer_size = 1;
    for (int i = 0; i < axis; ++i) {
        outer_size *= configs->input->tensor_shape[i];
    }
    int base_inner_size = 1;
    for (int i = axis + 1; i < 4; ++i) {
        base_inner_size *= configs->input->tensor_shape[i];
    }

    int copy_size[4];
    for (int i = 0; i < num_splits; i++) {
        copy_size[i] = base_inner_size * configs->output[i]->tensor_shape[axis];
        ;
    }

    for (int k = 0; k < outer_size; ++k) {
        for (int i = 0; i < num_splits; i++) {
            float *output = (float *)configs->output[i]->p_tensor;
            float *output_ptr = output + k * copy_size[i];
            memcpy(output_ptr, input, copy_size[i] * sizeof(float));
            input += copy_size[i];
        }
    }

    AIDGET_TIMER_END(configs->identifier, "split_v");

    AIDGET_DUMP_TENSOR_F32(configs->identifier, "split_v", configs->output[0]);
    return 0;
}
