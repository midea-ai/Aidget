/*
 * Copyright (c) 2023-2026 Midea.
 * SPDX-License-Identifier: Apache-2.0
 */

/* concatenation: operator implementation. */

#include <string.h>
#include "aidget.h"

int aidget_concatenation(aidget_concatenation_config_t *configs) {
    AIDGET_TIMER_BEGIN();

    aidget_tensor_t *output_tensor = configs->output;
    float *output = (float *)output_tensor->p_tensor;
    int8_t axis = configs->axis;
    int8_t input_num = configs->input_num;

    int outer_size = 1;
    for (int i = 0; i < axis; ++i) {
        outer_size *= output_tensor->tensor_shape[i];
    }
    int base_inner_size = 1;
    for (int i = axis + 1; i < 4; ++i) {
        base_inner_size *= output_tensor->tensor_shape[i];
    }
    int inner_size[8];
    for (int i = 0; i < input_num; ++i) {
        inner_size[i] = configs->input[i]->tensor_shape[axis] * base_inner_size;
    }
    float *output_ptr = output;
    for (int i = 0; i < outer_size; i++) {
        for (int j = 0; j < input_num; j++) {
            float *input_ptr = (float *)configs->input[j]->p_tensor;
            memcpy(output_ptr, &input_ptr[inner_size[j] * i], inner_size[j] * sizeof(float));
            output_ptr += inner_size[j];
        }
    }

    AIDGET_TIMER_END(configs->identifier, "concat");

    AIDGET_DUMP_TENSOR_F32(configs->identifier, "concatenation", configs->output);
    return 0;
}
