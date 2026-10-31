/*
 * Copyright (c) 2023-2026 Midea.
 * SPDX-License-Identifier: Apache-2.0
 */

/* split_v_q: operator implementation. */

/**
 * @brief  int8 split_v layer function
 * @param  *configs: Pointer to configs
 * @return The function returns 0 on successful execution.
 */
#include <string.h>
#include "aidget.h"

int aidget_split_v_q(aidget_split_v_q_config_t *configs) {
    AIDGET_TIMER_BEGIN();

    int8_t *input = (int8_t *)configs->input->p_tensor;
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
            int8_t *output = (int8_t *)configs->output[i]->p_tensor;
            int8_t *output_ptr = output + k * copy_size[i];
            memcpy(output_ptr, input, copy_size[i]);
            input += copy_size[i];
        }
    }

    AIDGET_TIMER_END_BW(
        configs->identifier, "split_v_q", aidget_get_tensor_q_length(configs->output[0]) * (int)sizeof(int8_t));
    AIDGET_DUMP_TENSOR_I8(configs->identifier, "split_v_q", configs->output[0]);
    return 0;
}
