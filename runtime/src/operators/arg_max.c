/*
 * Copyright (c) 2023-2026 Midea.
 * SPDX-License-Identifier: Apache-2.0
 */

/* arg_max: operator implementation. */

#include "aidget.h"

int aidget_arg_max(aidget_arg_max_config_t *configs) {
    AIDGET_TIMER_BEGIN();

    float *input = (float *)configs->input->p_tensor;
    float *output = (float *)configs->output->p_tensor;
    int data_length = aidget_get_tensor_length(configs->input);

    float max_num = -100000;
    for (int i = 0; i < data_length; i++) {
        if (input[i] > max_num) {
            max_num = input[i];
            output[0] = i;
        }
    }

    AIDGET_TIMER_END_FLOPS(configs->identifier, "arg_max", data_length);
    AIDGET_DUMP_TENSOR_F32(configs->identifier, "arg_max", configs->output);
    return 0;
}
