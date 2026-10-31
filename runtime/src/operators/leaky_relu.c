/*
 * Copyright (c) 2023-2026 Midea.
 * SPDX-License-Identifier: Apache-2.0
 */

/* leaky_relu: operator implementation. */

#include "aidget.h"

int aidget_leaky_relu(aidget_leaky_relu_config_t *configs) {
    AIDGET_TIMER_BEGIN();

    aidget_tensor_t *input_tensor = configs->input;
    aidget_tensor_t *output_tensor = configs->output;

    float *input = (float *)input_tensor->p_tensor;
    float *output = (float *)output_tensor->p_tensor;
    int data_length = aidget_get_tensor_length(input_tensor);

    for (int i = 0; i < data_length; i++) {
        if (input[i] >= 0) {
            output[i] = input[i];
        } else {
            output[i] = 0.1f * input[i];
        }
    }

    AIDGET_TIMER_END_FLOPS(configs->identifier, "leaky_relu", data_length);
    AIDGET_DUMP_TENSOR_F32(configs->identifier, "leaky_relu", configs->output);
    return 0;
}
