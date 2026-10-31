/*
 * Copyright (c) 2023-2026 Midea.
 * SPDX-License-Identifier: Apache-2.0
 */

/* relu_q: operator implementation. */

#include "aidget.h"

int aidget_relu_q(aidget_relu_q_config_t *configs) {
    AIDGET_TIMER_BEGIN();

    aidget_tensor_q_t *input_tensor = configs->input;
    aidget_tensor_q_t *output_tensor = configs->output;
    int8_t *input = (int8_t *)input_tensor->p_tensor;
    int8_t *output = (int8_t *)output_tensor->p_tensor;
    int zero_point = input_tensor->zero_point;
    float multiplier = input_tensor->scale;
    int data_length = aidget_get_tensor_q_length(input_tensor);

    for (int i = 0; i < data_length; i++) {
        float temp = (input[i] - zero_point) * multiplier;
        if (temp < 0) {
            output[i] = zero_point;
        } else {
            output[i] = input[i];
        }
    }

    AIDGET_TIMER_END(configs->identifier, "relu_q");

    AIDGET_DUMP_TENSOR_I8(configs->identifier, "relu_q", configs->output);
    return 0;
}
