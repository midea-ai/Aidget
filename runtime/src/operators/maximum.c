/*
 * Copyright (c) 2023-2026 Midea.
 * SPDX-License-Identifier: Apache-2.0
 */

/* maximum: operator implementation. */

#include "aidget.h"

int aidget_maximum(aidget_maximum_config_t *configs) {
    AIDGET_TIMER_BEGIN();

    aidget_tensor_t *input_tensor = configs->input;
    aidget_tensor_t *output_tensor = configs->output;

    float *input = (float *)input_tensor->p_tensor;
    float *output = (float *)output_tensor->p_tensor;
    int input_length = aidget_get_tensor_length(input_tensor);
    float num = configs->num;

    for (int i = 0; i < input_length; i++) {
        if (input[i] >= num) {
            output[i] = input[i];
        } else {
            output[i] = num;
        }
    }

    AIDGET_TIMER_END_FLOPS(configs->identifier, "maximum", input_length);
    AIDGET_DUMP_TENSOR_F32(configs->identifier, "maximum", configs->output);
    return 0;
}
