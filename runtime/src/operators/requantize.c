/*
 * Copyright (c) 2023-2026 Midea.
 * SPDX-License-Identifier: Apache-2.0
 */

/* requantize: operator implementation. */

#include <math.h>
#include "aidget.h"

int aidget_requantize(aidget_requantize_config_t *configs) {
    AIDGET_TIMER_BEGIN();
    aidget_tensor_q_t *input_tensor = configs->input;
    aidget_tensor_q_t *output_tensor = configs->output;
    int8_t *input = (int8_t *)input_tensor->p_tensor;
    int8_t *output = (int8_t *)output_tensor->p_tensor;

    float input_scale = input_tensor->scale;
    float output_scale = output_tensor->scale;
    int input_zero_point = input_tensor->zero_point;
    int output_zero_point = output_tensor->zero_point;
    int data_length = aidget_get_tensor_q_length(input_tensor);

    for (int i = 0; i < data_length; i++) {
        float real_value = (input[i] - input_zero_point) * input_scale;
        int output_int = (int)roundf(real_value / output_scale + output_zero_point);
        if (output_int < -128) {
            output[i] = -128;
        } else if (output_int > 127) {
            output[i] = 127;
        } else {
            output[i] = (int8_t)output_int;
        }
    }

    AIDGET_TIMER_END_FLOPS(configs->identifier, "requantize", data_length);
    AIDGET_DUMP_TENSOR_I8(configs->identifier, "requantize", configs->output);
    return 0;
}
