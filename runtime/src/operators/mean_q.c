/*
 * Copyright (c) 2023-2026 Midea.
 * SPDX-License-Identifier: Apache-2.0
 */

/* mean_q: operator implementation. */

#include <math.h>
#include "aidget.h"

int aidget_mean_q(aidget_mean_q_config_t *configs) {
    AIDGET_TIMER_BEGIN();

#ifdef DYNAMIC_INPUT
    //shape adjustment for dynamic input
    configs->output->tensor_shape[2] = configs->input->tensor_shape[2];
#endif

    aidget_tensor_q_t *input_tensor = configs->input;
    aidget_tensor_q_t *output_tensor = configs->output;
    int8_t *input = (int8_t *)input_tensor->p_tensor;
    int8_t *output = (int8_t *)output_tensor->p_tensor;
    int input_zero_point = input_tensor->zero_point;
    int output_zero_point = output_tensor->zero_point;
    float input_scale = input_tensor->scale;
    float output_scale = output_tensor->scale;

    int loop_length = input_tensor->tensor_shape[0] * input_tensor->tensor_shape[1] * input_tensor->tensor_shape[2];
    int accum_length = input_tensor->tensor_shape[3];
    // to do: axis
    for (int i = 0; i < loop_length; i++) {
        float temp = 0.f;
        for (int j = 0; j < accum_length; j++) {
            temp += (input[i * accum_length + j] - input_zero_point) * input_scale;
        }
        int output_int = (int)roundf(temp / accum_length / output_scale + output_zero_point);
        if (output_int < -128) {
            output[i] = -128;
        } else if (output_int > 127) {
            output[i] = 127;
        } else {
            output[i] = (int8_t)output_int;
        }
    }

    AIDGET_TIMER_END_FLOPS(configs->identifier, "mean_q", aidget_get_tensor_q_length(configs->input));
    AIDGET_DUMP_TENSOR_I8(configs->identifier, "mean_q", configs->output);
    return 0;
}
