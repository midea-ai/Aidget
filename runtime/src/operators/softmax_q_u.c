/*
 * Copyright (c) 2023-2026 Midea.
 * SPDX-License-Identifier: Apache-2.0
 */

/* softmax_q_u: operator implementation. */

#include <math.h>
#include "aidget.h"

int aidget_softmax_q_u(aidget_softmax_q_config_t *configs) {
    AIDGET_TIMER_BEGIN();

    aidget_tensor_q_t *input_tensor = configs->input;
    aidget_tensor_q_t *output_tensor = configs->output;
    uint8_t *input_ptr = (uint8_t *)input_tensor->p_tensor;
    uint8_t *output_ptr = (uint8_t *)output_tensor->p_tensor;

    int input_zero_point = input_tensor->zero_point;
    int output_zero_point = output_tensor->zero_point;
    float input_scale = input_tensor->scale;
    float output_scale = output_tensor->scale;
    const int *input_shape = input_tensor->tensor_shape;
    const int outer_size = input_shape[0] * input_shape[1] * input_shape[2];
    const int depth = input_shape[3];

    const float a0 = 1.0f / 120;
    const float a1 = 1.0f / 24;
    const float a2 = 1.0f / 6;
    float param = log(2.0f);
    float xLimit = 87;

    for (int i = 0; i < outer_size; ++i) {
        uint8_t max_in_row = 0;
        for (int c = 0; c < depth; ++c) {
            uint8_t value = input_ptr[i * depth + c];
            if (value > max_in_row) {
                max_in_row = value;
            }
        }
        float sum = 0.f;
        float output_ptr_f[depth];
        for (int c = 0; c < depth; ++c) {
            float exp_c;
            float x = (input_ptr[i * depth + c] - max_in_row) * input_scale;
            x = AIDGET_MINMAX(x, -xLimit, xLimit);
            int div = (x / param);
            int div2 = (div + 127) << 23;
            float xReamin = x - div * param;
            float expBasic = *(float *)(&div2);

            float t = xReamin;
            float expRemain = ((((a0 * t + a1) * t + a2) * t + 0.5f) * t + 1.0f) * t + 1.0f;
            exp_c = expBasic * expRemain;
            output_ptr_f[c] = exp_c;
            sum += exp_c;
        }

        for (int c = 0; c < depth; ++c) {
            output_ptr[i * depth + c] =
                aidget_convert_float_to_uint8(output_ptr_f[c] / sum / output_scale + output_zero_point);
        }
    }

    AIDGET_TIMER_END(configs->identifier, "softmax_q_u");

    AIDGET_DUMP_TENSOR_U8(configs->identifier, "softmax_q_u", configs->output);
    return 0;
}
