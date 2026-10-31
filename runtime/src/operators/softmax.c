/*
 * Copyright (c) 2023-2026 Midea.
 * SPDX-License-Identifier: Apache-2.0
 */

/* softmax: operator implementation. */

#include <math.h>
#include <float.h>
#include <string.h>
#include "aidget.h"

int aidget_softmax(aidget_softmax_config_t *configs) {
    AIDGET_TIMER_BEGIN();

    aidget_tensor_t *input_tensor = configs->input;
    aidget_tensor_t *output_tensor = configs->output;
    float *input_ptr = (float *)input_tensor->p_tensor;
    float *output_ptr = (float *)output_tensor->p_tensor;

    const int input_length = aidget_get_tensor_length(input_tensor);
    const int *input_shape = input_tensor->tensor_shape;
    const int outer_size = input_shape[0] * input_shape[1] * input_shape[2];
    const int depth = input_shape[3];

    const float a0 = 1.0f / 120;
    const float a1 = 1.0f / 24;
    const float a2 = 1.0f / 6;
    float param = log(2.0f);
    float xLimit = 87;

    for (int i = 0; i < outer_size; ++i) {
        float max_in_row = -FLT_MAX;
        for (int c = 0; c < depth; ++c) {
            float value = input_ptr[i * depth + c];
            if (value > max_in_row) {
                max_in_row = value;
            }
        }
        float sum = 0.f;
        for (int c = 0; c < depth; ++c) {
            float exp_c;
            float x = input_ptr[i * depth + c] - max_in_row;
            x = AIDGET_MINMAX(x, -xLimit, xLimit);
            int div = (x / param);
            int div2 = (div + 127) << 23;
            float xReamin = x - div * param;
            float expBasic;
            memcpy(&expBasic, &div2, sizeof(expBasic));

            float t = xReamin;
            float expRemain = ((((a0 * t + a1) * t + a2) * t + 0.5f) * t + 1.0f) * t + 1.0f;
            exp_c = expBasic * expRemain;
            output_ptr[i * depth + c] = exp_c;
            sum += exp_c;
        }

        for (int c = 0; c < depth; ++c) {
            output_ptr[i * depth + c] = output_ptr[i * depth + c] / sum;
        }
    }

    AIDGET_TIMER_END(configs->identifier, "softmax");

    AIDGET_DUMP_TENSOR_F32(configs->identifier, "softmax", configs->output);
    return 0;
}
