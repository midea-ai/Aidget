/*
 * Copyright (c) 2023-2026 Midea.
 * SPDX-License-Identifier: Apache-2.0
 */

/* log_softmax: operator implementation. */

#include <math.h>
#include <float.h>
#include "aidget.h"

int aidget_log_softmax(aidget_log_softmax_config_t *configs) {
    AIDGET_TIMER_BEGIN();
    aidget_tensor_t *input_tensor = configs->input;
    aidget_tensor_t *output_tensor = configs->output;

    float *input_ptr = (float *)input_tensor->p_tensor;
    float *output_ptr = (float *)output_tensor->p_tensor;
    int input_length = aidget_get_tensor_length(input_tensor);

    int outer_size = input_tensor->tensor_shape[0] * input_tensor->tensor_shape[1] * input_tensor->tensor_shape[2];
    int depth = input_tensor->tensor_shape[3];
#ifdef DSP_HIFI5
    int status;
    for (int i = 0; i < outer_size; ++i) {
        float *out = &output[i * depth];
        float *in = &input[i * depth];
        status = xa_nn_vec_softmax_f32_f32(out, in, depth);
        status = xa_nn_elm_logn_f32_f32(out, out, depth);
    }
#else
    const float a0 = 1.0f / 120;
    const float a1 = 1.0f / 24;
    const float a2 = 1.0f / 6;
    float param = log(2.0f);
    float xLimit = 87;

    for (int i = 0; i < outer_size; ++i) {
        float max_in_row = FLT_MIN;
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
            float expBasic = *(float *)(&div2);

            float t = xReamin;
            float expRemain = ((((a0 * t + a1) * t + a2) * t + 0.5f) * t + 1.0f) * t + 1.0f;
            exp_c = expBasic * expRemain;
            output_ptr[i * depth + c] = exp_c;
            sum += exp_c;
        }

        // Compute result.
        for (int c = 0; c < depth; ++c) {
            output_ptr[i * depth + c] = log(output_ptr[i * depth + c] / sum);
        }
    }
#endif

    AIDGET_TIMER_END_FLOPS(configs->identifier, "log_softmax", input_length);
    AIDGET_DUMP_TENSOR_F32(configs->identifier, "log_softmax", configs->output);
    return 0;
}
