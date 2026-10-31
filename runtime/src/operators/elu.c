/*
 * Copyright (c) 2023-2026 Midea.
 * SPDX-License-Identifier: Apache-2.0
 */

/* elu: operator implementation. */

#include <math.h>
#include "aidget.h"

int aidget_elu(aidget_elu_config_t *configs) {
    AIDGET_TIMER_BEGIN();

    float *input_ptr = (float *)configs->input->p_tensor;
    float *output_ptr = (float *)configs->output->p_tensor;
    int data_length = aidget_get_tensor_length(configs->input);

#ifndef USE_FAST_EXP
    for (int i = 0; i < data_length; i++) {
        if (input_ptr[i] >= 0) {
            output_ptr[i] = input_ptr[i];
        } else {
            output_ptr[i] = exp(input_ptr[i]) - 1;
        }
    }
#else
    static float parameters[] = {0.6931471805599453, 1.4426950408889634, 1.0f,         1.0f, 0.5f,
                                 1.0f / 6.0f,        1.0f / 24.0f,       1.0f / 120.0f};
    float param = parameters[0];
    const float xLimit = 87;

    for (int i = 0; i < data_length; i++) {
        if (input_ptr[i] >= 0) {
            output_ptr[i] = input_ptr[i];
        } else {
            float x = input_ptr[i];
            x = AIDGET_MINMAX(x, -xLimit, xLimit);
            int div = (x / param);
            int div2 = (div + 127) << 23;
            float xReamin = x - div * param;
            float expBasic = *(float *)(&div2);
            float t = xReamin;
            float expRemain =
                ((((parameters[7] * t + parameters[6]) * t + parameters[5]) * t + parameters[4]) * t + parameters[3]) *
                    t +
                parameters[2];
            output_ptr[i] = expBasic * expRemain - 1;
        }
    }
#endif
    AIDGET_TIMER_END(configs->identifier, "elu");

    AIDGET_DUMP_TENSOR_F32(configs->identifier, "elu", configs->output);
    return 0;
}
