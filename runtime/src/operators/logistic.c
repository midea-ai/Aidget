/*
 * Copyright (c) 2023-2026 Midea.
 * SPDX-License-Identifier: Apache-2.0
 */

/* logistic: operator implementation. */

#include <math.h>
#include "aidget.h"

int aidget_logistic(aidget_logistic_config_t *configs) {
    AIDGET_TIMER_BEGIN();

    aidget_tensor_t *input_tensor = configs->input;
    aidget_tensor_t *output_tensor = configs->output;
    float *input_ptr = (float *)input_tensor->p_tensor;
    float *output_ptr = (float *)output_tensor->p_tensor;
    int input_length = aidget_get_tensor_length(input_tensor);

#ifndef USE_FAST_EXP
    for (int i = 0; i < input_length; i++) {
        output_ptr[i] = 1.0 / (1.0 + exp(-input_ptr[i]));
    }
#else
    static float parameters[] = {0.6931471805599453, 1.4426950408889634, 1.0f,         1.0f, 0.5f,
                                 1.0f / 6.0f,        1.0f / 24.0f,       1.0f / 120.0f};
    float param = parameters[0];
    float xLimit = 87;
    for (int i = 0; i < input_length; ++i) {
        float x = -input_ptr[i];
        x = AIDGET_MINMAX(x, -xLimit, xLimit);
        int div = (x * parameters[1]);
        int div2 = (div + 127) << 23;
        float xReamin = x - div * param;
        float expBasic = *(float *)(&div2);
        float t = xReamin;
        float expRemain =
            ((((parameters[7] * t + parameters[6]) * t + parameters[5]) * t + parameters[4]) * t + parameters[3]) * t +
            parameters[2];
        output_ptr[i] = expBasic * expRemain;
        output_ptr[i] = 1.0f / (1.0f + output_ptr[i]);
    }
#endif

    AIDGET_TIMER_END(configs->identifier, "logistic");

    AIDGET_DUMP_TENSOR_F32(configs->identifier, "logistic", configs->output);
    return 0;
}
