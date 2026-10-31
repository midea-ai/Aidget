/*
 * Copyright (c) 2023-2026 Midea.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <math.h>
#include "aidget.h"

int aidget_gelu(aidget_gelu_config_t *configs) {
    AIDGET_TIMER_BEGIN();
    const float *input = configs->input->p_tensor;
    float *output = configs->output->p_tensor;
    int count = aidget_get_tensor_length(configs->input);
    if (configs->approximate) {
        for (int i = 0; i < count; ++i) {
            float x = input[i];
            output[i] = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
        }
    } else {
        for (int i = 0; i < count; ++i) {
            float x = input[i];
            output[i] = 0.5f * x * (1.0f + erff(x * 0.7071067812f));
        }
    }
    AIDGET_TIMER_END(configs->identifier, "gelu");
    AIDGET_DUMP_TENSOR_F32(configs->identifier, "gelu", configs->output);
    return 0;
}
