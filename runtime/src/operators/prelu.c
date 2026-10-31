/*
 * Copyright (c) 2023-2026 Midea.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "aidget.h"

int aidget_prelu(aidget_prelu_config_t *configs) {
    AIDGET_TIMER_BEGIN();
    const float *input = configs->input[0]->p_tensor;
    const float *alpha = configs->input[1]->p_tensor;
    float *output = configs->output->p_tensor;
    const int *shape = configs->input[0]->tensor_shape;
    const int *as = configs->input[1]->tensor_shape;
    int stride[4], size = 1;
    for (int d = 3; d >= 0; --d) {
        stride[d] = as[d] == 1 ? 0 : size;
        size *= as[d];
    }
    for (int a = 0; a < shape[0]; ++a) {
        for (int b = 0; b < shape[1]; ++b) {
            for (int c = 0; c < shape[2]; ++c) {
                const float *slope = alpha + a * stride[0] + b * stride[1] + c * stride[2];
                for (int d = 0; d < shape[3]; ++d) {
                    float value = *input++;
                    *output++ = value >= 0.f ? value : value * slope[d * stride[3]];
                }
            }
        }
    }
    AIDGET_TIMER_END(configs->identifier, "prelu");
    AIDGET_DUMP_TENSOR_F32(configs->identifier, "prelu", configs->output);
    return 0;
}
