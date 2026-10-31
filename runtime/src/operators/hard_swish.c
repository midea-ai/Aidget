/*
 * Copyright (c) 2023-2026 Midea.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "aidget.h"

int aidget_hard_swish(aidget_mean_config_t *configs) {
    const float *input = configs->input->p_tensor;
    float *output = configs->output->p_tensor;
    const int length = aidget_get_tensor_length(configs->input);
    for (int i = 0; i < length; ++i) {
        const float x = input[i];
        const float gate = x + 3.f;
        output[i] = x * (gate < 0.f ? 0.f : (gate > 6.f ? 6.f : gate)) * (1.f / 6.f);
    }
    return 0;
}
