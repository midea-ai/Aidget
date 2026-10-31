/*
 * Copyright (c) 2023-2026 Midea.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "aidget.h"
int aidget_neg(aidget_neg_config_t *configs) {
    const float *input = configs->input->p_tensor;
    float *output = configs->output->p_tensor;
    const int length = aidget_get_tensor_length(configs->input);
    for (int i = 0; i < length; ++i) {
        output[i] = -input[i];
    }
    return 0;
}
