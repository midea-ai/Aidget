/*
 * Copyright (c) 2023-2026 Midea.
 * SPDX-License-Identifier: Apache-2.0
 */

/* tanh: operator implementation. */

#include <math.h>
#include "aidget.h"

// Inline approximation of tanh
static inline float fast_tanh(float x) {
    float x2 = x * x;
    return x * (27 + x2) / (27 + 9 * x2);
}

int aidget_tanh(aidget_tanh_config_t *configs) {
    AIDGET_TIMER_BEGIN();

    aidget_tensor_t *input_tensor = configs->input;
    aidget_tensor_t *output_tensor = configs->output;
    float *input_ptr = (float *)input_tensor->p_tensor;
    float *output_ptr = (float *)output_tensor->p_tensor;
    const int input_length = aidget_get_tensor_length(input_tensor);

#ifndef USE_FAST_TANH
    for (int i = 0; i < input_length; i++) {
        output_ptr[i] = tanhf(input_ptr[i]);
    }
#else
    for (int i = 0; i < input_length; i++) {
        output_ptr[i] = fast_tanh(input_ptr[i]);
    }
#endif

    AIDGET_TIMER_END(configs->identifier, "tanh");

    AIDGET_DUMP_TENSOR_F32(configs->identifier, "tanh", configs->output);
    return 0;
}
