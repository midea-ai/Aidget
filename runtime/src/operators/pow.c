/*
 * Copyright (c) 2023-2026 Midea.
 * SPDX-License-Identifier: Apache-2.0
 */

/* pow: operator implementation. */

#include <math.h>
#include "aidget.h"

int aidget_pow(aidget_pow_config_t *configs) {
    AIDGET_TIMER_BEGIN();

    aidget_tensor_t *input_tensor = configs->input;
    aidget_tensor_t *output_tensor = configs->output;

    float *input_ptr = (float *)input_tensor->p_tensor;
    float *output_ptr = (float *)output_tensor->p_tensor;
    float exponent = configs->exponent;
    int data_length = aidget_get_tensor_length(input_tensor);

    if (exponent == 2.0f) {
        for (int i = 0; i < data_length; i++) {
            output_ptr[i] = input_ptr[i] * input_ptr[i];
        }
    } else if (exponent == 0.5f) {
        for (int i = 0; i < data_length; i++) {
            output_ptr[i] = sqrtf(input_ptr[i]);
        }
    } else {
        for (int i = 0; i < data_length; i++) {
            output_ptr[i] = powf(input_ptr[i], exponent);
        }
    }

    AIDGET_TIMER_END(configs->identifier, "pow");

    AIDGET_DUMP_TENSOR_F32(configs->identifier, "pow", configs->output);
    return 0;
}
