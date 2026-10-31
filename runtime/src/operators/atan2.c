/*
 * Copyright (c) 2023-2026 Midea.
 * SPDX-License-Identifier: Apache-2.0
 */

/* atan2: operator implementation. */

#include <math.h>
#include "aidget.h"

int aidget_atan2(aidget_atan2_config_t *configs) {
    AIDGET_TIMER_BEGIN();

    aidget_tensor_t *input_0_tensor = configs->input[0];
    aidget_tensor_t *input_1_tensor = configs->input[1];
    aidget_tensor_t *output_tensor = configs->output;
    float *input_0_ptr = (float *)input_0_tensor->p_tensor;
    float *input_1_ptr = (float *)input_1_tensor->p_tensor;
    float *output_ptr = (float *)output_tensor->p_tensor;
    int input_length = aidget_get_tensor_length(input_0_tensor);

    for (int i = 0; i < input_length; i++) {
        output_ptr[i] = atan2f(input_0_ptr[i], input_1_ptr[i]);
    }

    AIDGET_TIMER_END(configs->identifier, "atan2");

    AIDGET_DUMP_TENSOR_F32(configs->identifier, "atan2", configs->output);
    return 0;
}
