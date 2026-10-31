/*
 * Copyright (c) 2023-2026 Midea.
 * SPDX-License-Identifier: Apache-2.0
 */

/* log: operator implementation. */

#include <math.h>
#include "aidget.h"

int aidget_log(aidget_log_config_t *configs) {
    AIDGET_TIMER_BEGIN();

    aidget_tensor_t *input_tensor = configs->input;
    aidget_tensor_t *output_tensor = configs->output;
    float *input_ptr = (float *)input_tensor->p_tensor;
    float *output_ptr = (float *)output_tensor->p_tensor;
    int input_length = aidget_get_tensor_length(input_tensor);

    for (int i = 0; i < input_length; i++) {
        output_ptr[i] = log(input_ptr[i]);
    }

    AIDGET_TIMER_END(configs->identifier, "log");

    AIDGET_DUMP_TENSOR_F32(configs->identifier, "log", configs->output);
    return 0;
}
