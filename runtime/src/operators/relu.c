/*
 * Copyright (c) 2023-2026 Midea.
 * SPDX-License-Identifier: Apache-2.0
 */

/* relu: operator implementation. */

#include <math.h>
#include "aidget.h"

int aidget_relu(aidget_relu_config_t *configs) {
    AIDGET_TIMER_BEGIN();

    aidget_tensor_t *input_tensor = configs->input;
    aidget_tensor_t *output_tensor = configs->output;

    float *input_ptr = (float *)input_tensor->p_tensor;
    float *output_ptr = (float *)output_tensor->p_tensor;
    int data_length = aidget_get_tensor_length(input_tensor);

    for (int i = 0; i < data_length; i++) {

        output_ptr[i] = (input_ptr[i] >= 0) ? input_ptr[i] : 0;
    }

    AIDGET_TIMER_END(configs->identifier, "relu");

    AIDGET_DUMP_TENSOR_F32(configs->identifier, "relu", configs->output);
    return 0;
}
