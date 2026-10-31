/*
 * Copyright (c) 2023-2026 Midea.
 * SPDX-License-Identifier: Apache-2.0
 */

/* sqrt: operator implementation. */

#include <math.h>
#include "aidget.h"

int aidget_sqrt(aidget_sqrt_config_t *configs) {
    AIDGET_TIMER_BEGIN();
    aidget_tensor_t *input_tensor = configs->input;
    aidget_tensor_t *output_tensor = configs->output;

    float *input = (float *)input_tensor->p_tensor;
    float *output = (float *)output_tensor->p_tensor;
    int input_length = aidget_get_tensor_length(input_tensor);

#ifdef DSP_HIFI5
    xa_nn_elm_sqrt_f32_f32(output, input, input_length);
#else
    for (int i = 0; i < input_length; i++) {
        output[i] = sqrt(input[i]);
    }
#endif

    AIDGET_TIMER_END_FLOPS(configs->identifier, "sqrt", input_length);
    AIDGET_DUMP_TENSOR_F32(configs->identifier, "sqrt", configs->output);
    return 0;
}
