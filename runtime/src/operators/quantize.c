/*
 * Copyright (c) 2023-2026 Midea.
 * SPDX-License-Identifier: Apache-2.0
 */

/* quantize: operator implementation. */

#include <math.h>
#include "aidget.h"

int aidget_quantize(aidget_quantize_config_t *configs) {
    AIDGET_TIMER_BEGIN();

#ifdef DYNAMIC_INPUT
    //shape adjustment for dynamic input
    configs->output->tensor_shape[2] = configs->input->tensor_shape[2];
#endif

    aidget_tensor_t *input_tensor = configs->input;
    aidget_tensor_q_t *output_tensor = configs->output;
    float *input_ptr = (float *)input_tensor->p_tensor;
    int8_t *output_ptr = (int8_t *)output_tensor->p_tensor;

    int output_zero_point = output_tensor->zero_point;
    float output_scale = output_tensor->scale;
    int data_length = aidget_get_tensor_length(input_tensor);

    for (int i = 0; i < data_length; i++) {
        // TFLite rounds the scaled value before adding the integer zero point.
        float value = roundf(input_ptr[i] / output_scale) + output_zero_point;
        output_ptr[i] = (int8_t)AIDGET_MINMAX(value, -128.0f, 127.0f);
    }

    AIDGET_TIMER_END(configs->identifier, "quantize");

    AIDGET_DUMP_TENSOR_I8(configs->identifier, "quantize", configs->output);
    return 0;
}
