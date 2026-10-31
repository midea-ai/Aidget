/*
 * Copyright (c) 2023-2026 Midea.
 * SPDX-License-Identifier: Apache-2.0
 */

/* dequantize: operator implementation. */

#include "aidget.h"

int aidget_dequantize(aidget_dequantize_config_t *configs) {
    AIDGET_TIMER_BEGIN();

#ifdef DYNAMIC_INPUT
    //shape adjustment for dynamic input
    configs->output->tensor_shape[1] = configs->input->tensor_shape[1];
    configs->output->tensor_shape[2] = configs->input->tensor_shape[2];
#endif

    aidget_tensor_q_t *input_tensor = configs->input;
    aidget_tensor_t *output_tensor = configs->output;
    int8_t *input_ptr = (int8_t *)input_tensor->p_tensor;
    float *output_ptr = (float *)output_tensor->p_tensor;
    int input_zero_point = input_tensor->zero_point;
    float input_scale = input_tensor->scale;
    int data_length = aidget_get_tensor_q_length(input_tensor);

    for (int i = 0; i < data_length; i++) {
        output_ptr[i] = (input_ptr[i] - input_zero_point) * input_scale;
    }

    AIDGET_TIMER_END(configs->identifier, "dequantize");

    AIDGET_DUMP_TENSOR_F32(configs->identifier, "dequantize", configs->output);
    return 0;
}
