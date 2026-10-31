/*
 * Copyright (c) 2023-2026 Midea.
 * SPDX-License-Identifier: Apache-2.0
 */

/* mean: operator implementation. */

#include "aidget.h"

int aidget_mean(aidget_mean_config_t *configs) {
    AIDGET_TIMER_BEGIN();

#ifdef DYNAMIC_INPUT
    //shape adjustment for dynamic input
    configs->output->tensor_shape[2] = configs->input->tensor_shape[2];
#endif

    aidget_tensor_t *input_tensor = configs->input;
    aidget_tensor_t *output_tensor = configs->output;

    float *input_ptr = (float *)input_tensor->p_tensor;
    float *output_ptr = (float *)output_tensor->p_tensor;
    int input_length = aidget_get_tensor_length(input_tensor);
    int *input_shape = input_tensor->tensor_shape;

    int loop_length = aidget_get_tensor_length(output_tensor);
    int accum_length = input_length / loop_length;
    for (int i = 0; i < loop_length; i++) {
        float temp = 0.f;
        for (int j = 0; j < accum_length; j++) {
            temp += input_ptr[i * accum_length + j];
        }
        output_ptr[i] = temp / accum_length;
    }

    AIDGET_TIMER_END(configs->identifier, "mean");

    AIDGET_DUMP_TENSOR_F32(configs->identifier, "mean", configs->output);
    return 0;
}
