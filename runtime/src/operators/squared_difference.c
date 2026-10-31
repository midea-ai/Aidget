/*
 * Copyright (c) 2023-2026 Midea.
 * SPDX-License-Identifier: Apache-2.0
 */

/* squared_difference: operator implementation. */

#include "aidget.h"

int aidget_squared_difference(aidget_squared_difference_config_t *configs) {
    AIDGET_TIMER_BEGIN();

#ifdef DYNAMIC_INPUT
    //shape adjustment for dynamic input
    configs->output->tensor_shape[2] = configs->input[0]->tensor_shape[2];
#endif
    aidget_tensor_t *input_0_tensor = configs->input[0];
    aidget_tensor_t *input_1_tensor = configs->input[1];
    aidget_tensor_t *output_tensor = configs->output;

    float *input_0_ptr = (float *)input_0_tensor->p_tensor;
    float *input_1_ptr = (float *)input_1_tensor->p_tensor;
    float *output_ptr = (float *)output_tensor->p_tensor;
    int input_0_length = aidget_get_tensor_length(input_0_tensor);
    int input_1_length = aidget_get_tensor_length(input_1_tensor);

    int last_length = configs->input[0]->tensor_shape[3];

    if (input_1_length == 1) {
        for (int i = 0; i < input_0_length; ++i) {
            float difference = input_0_ptr[i] - input_1_ptr[0];
            output_ptr[i] = difference * difference;
        }
    } else if (configs->input[0]->tensor_shape[3] == configs->input[1]->tensor_shape[3]) {
        for (int i = 0; i < input_0_length; i++) {
            output_ptr[i] = (input_0_ptr[i] - input_1_ptr[i]) * (input_0_ptr[i] - input_1_ptr[i]);
        }
    } else {
        for (int i = 0; i < input_1_length; i++) {
            for (int j = 0; j < last_length; j++) {
                int index = i * last_length + j;
                output_ptr[index] = (input_0_ptr[index] - input_1_ptr[i]) * (input_0_ptr[index] - input_1_ptr[i]);
            }
        }
    }

    AIDGET_TIMER_END(configs->identifier, "squared_difference");

    AIDGET_DUMP_TENSOR_F32(configs->identifier, "squared_difference", configs->output);
    return 0;
}
