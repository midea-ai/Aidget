/*
 * Copyright (c) 2023-2026 Midea.
 * SPDX-License-Identifier: Apache-2.0
 */

/* sub_q: operator implementation. */

#include "aidget.h"

int aidget_sub_q(aidget_sub_q_config_t *configs) {
    AIDGET_TIMER_BEGIN();

#ifdef DYNAMIC_INPUT
    //shape adjustment for dynamic input
    configs->output->tensor_shape[1] = configs->input[0]->tensor_shape[1];
    configs->output->tensor_shape[2] = configs->input[0]->tensor_shape[2];
#endif

    aidget_tensor_q_t *input_0_tensor = configs->input[0];
    aidget_tensor_q_t *input_1_tensor = configs->input[1];
    aidget_tensor_q_t *output_tensor = configs->output;

    int8_t *input_0 = (int8_t *)input_0_tensor->p_tensor;
    int8_t *input_1 = (int8_t *)input_1_tensor->p_tensor;
    int8_t *output = (int8_t *)output_tensor->p_tensor;
    int input_0_length = aidget_get_tensor_q_length(input_0_tensor);
    int input_1_length = aidget_get_tensor_q_length(input_1_tensor);
    int output_length = aidget_get_tensor_q_length(output_tensor);
    int input_0_zero_point = input_0_tensor->zero_point;
    float input_0_multiplier = input_0_tensor->scale;
    int input_1_zero_point = input_1_tensor->zero_point;
    float input_1_multiplier = input_1_tensor->scale;
    int output_zero_point = output_tensor->zero_point;
    float output_multiplier = output_tensor->scale;
    float temp;

    if (input_0_length == input_1_length) {
        for (int i = 0; i < input_0_length; i++) {
            temp = ((input_0[i] - input_0_zero_point) * input_0_multiplier -
                    (input_1[i] - input_1_zero_point) * input_1_multiplier) /
                       output_multiplier +
                   output_zero_point;
            output[i] = aidget_convert_float_to_int8(temp);
        }
    } else if (input_1_length == 1) {
        for (int i = 0; i < input_0_length; i++) {
            temp = ((input_0[i] - input_0_zero_point) * input_0_multiplier -
                    (input_1[0] - input_1_zero_point) * input_1_multiplier) /
                       output_multiplier +
                   output_zero_point;
            output[i] = aidget_convert_float_to_int8(temp);
        }
    } else if (input_0_tensor->tensor_shape[3] == input_1_tensor->tensor_shape[3]) {
        int loop_length =
            input_0_tensor->tensor_shape[0] * input_0_tensor->tensor_shape[1] * input_0_tensor->tensor_shape[2];
        int share_length = input_0_tensor->tensor_shape[3];
        for (int i = 0; i < loop_length; i++) {
            for (int j = 0; j < share_length; j++) {
                temp = ((input_0[i * share_length + j] - input_0_zero_point) * input_0_multiplier -
                        (input_1[j] - input_1_zero_point) * input_1_multiplier) /
                           output_multiplier +
                       output_zero_point;
                output[i * share_length + j] = aidget_convert_float_to_int8(temp);
            }
        }
    } else {
        int loop_length =
            input_0_tensor->tensor_shape[0] * input_0_tensor->tensor_shape[1] * input_0_tensor->tensor_shape[2];
        int share_length = input_0_tensor->tensor_shape[3];
        for (int i = 0; i < loop_length; i++) {
            for (int j = 0; j < share_length; j++) {
                temp = ((input_0[i * share_length + j] - input_0_zero_point) * input_0_multiplier -
                        (input_1[i] - input_1_zero_point) * input_1_multiplier) /
                           output_multiplier +
                       output_zero_point;
                output[i * share_length + j] = aidget_convert_float_to_int8(temp);
            }
        }
    }

    AIDGET_TIMER_END_FLOPS(configs->identifier, "sub_q", input_0_length);
    AIDGET_DUMP_TENSOR_I8(configs->identifier, "sub_q", configs->output);
    return 0;
}
