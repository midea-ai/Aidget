/*
 * Copyright (c) 2023-2026 Midea.
 * SPDX-License-Identifier: Apache-2.0
 */

/* sub: operator implementation. */

#include "aidget.h"

int aidget_sub(aidget_sub_config_t *configs) {
    AIDGET_TIMER_BEGIN();

#ifdef DYNAMIC_INPUT
    //shape adjustment for dynamic input
    if (configs->input[0]->tensor_shape[2] != 1) {
        configs->output->tensor_shape[2] = configs->input[0]->tensor_shape[2];
    }
#endif

    aidget_tensor_t *input_0_tensor = configs->input[0];
    aidget_tensor_t *input_1_tensor = configs->input[1];
    aidget_tensor_t *output_tensor = configs->output;

    float *input_0 = (float *)input_0_tensor->p_tensor;
    float *input_1 = (float *)input_1_tensor->p_tensor;
    float *output = (float *)output_tensor->p_tensor;
    int input_0_length = aidget_get_tensor_length(input_0_tensor);
    int input_1_length = aidget_get_tensor_length(input_1_tensor);
    int output_length = aidget_get_tensor_length(output_tensor);

    if (input_0_length == input_1_length) {
#ifdef DSP_HIFI5
        int status = xa_nn_elm_sub_f32xf32_f32(output, input_0, input_1, input_0_length);
        AIDGET_ASSERT(status == 0);
#else
        for (int i = 0; i < input_0_length; i++) {
            output[i] = input_0[i] - input_1[i];
        }
#endif
    } else if (input_0_length == 1) {
        for (int i = 0; i < input_1_length; i++) {
            output[i] = input_0[0] - input_1[i];
        }
    } else if (input_1_length == 1) {
        for (int i = 0; i < input_0_length; i++) {
            output[i] = input_0[i] - input_1[0];
        }
    } else if (input_0_tensor->tensor_shape[3] == input_1_tensor->tensor_shape[3]) {
        int loop_length_0 =
            input_0_tensor->tensor_shape[0] * input_0_tensor->tensor_shape[1] * input_0_tensor->tensor_shape[2];
        int loop_length_1 =
            input_1_tensor->tensor_shape[0] * input_1_tensor->tensor_shape[1] * input_1_tensor->tensor_shape[2];
        int share_length_0 = input_0_tensor->tensor_shape[3];
        int share_length_1 = input_0_tensor->tensor_shape[3];
        if (loop_length_0 == 1) {
            for (int i = 0; i < loop_length_1; i++) {
                for (int j = 0; j < share_length_1; j++) {
                    output[i * share_length_1 + j] = input_0[j] - input_1[i * share_length_1 + j];
                }
            }
        } else {
            for (int i = 0; i < loop_length_0; i++) {
                for (int j = 0; j < share_length_0; j++) {
                    output[i * share_length_0 + j] = input_0[i * share_length_0 + j] - input_1[j];
                }
            }
        }
    } else {
        int loop_length =
            input_0_tensor->tensor_shape[0] * input_0_tensor->tensor_shape[1] * input_0_tensor->tensor_shape[2];

        if (input_0_tensor->tensor_shape[3] == 1 && input_1_length == input_1_tensor->tensor_shape[3]) {
            int share_length = input_1_tensor->tensor_shape[3];
            for (int i = 0; i < loop_length; i++) {
                for (int j = 0; j < share_length; j++) {
                    output[i * share_length + j] = input_0[i] - input_1[j];
                }
            }
        } else if (input_0_tensor->tensor_shape[3] == 1 && input_1_length != input_1_tensor->tensor_shape[3]) {
            int share_length = input_1_tensor->tensor_shape[3];
            for (int i = 0; i < loop_length; i++) {
                for (int j = 0; j < share_length; j++) {
                    output[i * share_length + j] = input_0[i] - input_1[i * share_length + j];
                }
            }
        } else if (input_1_tensor->tensor_shape[3] == 1) {
            int share_length = input_0_tensor->tensor_shape[3];
            for (int i = 0; i < loop_length; i++) {
                for (int j = 0; j < share_length; j++) {
                    output[i * share_length + j] = input_0[i * share_length + j] - input_1[i];
                }
            }
        } else {
            AIDGET_LOGE("sub[%d] to do\n", configs->identifier);
        }
    }

    AIDGET_TIMER_END(configs->identifier, "sub");

    AIDGET_DUMP_TENSOR_F32(configs->identifier, "sub", configs->output);
    return 0;
}
