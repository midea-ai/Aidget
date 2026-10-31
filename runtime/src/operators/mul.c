/*
 * Copyright (c) 2023-2026 Midea.
 * SPDX-License-Identifier: Apache-2.0
 */

/* mul: operator implementation. */

#include "aidget.h"

int aidget_mul(aidget_mul_config_t *configs) {
    AIDGET_TIMER_BEGIN();

    aidget_tensor_t *input_0_tensor = configs->input[0];
    aidget_tensor_t *input_1_tensor = configs->input[1];
    aidget_tensor_t *output_tensor = configs->output;
    float *input_0_ptr = (float *)input_0_tensor->p_tensor;
    float *input_1_ptr = (float *)input_1_tensor->p_tensor;
    float *output_ptr = (float *)output_tensor->p_tensor;
    const int input_0_length = aidget_get_tensor_length(input_0_tensor);
    const int input_1_length = aidget_get_tensor_length(input_1_tensor);
    int *input_0_shape = input_0_tensor->tensor_shape;
    int *input_1_shape = input_1_tensor->tensor_shape;

    if (input_0_length == input_1_length) {
        for (int i = 0; i < input_0_length; i++) {
            output_ptr[i] = input_0_ptr[i] * input_1_ptr[i];
        }
    } else if (input_0_length == 1) {
        for (int i = 0; i < input_1_length; i++) {
            output_ptr[i] = input_0_ptr[0] * input_1_ptr[i];
        }
    } else if (input_1_length == 1) {
        for (int i = 0; i < input_0_length; i++) {
            output_ptr[i] = input_0_ptr[i] * input_1_ptr[0];
        }
    } else if (input_0_shape[3] == input_1_shape[3]) {
        const int loop_length = input_0_shape[0] * input_0_shape[1] * input_0_shape[2];
        const int share_length = input_0_shape[3];
        float *out_ptr = output_ptr;
        float *in0_ptr = input_0_ptr;

        for (int i = 0; i < loop_length; i++) {
            for (int j = 0; j < share_length; j++) {
                out_ptr[j] = in0_ptr[j] * input_1_ptr[j];
            }
            out_ptr += share_length;
            in0_ptr += share_length;
        }
    } else {
        const int loop_length = input_0_shape[0] * input_0_shape[1] * input_0_shape[2];
        if (input_0_shape[3] == 1 && input_1_length == input_1_shape[3]) {
            int share_length = input_1_shape[3];
            float *out_ptr = output_ptr;
            for (int i = 0; i < loop_length; i++) {
                for (int j = 0; j < share_length; j++) {
                    out_ptr[j] = input_0_ptr[i] * input_1_ptr[j];
                }
                out_ptr += share_length;
            }
        } else if (input_0_shape[3] == 1 && input_1_length != input_1_shape[3]) {
            const int share_length = input_1_shape[3];
            float *out_ptr = output_ptr;
            float *in1_ptr = input_1_ptr;
            for (int i = 0; i < loop_length; i++) {
                for (int j = 0; j < share_length; j++) {
                    out_ptr[j] = input_0_ptr[i] * in1_ptr[j];
                }
                out_ptr += share_length;
                in1_ptr += share_length;
            }
        } else if (input_1_shape[3] == 1) {
            const int share_length = input_0_shape[3];
            float *out_ptr = output_ptr;
            float *in0_ptr = input_0_ptr;
            for (int i = 0; i < loop_length; i++) {
                for (int j = 0; j < share_length; j++) {
                    out_ptr[j] = in0_ptr[j] * input_1_ptr[i];
                }
                out_ptr += share_length;
                in0_ptr += share_length;
            }
        } else {
            AIDGET_LOGE("mul[%d] to do\n", configs->identifier);
        }
    }

    AIDGET_TIMER_END(configs->identifier, "mul");

    AIDGET_DUMP_TENSOR_F32(configs->identifier, "mul", configs->output);
    return 0;
}
