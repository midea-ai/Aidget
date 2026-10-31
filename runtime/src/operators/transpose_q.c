/*
 * Copyright (c) 2023-2026 Midea.
 * SPDX-License-Identifier: Apache-2.0
 */

/* transpose_q: operator implementation. */

#include "aidget.h"

int aidget_transpose_q(aidget_transpose_q_config_t *configs) {
    AIDGET_TIMER_BEGIN();

    aidget_tensor_q_t *input_tensor = configs->input;
    aidget_tensor_q_t *output_tensor = configs->output;
    int8_t *input = (int8_t *)input_tensor->p_tensor;
    int8_t *output = (int8_t *)output_tensor->p_tensor;
    int *perm = configs->perm;

    int perm_max = 0;
    for (int i = 0; i < 4; i++) {
        if (perm_max < perm[i]) {
            perm_max = perm[i];
        }
    }
#ifdef DYNAMIC_INPUT
    //shape adjustment for dynamic input
    if (perm_max == 3) {
        output_tensor->tensor_shape[0] = input_tensor->tensor_shape[perm[0]];
        output_tensor->tensor_shape[1] = input_tensor->tensor_shape[perm[1]];
        output_tensor->tensor_shape[2] = input_tensor->tensor_shape[perm[2]];
        output_tensor->tensor_shape[3] = input_tensor->tensor_shape[perm[3]];
    } else if (perm_max == 2) {
        output_tensor->tensor_shape[1] = input_tensor->tensor_shape[perm[1] + 1];
        output_tensor->tensor_shape[2] = input_tensor->tensor_shape[perm[2] + 1];
        output_tensor->tensor_shape[3] = input_tensor->tensor_shape[perm[3] + 1];
    } else if (perm_max == 1) {
        output_tensor->tensor_shape[2] = input_tensor->tensor_shape[perm[2] + 2];
        output_tensor->tensor_shape[3] = input_tensor->tensor_shape[perm[3] + 2];
    } else {
        AIDGET_LOGE("transpose to do\n");
    }
#endif

    int input_stride[4] = {0};
    int stride[4] = {0};

    input_stride[0] = input_tensor->tensor_shape[1] * input_tensor->tensor_shape[2] * input_tensor->tensor_shape[3];
    input_stride[1] = input_tensor->tensor_shape[2] * input_tensor->tensor_shape[3];
    input_stride[2] = input_tensor->tensor_shape[3];
    input_stride[3] = 1;

    if (perm_max == 3) {
        stride[0] = input_stride[perm[0]];
        stride[1] = input_stride[perm[1]];
        stride[2] = input_stride[perm[2]];
        stride[3] = input_stride[perm[3]];
    } else if (perm_max == 2) {
        stride[0] = input_stride[0];
        stride[1] = input_stride[perm[1] + 1];
        stride[2] = input_stride[perm[2] + 1];
        stride[3] = input_stride[perm[3] + 1];
    } else if (perm_max == 1) {
        stride[0] = input_stride[0];
        stride[1] = input_stride[1];
        stride[2] = input_stride[perm[2] + 2];
        stride[3] = input_stride[perm[3] + 2];
    } else {
        AIDGET_LOGE("transpose to do\n");
    }

    int output0 = output_tensor->tensor_shape[0];
    int output1 = output_tensor->tensor_shape[1];
    int output2 = output_tensor->tensor_shape[2];
    int output3 = output_tensor->tensor_shape[3];
    int outStride0 = output1 * output2 * output3;
    int outStride1 = output2 * output3;
    int outStride2 = output3;

    for (int i = 0; i < output0; i++) {
        for (int j = 0; j < output1; j++) {
            for (int k = 0; k < output2; k++) {
                for (int l = 0; l < output3; l++) {
                    output[i * outStride0 + j * outStride1 + k * outStride2 + l] =
                        input[i * stride[0] + j * stride[1] + k * stride[2] + l * stride[3]];
                }
            }
        }
    }

    AIDGET_TIMER_END(configs->identifier, "transpose q");

    AIDGET_DUMP_TENSOR_I8(configs->identifier, "transpose_q", configs->output);
    return 0;
}
