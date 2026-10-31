/*
 * Copyright (c) 2023-2026 Midea.
 * SPDX-License-Identifier: Apache-2.0
 */

/* slice_q: operator implementation. */

#include <string.h>
#include "aidget.h"

int aidget_slice_q(aidget_slice_q_config_t *configs) {
    AIDGET_TIMER_BEGIN();
    aidget_tensor_q_t *input_tensor = configs->input;
    aidget_tensor_q_t *output_tensor = configs->output;
    int8_t *input = (int8_t *)input_tensor->p_tensor;
    int8_t *output = (int8_t *)output_tensor->p_tensor;
    int output_length = aidget_get_tensor_q_length(output_tensor);
    int *begin = configs->begin;
    int input_stride[4];
    int output_stride[4];

    input_stride[0] = input_tensor->tensor_shape[1] * input_tensor->tensor_shape[2] * input_tensor->tensor_shape[3];
    input_stride[1] = input_tensor->tensor_shape[2] * input_tensor->tensor_shape[3];
    input_stride[2] = input_tensor->tensor_shape[3];
    input_stride[3] = 1;

    output_stride[0] = output_tensor->tensor_shape[1] * output_tensor->tensor_shape[2] * output_tensor->tensor_shape[3];
    output_stride[1] = output_tensor->tensor_shape[2] * output_tensor->tensor_shape[3];
    output_stride[2] = output_tensor->tensor_shape[3];
    output_stride[3] = 1;

    // Copy the largest contiguous suffix, including a whole-tensor copy.
    int data_size = 1;
    for (int i = 3; i >= 0; i--) {
        data_size *= output_tensor->tensor_shape[i];
        if (input_tensor->tensor_shape[i] != output_tensor->tensor_shape[i]) {
            break;
        }
    }

    for (int output_offset = 0; output_offset < output_length; output_offset += data_size) {
        int r = output_offset;
        int input_offset = 0;
        int output_cord;
        for (int j = 0; j < 4; j++) {
            output_cord = r / output_stride[j];
            output_cord += begin[j];
            input_offset += output_cord * input_stride[j];
            r = output_offset % output_stride[j];
        }
        memcpy(&output[output_offset], &input[input_offset], data_size * sizeof(uint8_t));
    }

    AIDGET_TIMER_END_BW(
        configs->identifier, "slice_q", aidget_get_tensor_q_length(configs->output) * (int)sizeof(int8_t));
    AIDGET_DUMP_TENSOR_I8(configs->identifier, "slice_q", configs->output);
    return 0;
}
