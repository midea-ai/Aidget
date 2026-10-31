/*
 * Copyright (c) 2023-2026 Midea.
 * SPDX-License-Identifier: Apache-2.0
 */

/* slice: operator implementation. */

#include <string.h>
#include "aidget.h"

int aidget_slice(aidget_slice_config_t *configs) {
    AIDGET_TIMER_BEGIN();

    aidget_tensor_t *input_tensor = configs->input;
    aidget_tensor_t *output_tensor = configs->output;
    float *input_ptr = (float *)input_tensor->p_tensor;
    float *output_ptr = (float *)output_tensor->p_tensor;
    int output_length = aidget_get_tensor_length(output_tensor);
    int *begin = configs->begin;
    const int *input_shape = input_tensor->tensor_shape;
    const int *output_shape = output_tensor->tensor_shape;

    int input_stride[4];
    int output_stride[4];

    input_stride[0] = input_shape[1] * input_shape[2] * input_shape[3];
    input_stride[1] = input_shape[2] * input_shape[3];
    input_stride[2] = input_shape[3];
    input_stride[3] = 1;

    output_stride[0] = output_shape[1] * output_shape[2] * output_shape[3];
    output_stride[1] = output_shape[2] * output_shape[3];
    output_stride[2] = output_shape[3];
    output_stride[3] = 1;

    // Copy the largest contiguous suffix, including a whole-tensor copy.
    int data_size = 1;
    for (int i = 3; i >= 0; i--) {
        data_size *= output_shape[i];
        if (input_shape[i] != output_shape[i]) {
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
        memcpy(&output_ptr[output_offset], &input_ptr[input_offset], data_size * sizeof(float));
    }

    AIDGET_TIMER_END(configs->identifier, "slice");

    AIDGET_DUMP_TENSOR_F32(configs->identifier, "slice", configs->output);
    return 0;
}
