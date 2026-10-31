/*
 * Copyright (c) 2023-2026 Midea.
 * SPDX-License-Identifier: Apache-2.0
 */

/* unpack: operator implementation. */

#include <string.h>
#include "aidget.h"

int aidget_unpack(aidget_unpack_config_t *configs) {
    AIDGET_TIMER_BEGIN();

    aidget_tensor_t *input_tensor = configs->input;
    const float *input_ptr = (const float *)input_tensor->p_tensor;
    int num = configs->num;
    int axis = (int)configs->axis;
    const int *dims = input_tensor->tensor_shape;

    if (num <= 0 || num > AIDGET_UNPACK_MAX_OUTPUTS) {
        AIDGET_LOGE("unpack: invalid num=%d (max=%d)\n", num, AIDGET_UNPACK_MAX_OUTPUTS);
        AIDGET_TIMER_END(configs->identifier, "unpack");
        return -1;
    }

    /* normalize negative axis: -1 -> last dim (3) */
    if (axis < 0) {
        axis += 4;
    }
    if (axis < 0 || axis >= 4) {
        AIDGET_LOGE("unpack: invalid axis=%d\n", axis);
        AIDGET_TIMER_END(configs->identifier, "unpack");
        return -1;
    }

    if (dims[axis] != num) {
        AIDGET_LOGE("unpack: dims[axis]=%d but num=%d\n", dims[axis], num);
        AIDGET_TIMER_END(configs->identifier, "unpack");
        return -1;
    }

    if (num == 1) {
        aidget_tensor_t *out0 = configs->outputs[0];
        if (out0 == NULL) {
            AIDGET_LOGE("unpack: outputs[0] is NULL when num==1\n");
            AIDGET_TIMER_END(configs->identifier, "unpack");
            return -1;
        }
        int out_len = aidget_get_tensor_length(out0);
        memcpy(out0->p_tensor, input_ptr, (size_t)out_len * sizeof(float));
        AIDGET_TIMER_END(configs->identifier, "unpack");
        return 0;
    }

    /* inner_dim = product of dimensions after axis; outer_dim = product before axis */
    int inner_dim = 1;
    for (int d = axis + 1; d < 4; d++) {
        inner_dim *= dims[d];
    }
    int outer_dim = 1;
    for (int d = 0; d < axis; d++) {
        outer_dim *= dims[d];
    }

    size_t copy_bytes = (size_t)inner_dim * sizeof(float);

    /* For each slice i along axis, write into outputs[i] */
    for (int i = 0; i < num; i++) {
        aidget_tensor_t *out_tensor = configs->outputs[i];
        if (out_tensor == NULL) {
            AIDGET_LOGE("unpack: outputs[%d] is NULL\n", i);
            AIDGET_TIMER_END(configs->identifier, "unpack");
            return -1;
        }
        float *out_ptr = (float *)out_tensor->p_tensor;

        for (int b = 0; b < outer_dim; b++) {
            const float *src = input_ptr + (size_t)b * num * inner_dim + (size_t)i * inner_dim;
            float *dst = out_ptr + (size_t)b * inner_dim;
            memcpy(dst, src, copy_bytes);
        }
    }

    AIDGET_TIMER_END(configs->identifier, "unpack");

    AIDGET_DUMP_TENSOR_F32(configs->identifier, "unpack", configs->outputs[0]);
    return 0;
}
