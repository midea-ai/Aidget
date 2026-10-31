/*
 * Copyright (c) 2023-2026 Midea.
 * SPDX-License-Identifier: Apache-2.0
 */

/* sum: operator implementation. */

#include "aidget.h"

int aidget_sum(aidget_sum_config_t *configs) {
    AIDGET_TIMER_BEGIN();

    aidget_tensor_t *input_tensor = configs->input;
    aidget_tensor_t *output_tensor = configs->output;

    float *input_ptr = (float *)input_tensor->p_tensor;
    float *output_ptr = (float *)output_tensor->p_tensor;
    int *input_shape = input_tensor->tensor_shape;

    int8_t axis = configs->axis;
    int axisSize = input_shape[axis];
    int outside = 1;
    int inside = 1;

    for (int i = 0; i < 4; i++) {
        if (i < axis) {
            outside *= input_shape[i];
        } else if (i > axis) {
            inside *= input_shape[i];
        }
    }

    for (int oi = 0; oi < outside; ++oi) {
        float *srcOutSide = input_ptr + oi * axisSize * inside;
        float *dstOutSide = output_ptr + oi * inside;
        for (int ii = 0; ii < inside; ++ii) {
            float *srcInside = srcOutSide + ii;
            float *dstInside = dstOutSide + ii;
            float sum = 0;
            for (int a = 0; a < axisSize; ++a) {
                sum += srcInside[a * inside];
            }
            *dstInside = sum;
        }
    }

    AIDGET_TIMER_END(configs->identifier, "sum");

    AIDGET_DUMP_TENSOR_F32(configs->identifier, "sum", configs->output);
    return 0;
}
