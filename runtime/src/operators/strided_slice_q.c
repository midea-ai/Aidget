/*
 * Copyright (c) 2023-2026 Midea.
 * SPDX-License-Identifier: Apache-2.0
 */

/* strided_slice_q: operator implementation. */

/**
 * @brief  int8 strided_slice layer function
 * @param  *configs: Pointer to configs
 * @return The function returns 0 on successful execution.
 */
#include <string.h>
#include "aidget.h"

int aidget_strided_slice_q(aidget_strided_slice_q_config_t *configs) {
    AIDGET_TIMER_BEGIN();
    aidget_tensor_q_t *input_tensor = configs->input;
    aidget_tensor_q_t *output_tensor = configs->output;

    int8_t *input_data = (int8_t *)input_tensor->p_tensor;
    int8_t *output_data = (int8_t *)output_tensor->p_tensor;
    const int *shape = input_tensor->tensor_shape;
    int count[4];
    int offset_stride[4];
    int input_stride = 1;
    int base = 0;
    for (int d = 3; d >= 0; --d) {
        int step = configs->strides[d];
        if (step == 0) {
            return -1;
        }
        int distance = step > 0 ? configs->end[d] - configs->begin[d] : configs->begin[d] - configs->end[d];
        int magnitude = step > 0 ? step : -step;
        count[d] = distance > 0 ? (distance + magnitude - 1) / magnitude : 0;
        offset_stride[d] = step * input_stride;
        base += configs->begin[d] * input_stride;
        input_stride *= shape[d];
    }
    for (int a = 0; a < count[0]; ++a) {
        for (int b = 0; b < count[1]; ++b) {
            for (int c = 0; c < count[2]; ++c) {
                const int8_t *src =
                    input_data + base + a * offset_stride[0] + b * offset_stride[1] + c * offset_stride[2];
                if (offset_stride[3] == 1) {
                    memcpy(output_data, src, (size_t)count[3] * sizeof(int8_t));
                    output_data += count[3];
                } else {
                    for (int d = 0; d < count[3]; ++d) {
                        *output_data++ = src[d * offset_stride[3]];
                    }
                }
            }
        }
    }

    AIDGET_TIMER_END_BW(
        configs->identifier, "strided_slice_q", aidget_get_tensor_q_length(configs->output) * (int)sizeof(int8_t));
    AIDGET_DUMP_TENSOR_I8(configs->identifier, "strided_slice_q", configs->output);
    return 0;
}
