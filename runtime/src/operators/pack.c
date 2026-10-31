/*
 * Copyright (c) 2023-2026 Midea.
 * SPDX-License-Identifier: Apache-2.0
 */

/* pack: operator implementation. */

#include <string.h>
#include "aidget.h"

int aidget_pack(aidget_pack_config_t *configs) {
    AIDGET_TIMER_BEGIN();

    aidget_tensor_t *input_0_tensor = configs->input[0];
    aidget_tensor_t *output_tensor = configs->output;
    float *output_ptr = (float *)output_tensor->p_tensor;
    int values_cnt = configs->values_cnt;
    int8_t axis = configs->axis;
    const int *dims = input_0_tensor->tensor_shape;

    int input_0_length = aidget_get_tensor_length(input_0_tensor);

    if (values_cnt == 1) {
        memcpy(output_ptr, input_0_tensor->p_tensor, (size_t)input_0_length * sizeof(float));
        AIDGET_TIMER_END(configs->identifier, "pack");
        return 0;
    }

    /* outer_dim = product of dims before axis; inner_dim = product of dims from axis to end */
    int inner_dim = 1;
    for (int d = axis; d < 4; d++) {
        inner_dim *= dims[d];
    }
    int outer_dim = 1;
    for (int d = 0; d < axis; d++) {
        outer_dim *= dims[d];
    }

    for (int i = 0; i < values_cnt; i++) {
        float *input_ptr = (float *)configs->input[i]->p_tensor;
        for (int b = 0; b < outer_dim; b++) {
            float *dst = output_ptr + (size_t)b * values_cnt * inner_dim + (size_t)i * inner_dim;
            const float *src = input_ptr + (size_t)b * inner_dim;
            memcpy(dst, src, (size_t)inner_dim * sizeof(float));
        }
    }

    AIDGET_TIMER_END(configs->identifier, "pack");

    AIDGET_DUMP_TENSOR_F32(configs->identifier, "pack", configs->output);
    return 0;
}
