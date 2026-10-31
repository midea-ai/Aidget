/*
 * Copyright (c) 2023-2026 Midea.
 * SPDX-License-Identifier: Apache-2.0
 */

/* gather: operator implementation. */

#include <string.h>
#include "aidget.h"

int aidget_gather(aidget_gather_config_t *configs) {
    AIDGET_TIMER_BEGIN();

    aidget_tensor_t *input_tensor = configs->input;
    aidget_tensor_t *output_tensor = configs->output;
    aidget_tensor_t *positions_tensor = configs->positions;
    float *input_ptr = (float *)input_tensor->p_tensor;
    float *output_ptr = (float *)output_tensor->p_tensor;
    const int *positions = positions_tensor->p_tensor;
    int axis = configs->axis;
    const int *shape = input_tensor->tensor_shape;
    int outer = 1, inner = 1;
    int count = aidget_get_tensor_length(positions_tensor);
    for (int i = 0; i < axis; ++i) {
        outer *= shape[i];
    }
    for (int i = axis + 1; i < 4; ++i) {
        inner *= shape[i];
    }
    for (int batch = 0; batch < outer; ++batch) {
        for (int i = 0; i < count; ++i) {
            int index = positions[i];
            if (index < 0 || index >= shape[axis]) {
                return -1;
            }
            memcpy(output_ptr, input_ptr + (batch * shape[axis] + index) * inner, (size_t)inner * sizeof(float));
            output_ptr += inner;
        }
    }

    AIDGET_TIMER_END(configs->identifier, "gather");

    AIDGET_DUMP_TENSOR_F32(configs->identifier, "gather", configs->output);
    return 0;
}
