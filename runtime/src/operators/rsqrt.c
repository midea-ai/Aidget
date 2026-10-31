/*
 * Copyright (c) 2023-2026 Midea.
 * SPDX-License-Identifier: Apache-2.0
 */

/* rsqrt: operator implementation. */

/**
 * @brief  rsqrt layer function
 * @param  *configs         pointer to configs
 * @return The function returns 0
 */
#include <math.h>
#include "aidget.h"

int aidget_rsqrt(aidget_rsqrt_config_t *configs) {
    AIDGET_TIMER_BEGIN();

#ifdef DYNAMIC_INPUT
    configs->output->tensor_shape[2] = configs->input->tensor_shape[2];
#endif
    aidget_tensor_t *input_tensor = configs->input;
    aidget_tensor_t *output_tensor = configs->output;

    float *input_ptr = (float *)input_tensor->p_tensor;
    float *output_ptr = (float *)output_tensor->p_tensor;
    int input_length = aidget_get_tensor_length(input_tensor);

    for (int i = 0; i < input_length; i++) {
        output_ptr[i] = 1.0 / sqrtf(input_ptr[i]);
    }

    AIDGET_TIMER_END(configs->identifier, "rsqrt");

    AIDGET_DUMP_TENSOR_F32(configs->identifier, "rsqrt", configs->output);
    return 0;
}
