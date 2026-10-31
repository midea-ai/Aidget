/*
 * Copyright (c) 2023-2026 Midea.
 * SPDX-License-Identifier: Apache-2.0
 */

/* pad: operator implementation. */

/**
 * @brief  pad layer function
 * @param  *configs: Pointer to configs
 * @return The function returns 0
 */
#include <string.h>
#include "aidget.h"

int aidget_pad(aidget_pad_config_t *configs) {
    AIDGET_TIMER_BEGIN();

#ifdef DYNAMIC_INPUT
    //shape adjustment for dynamic input
    configs->output->tensor_shape[2] = configs->input->tensor_shape[2] + configs->paddings[4] + configs->paddings[5];
#endif

    aidget_tensor_t *input_tensor = configs->input;
    aidget_tensor_t *output_tensor = configs->output;
    float *input = (float *)input_tensor->p_tensor;
    float *output = (float *)output_tensor->p_tensor;
    int8_t *paddings = configs->paddings;
    int dims[4];
    int oStride[4];
    int iStride[4];
    int pad[4];
    for (int i = 0; i < 4; ++i) {
        pad[i] = 0;
        dims[i] = 1;
        oStride[i] = 0;
        iStride[i] = 0;
    }

    oStride[0] = output_tensor->tensor_shape[1] * output_tensor->tensor_shape[2] * output_tensor->tensor_shape[3];
    oStride[1] = output_tensor->tensor_shape[2] * output_tensor->tensor_shape[3];
    oStride[2] = output_tensor->tensor_shape[3];
    oStride[3] = 1;
    iStride[0] = input_tensor->tensor_shape[1] * input_tensor->tensor_shape[2] * input_tensor->tensor_shape[3];
    iStride[1] = input_tensor->tensor_shape[2] * input_tensor->tensor_shape[3];
    iStride[2] = input_tensor->tensor_shape[3];
    iStride[3] = 1;
    for (int i = 0; i < 4; ++i) {
        pad[i] = paddings[2 * i];
        dims[i] = input_tensor->tensor_shape[i];
    }

#define PTR(x, y, i)                                                                                                   \
    float *o##x = o##y + (x + pad[i]) * oStride[i];                                                                    \
    float *s##x = s##y + x * iStride[i];

    memset(output, 0, aidget_get_tensor_length(output_tensor) * sizeof(float));

    for (int w = 0; w < dims[0]; ++w) {
        float *ow = output + (w + pad[0]) * oStride[0];
        float *sw = input + w * iStride[0];
        for (int v = 0; v < dims[1]; ++v) {
            PTR(v, w, 1);
            for (int u = 0; u < dims[2]; ++u) {
                PTR(u, v, 2);
                memcpy(ou + pad[3] * oStride[3], su, iStride[2] * sizeof(float));
            }
        }
    }

    AIDGET_TIMER_END_BW(configs->identifier, "pad", aidget_get_tensor_length(configs->output) * (int)sizeof(float));
    AIDGET_DUMP_TENSOR_F32(configs->identifier, "pad", configs->output);
    return 0;
}
