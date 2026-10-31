/*
 * Copyright (c) 2023-2026 Midea.
 * SPDX-License-Identifier: Apache-2.0
 */

/* concatenation_q: operator implementation. */

#include <string.h>
#include "aidget.h"

int aidget_concatenation_q(aidget_concatenation_q_config_t *configs) {
    AIDGET_TIMER_BEGIN();

    aidget_tensor_q_t *output_tensor = configs->output;
    int8_t *output = (int8_t *)output_tensor->p_tensor;
    int8_t axis = configs->axis;
    int8_t input_num = configs->input_num;

    int outer_size = 1;
    for (int i = 0; i < axis; ++i) {
        outer_size *= output_tensor->tensor_shape[i];
    }
    int base_inner_size = 1;
    for (int i = axis + 1; i < 4; ++i) {
        base_inner_size *= output_tensor->tensor_shape[i];
    }
    int inner_size[8];
    for (int i = 0; i < input_num; ++i) {
        inner_size[i] = configs->input[i]->tensor_shape[axis] * base_inner_size;
    }
    int8_t *output_ptr = output;
    for (int i = 0; i < outer_size; i++) {
        for (int j = 0; j < input_num; j++) {
            aidget_tensor_q_t *input_tensor = configs->input[j];
            int8_t *input_ptr = (int8_t *)input_tensor->p_tensor;
            int offset = inner_size[j] * i;

            /* If quant params match, raw copy is valid; otherwise requantize to output scale/zp. */
            if (input_tensor->scale == output_tensor->scale && input_tensor->zero_point == output_tensor->zero_point) {
                memcpy(output_ptr, &input_ptr[offset], inner_size[j] * sizeof(int8_t));
            } else {
                float in_scale = input_tensor->scale;
                float out_scale = output_tensor->scale;
                int in_zp = input_tensor->zero_point;
                int out_zp = output_tensor->zero_point;
                for (int k = 0; k < inner_size[j]; k++) {
                    int8_t q_in = input_ptr[offset + k];
                    float real = ((float)((int)q_in - in_zp)) * in_scale;
                    float q_out_f = real / out_scale + (float)out_zp;
                    output_ptr[k] = (int8_t)aidget_convert_float_to_int8(q_out_f);
                }
            }
            output_ptr += inner_size[j];
        }
    }

    AIDGET_TIMER_END_BW(
        configs->identifier, "concatenation_q", aidget_get_tensor_q_length(configs->output) * (int)sizeof(int8_t));
    AIDGET_DUMP_TENSOR_I8(configs->identifier, "concatenation_q", configs->output);
    return 0;
}
