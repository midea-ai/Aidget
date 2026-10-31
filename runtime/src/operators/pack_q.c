/*
 * Copyright (c) 2023-2026 Midea.
 * SPDX-License-Identifier: Apache-2.0
 */

/* pack_q: operator implementation. */

/**
 * @brief  int8 pack layer function
 * @param  *configs: Pointer to configs
 * @return The function returns 0 on successful execution.
 */
#include <string.h>
#include "aidget.h"

int aidget_pack_q(aidget_pack_q_config_t *configs) {
    AIDGET_TIMER_BEGIN();
    int8_t *input_0_data = (int8_t *)configs->input[0]->p_tensor;
    int8_t *input_1_data;
    int8_t *output_data = (int8_t *)configs->output->p_tensor;
    int values_cnt = configs->values_cnt;
    int8_t axis = configs->axis;
    if (values_cnt > 1) {
        input_1_data = (int8_t *)configs->input[1]->p_tensor;
    }

    int input_0_length = aidget_get_tensor_q_length(configs->input[0]);
    if (values_cnt == 1) {
        memcpy(output_data, input_0_data, input_0_length * sizeof(int8_t));
    } else {
        if (axis == 2 || axis == 4) {
            for (int i = 0; i < input_0_length; i++) {
                output_data[i * 2 + 0] = input_0_data[i];
                output_data[i * 2 + 1] = input_1_data[i];
            }
        } else if (axis == 3) {
            int outsideSize = 1;
            for (int i = 0; i < axis; ++i) {
                outsideSize *= configs->input[0]->tensor_shape[i];
            }
            int input_0_inside_size = configs->input[0]->tensor_shape[3];
            int input_1_inside_size = configs->input[1]->tensor_shape[3];
            for (int i = 0; i < outsideSize; i++) {
                memcpy(
                    &output_data[i * (input_0_inside_size + input_1_inside_size) + 0],
                    &input_0_data[i * input_0_inside_size], input_0_inside_size * sizeof(int8_t));
                memcpy(
                    &output_data[i * (input_0_inside_size + input_1_inside_size) + input_0_inside_size],
                    &input_1_data[i * input_1_inside_size], input_1_inside_size * sizeof(int8_t));
            }
        } else {
            AIDGET_LOGI("[%d]pack q to do[%d]\n", configs->identifier, axis);
        }
    }

    AIDGET_TIMER_END_BW(
        configs->identifier, "pack_q", aidget_get_tensor_q_length(configs->output) * (int)sizeof(int8_t));
    AIDGET_DUMP_TENSOR_I8(configs->identifier, "pack_q", configs->output);
    return 0;
}
