/*
 * Copyright (c) 2023-2026 Midea.
 * SPDX-License-Identifier: Apache-2.0
 */

/* average_pool_2d_q_u: operator implementation. */

#include <math.h>
#include "aidget.h"

int aidget_average_pool_2d_q_u(aidget_average_pool_2d_q_config_t *configs) {
    AIDGET_TIMER_BEGIN();

    aidget_tensor_q_t *input_tensor = configs->input;
    aidget_tensor_q_t *output_tensor = configs->output;

    uint8_t *input_ptr = (uint8_t *)input_tensor->p_tensor;
    uint8_t *output_ptr = (uint8_t *)output_tensor->p_tensor;

    int filter_height = configs->filter_size.h;
    int filter_width = configs->filter_size.w;
    int stride_height = configs->stride_size.h;
    int stride_width = configs->stride_size.w;
    int padding_height = configs->padding_size.h;
    int padding_width = configs->padding_size.w;

    int batches = input_tensor->tensor_shape[0];
    int input_height = input_tensor->tensor_shape[1];
    int input_width = input_tensor->tensor_shape[2];
    int output_height = output_tensor->tensor_shape[1];
    int output_width = output_tensor->tensor_shape[2];
    int channel = output_tensor->tensor_shape[3];

    int32_t activation_min = 0;
    int32_t activation_max = 255;
    if (configs->activation == 1) { // ReLU
        activation_min = AIDGET_MAX(activation_min, output_tensor->zero_point);
    } else if (configs->activation == 2) { // ReLU_N1_TO_1
        activation_min =
            AIDGET_MAX(activation_min, (int32_t)roundf(-1.0f / output_tensor->scale) + output_tensor->zero_point);
        activation_max =
            AIDGET_MIN(activation_max, (int32_t)roundf(1.0f / output_tensor->scale) + output_tensor->zero_point);
    } else if (configs->activation == 3) { // ReLU6
        activation_min = AIDGET_MAX(activation_min, output_tensor->zero_point);
        activation_max =
            AIDGET_MIN(activation_max, (int32_t)roundf(6.0f / output_tensor->scale) + output_tensor->zero_point);
    } else if (configs->activation != 0) {
        AIDGET_LOGE("[%d]average_pool_2d_q activation[%d] to do\n", configs->identifier, configs->activation);
    }

    for (int batch = 0; batch < batches; ++batch) {
        for (int oh = 0; oh < output_height; ++oh) {
            for (int ow = 0; ow < output_width; ++ow) {
                const int input_row_origin = oh * stride_height - padding_height;
                const int input_col_origin = ow * stride_width - padding_width;
                const int filter_row_start = AIDGET_MAX(0, -input_row_origin);
                const int filter_col_start = AIDGET_MAX(0, -input_col_origin);
                const int filter_row_end = AIDGET_MIN(filter_height, input_height - input_row_origin);
                const int filter_col_end = AIDGET_MIN(filter_width, input_width - input_col_origin);

                for (int oc = 0; oc < channel; ++oc) {
                    int32_t sum = 0;
                    int filter_count = 0;
                    for (int m = filter_row_start; m < filter_row_end; ++m) {
                        for (int n = filter_col_start; n < filter_col_end; ++n) {
                            const int input_row = input_row_origin + m;
                            const int input_col = input_col_origin + n;
                            const int input_index =
                                ((batch * input_height + input_row) * input_width + input_col) * channel + oc;
                            sum += input_ptr[input_index];
                            ++filter_count;
                        }
                    }

                    if (filter_count == 0) {
                        AIDGET_LOGE("[%d]average_pool_2d_q has an empty filter window\n", configs->identifier);
                        return -1;
                    }

                    // Match TFLite's unsigned UINT8 reference rounding.
                    int32_t average = (sum + filter_count / 2) / filter_count;
                    average = AIDGET_MAX(average, activation_min);
                    average = AIDGET_MIN(average, activation_max);
                    const int output_index = ((batch * output_height + oh) * output_width + ow) * channel + oc;
                    output_ptr[output_index] = (uint8_t)average;
                }
            }
        }
    }

    AIDGET_DUMP_TENSOR_U8(configs->identifier, "average_pool_2d_q_u", configs->output);
    return 0;
}
