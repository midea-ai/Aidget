/*
 * Copyright (c) 2023-2026 Midea.
 * SPDX-License-Identifier: Apache-2.0
 */

/* average_pool_2d_q: operator implementation. */

#include <math.h>
#include "aidget.h"
#include "aidget_cmsis_nn.h"
#if AIDGET_ESP_NN
#include "esp_nn.h"
#endif

int aidget_average_pool_2d_q(aidget_average_pool_2d_q_config_t *configs) {
    AIDGET_TIMER_BEGIN();
#if AIDGET_CMSIS_NN
    int backend_status = aidget_cmsis_average_pool_2d_q(configs);
    if (backend_status < 0) {
        return backend_status;
    }
    if (backend_status == 0) {
        goto completed;
    }
#endif

    aidget_tensor_q_t *input_tensor = configs->input;
    aidget_tensor_q_t *output_tensor = configs->output;

    int8_t *input_ptr = (int8_t *)input_tensor->p_tensor;
    int8_t *output_ptr = (int8_t *)output_tensor->p_tensor;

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

    int32_t activation_min = -128;
    int32_t activation_max = 127;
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

#if AIDGET_ESP_NN
    if (configs->activation >= 0 && configs->activation <= 3 && input_tensor->scale == output_tensor->scale &&
        input_tensor->zero_point == output_tensor->zero_point && input_height > 0 && input_height <= 65535 &&
        input_width > 0 && input_width <= 65535 && output_height > 0 && output_height <= 65535 && output_width > 0 &&
        output_width <= 65535 && channel > 0 && channel <= 65535 && filter_height > padding_height &&
        filter_width > padding_width && (output_height - 1) * stride_height - padding_height < input_height &&
        (output_width - 1) * stride_width - padding_width < input_width) {
        for (int batch = 0; batch < batches; ++batch) {
            esp_nn_avg_pool_s8(
                input_ptr + batch * input_height * input_width * channel, input_width, input_height,
                output_ptr + batch * output_height * output_width * channel, output_width, output_height, stride_width,
                stride_height, filter_width, filter_height, padding_width, padding_height, activation_min,
                activation_max, channel);
        }
        goto completed;
    }
#endif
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

                    // Match TFLite's signed INT8 reference rounding.
                    int32_t average =
                        sum > 0 ? (sum + filter_count / 2) / filter_count : (sum - filter_count / 2) / filter_count;
                    average = AIDGET_MAX(average, activation_min);
                    average = AIDGET_MIN(average, activation_max);
                    const int output_index = ((batch * output_height + oh) * output_width + ow) * channel + oc;
                    output_ptr[output_index] = (int8_t)average;
                }
            }
        }
    }

#if AIDGET_CMSIS_NN || AIDGET_ESP_NN
completed:
#endif
    AIDGET_DUMP_TENSOR_I8(configs->identifier, "average_pool_2d_q", configs->output);
    return 0;
}
