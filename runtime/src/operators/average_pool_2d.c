/*
 * Copyright (c) 2023-2026 Midea.
 * SPDX-License-Identifier: Apache-2.0
 */

/* average_pool_2d: operator implementation. */

#include "aidget.h"

int aidget_average_pool_2d(aidget_average_pool_2d_config_t *configs) {
    AIDGET_TIMER_BEGIN();

    aidget_tensor_t *input_tensor = configs->input;
    aidget_tensor_t *output_tensor = configs->output;

    float *input_ptr = (float *)input_tensor->p_tensor;
    float *output_ptr = (float *)output_tensor->p_tensor;

    int filter_height = configs->filter_size.h;
    int filter_width = configs->filter_size.w;
    int filter_size = filter_height * filter_width;
    int stride_height = configs->stride_size.h;
    int stride_width = configs->stride_size.w;
    int padding_height = configs->padding_size.h;
    int padding_width = configs->padding_size.w;

    const int batches = input_tensor->tensor_shape[0];
    const int input_height = input_tensor->tensor_shape[1];
    const int input_width = input_tensor->tensor_shape[2];
    const int output_height = output_tensor->tensor_shape[1];
    const int output_width = output_tensor->tensor_shape[2];
    const int channel = output_tensor->tensor_shape[3];

    if (configs->activation < 0 || configs->activation > 3) {
        return -1;
    }
    for (int batch = 0; batch < batches; ++batch) {
        const float *input = input_ptr + batch * input_height * input_width * channel;
        float *output = output_ptr + batch * output_height * output_width * channel;
        /* Keep the original full-window loop for VALID pooling. */
        if (padding_height == 0 && padding_width == 0 &&
            (output_height - 1) * stride_height + filter_height <= input_height &&
            (output_width - 1) * stride_width + filter_width <= input_width) {
            for (int oc = 0; oc < channel; ++oc) {
                for (int oh = 0; oh < output_height; ++oh) {
                    for (int ow = 0; ow < output_width; ++ow) {
                        float sum = 0.f;
                        for (int m = 0; m < filter_height; ++m) {
                            for (int n = 0; n < filter_width; ++n) {
                                sum += input
                                    [((oh * stride_height + m) * input_width + ow * stride_width + n) * channel + oc];
                            }
                        }
                        output[(oh * output_width + ow) * channel + oc] = sum / filter_size;
                    }
                }
            }
        } else {
            /* TFLite SAME padding excludes padded elements from the divisor. */
            for (int oh = 0; oh < output_height; ++oh) {
                const int row = oh * stride_height - padding_height;
                const int row_begin = AIDGET_MAX(0, -row);
                const int row_end = AIDGET_MIN(filter_height, input_height - row);
                for (int ow = 0; ow < output_width; ++ow) {
                    const int col = ow * stride_width - padding_width;
                    const int col_begin = AIDGET_MAX(0, -col);
                    const int col_end = AIDGET_MIN(filter_width, input_width - col);
                    const int count = (row_end - row_begin) * (col_end - col_begin);
                    if (row_end <= row_begin || col_end <= col_begin) {
                        return -1;
                    }
                    for (int oc = 0; oc < channel; ++oc) {
                        float sum = 0.f;
                        for (int m = row_begin; m < row_end; ++m) {
                            for (int n = col_begin; n < col_end; ++n) {
                                sum += input[((row + m) * input_width + col + n) * channel + oc];
                            }
                        }
                        output[(oh * output_width + ow) * channel + oc] = sum / count;
                    }
                }
            }
        }
    }
    if (configs->activation != 0) {
        const float lower = configs->activation == 2 ? -1.f : 0.f;
        const float upper = configs->activation == 2 ? 1.f : 6.f;
        const int length = batches * output_height * output_width * channel;
        for (int i = 0; i < length; ++i) {
            if (output_ptr[i] < lower) {
                output_ptr[i] = lower;
            }
            if (configs->activation != 1 && output_ptr[i] > upper) {
                output_ptr[i] = upper;
            }
        }
    }
    AIDGET_TIMER_END(configs->identifier, "average_pool_2d");

    AIDGET_DUMP_TENSOR_F32(configs->identifier, "average_pool_2d", configs->output);
    return 0;
}
