/*
 * Copyright (c) 2023-2026 Midea.
 * SPDX-License-Identifier: Apache-2.0
 */

/* max_pool_2d: operator implementation. */

#include <float.h>
#include "aidget.h"

int aidget_max_pool_2d(aidget_max_pool_2d_config_t *configs) {
    AIDGET_TIMER_BEGIN();
    if (configs->activation < 0 || configs->activation > 3) {
        return -1;
    }

    aidget_tensor_t *input_tensor = configs->input;
    aidget_tensor_t *output_tensor = configs->output;
    float *input_ptr = (float *)input_tensor->p_tensor;
    float *output_ptr = (float *)output_tensor->p_tensor;
    const int input_length = aidget_get_tensor_length(input_tensor);
    const int output_length = aidget_get_tensor_length(output_tensor);

    const int *input_shape = input_tensor->tensor_shape;
    const int batches = input_shape[0];
    const int input_height = input_shape[1];
    const int input_width = input_shape[2];
    const int channel = input_shape[3];

    const int *output_shape = output_tensor->tensor_shape;
    const int output_height = output_shape[1];
    const int output_width = output_shape[2];

    const int filter_height = configs->filter_size.h;
    const int filter_width = configs->filter_size.w;
    const int stride_height = configs->stride_size.h;
    const int stride_width = configs->stride_size.w;
    const int padding_height = configs->padding_size.h;
    const int padding_width = configs->padding_size.w;

    for (int batch = 0; batch < batches; batch++) {
        for (int c = 0; c < channel; c++) {
            for (int oh = 0; oh < output_height; oh++) {
                for (int ow = 0; ow < output_width; ow++) {
                    const int in_h_start = oh * stride_height - padding_height;
                    const int filter_h_start = (0 > -in_h_start) ? 0 : -in_h_start;
                    const int filter_h_end =
                        (filter_height < input_height - in_h_start) ? filter_height : input_height - in_h_start;

                    const int in_w_start = ow * stride_width - padding_width;
                    const int filter_w_start = (0 > -in_w_start) ? 0 : -in_w_start;
                    const int filter_w_end =
                        (filter_width < input_width - in_w_start) ? filter_width : input_width - in_w_start;

                    float max_val = -FLT_MAX;
                    for (int fh = filter_h_start; fh < filter_h_end; fh++) {
                        const int h_index = in_h_start + fh;
                        for (int fw = filter_w_start; fw < filter_w_end; fw++) {
                            const int w_index = in_w_start + fw;
                            max_val =
                                AIDGET_MAX(max_val, input_ptr[aidget_offset(input_shape, batch, h_index, w_index, c)]);
                        }
                    }
                    output_ptr[aidget_offset(output_shape, batch, oh, ow, c)] = max_val;
                }
            }
        }
    }

    if (configs->activation != 0) {
        const float lower = configs->activation == 2 ? -1.f : 0.f;
        const float upper = configs->activation == 2 ? 1.f : 6.f;
        for (int i = 0; i < output_length; ++i) {
            if (output_ptr[i] < lower) {
                output_ptr[i] = lower;
            }
            if (configs->activation != 1 && output_ptr[i] > upper) {
                output_ptr[i] = upper;
            }
        }
    }

    AIDGET_TIMER_END(configs->identifier, "max_pool_2d");

    AIDGET_DUMP_TENSOR_F32(configs->identifier, "max_pool_2d", configs->output);
    return 0;
}
