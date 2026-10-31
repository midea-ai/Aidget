/*
 * Copyright (c) 2023-2026 Midea.
 * SPDX-License-Identifier: Apache-2.0
 */

/* depthwise_conv_2d: operator implementation. */

#include "aidget.h"

static inline float depthwise_output(float sum, const float *bias, int channel, int activation) {
    sum += bias ? bias[channel] : 0.f;
    if (activation == 1 || activation == 3) {
        if (sum < 0.f) {
            sum = 0.f;
        }
        if (activation == 3 && sum > 6.f) {
            sum = 6.f;
        }
    }
    return sum;
}

int aidget_depthwise_conv_2d(aidget_depthwise_conv_2d_config_t *configs) {
    AIDGET_TIMER_BEGIN();

    aidget_tensor_t *input_tensor = configs->input;
    aidget_tensor_t *output_tensor = configs->output;

    float *input_ptr = (float *)input_tensor->p_tensor;
    float *output_ptr = (float *)output_tensor->p_tensor;
    bool has_bias = configs->has_bias;
    const int activation = configs->activation;

    int input_height = input_tensor->tensor_shape[1];
    int input_width = input_tensor->tensor_shape[2];
    int input_channel = input_tensor->tensor_shape[3];
    int depth_multiplier = configs->depth_multiplier;

    int filter_height = configs->filter_size.h;
    int filter_width = configs->filter_size.w;
    int stride_height = configs->stride_size.h;
    int stride_width = configs->stride_size.w;
    int dilation_height = configs->dilation_size.h;
    int dilation_width = configs->dilation_size.w;
    int padding_height = configs->padding_size.h;
    int padding_width = configs->padding_size.w;

#ifdef DYNAMIC_INPUT
    //shape adjustment for dynamic input
    output_tensor->tensor_shape[2] = (input_width - filter_width + 2 * padding_width) / stride_width + 1;
#endif
    int output_batch = output_tensor->tensor_shape[0];
    int output_height = output_tensor->tensor_shape[1];
    int output_width = output_tensor->tensor_shape[2];
    int output_channel = output_tensor->tensor_shape[3];

    float *weight_ptr;
    float *bias_ptr;
    if (has_bias) {
        bias_ptr = (float *)configs->p_weight;
        weight_ptr = (float *)configs->p_weight + output_channel;
    } else {
        bias_ptr = NULL;
        weight_ptr = (float *)configs->p_weight;
    }

    if (activation != 0 && activation != 1 && activation != 3) {
        AIDGET_LOGE("depthwise conv_2d activation to do\n");
    }

    /* Batch strides are independent of the channel blocking below. */
    for (int batch = 0; batch < output_batch; ++batch) {
        const float *batch_input = input_ptr + batch * input_height * input_width * input_channel;
        float *batch_output = output_ptr + batch * output_height * output_width * output_channel;
        for (int oh = 0; oh < output_height; ++oh) {
            const int origin_y = oh * stride_height - padding_height;
            const int ky_begin =
                AIDGET_MAX(0, dilation_height == 1 ? -origin_y : (-origin_y + dilation_height - 1) / dilation_height);
            const int ky_end = AIDGET_MIN(
                filter_height, dilation_height == 1
                                   ? input_height - origin_y
                                   : (input_height - origin_y + dilation_height - 1) / dilation_height);
            for (int ow = 0; ow < output_width; ++ow) {
                const int origin_x = ow * stride_width - padding_width;
                const int kx_begin =
                    AIDGET_MAX(0, dilation_width == 1 ? -origin_x : (-origin_x + dilation_width - 1) / dilation_width);
                const int kx_end = AIDGET_MIN(
                    filter_width, dilation_width == 1 ? input_width - origin_x
                                                      : (input_width - origin_x + dilation_width - 1) / dilation_width);
                float *out = batch_output + (oh * output_width + ow) * output_channel;
                int oc = 0;
#if AIDGET_OPT_SPEED
                /* NHWC channels are contiguous. Share bounds/address work across
                 * eight independent sums, preserving each sum's ky/kx order.
                 * No packing, workspace, parameter or alignment requirement. */
                if (depth_multiplier == 1) {
                    for (; oc + 7 < output_channel; oc += 8) {
                        float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
                        float s4 = 0.f, s5 = 0.f, s6 = 0.f, s7 = 0.f;
                        for (int ky = ky_begin; ky < ky_end; ++ky) {
                            const int iy = origin_y + ky * dilation_height;
                            for (int kx = kx_begin; kx < kx_end; ++kx) {
                                const int ix = origin_x + kx * dilation_width;
                                const float *x = batch_input + (iy * input_width + ix) * input_channel + oc;
                                const float *w = weight_ptr + (ky * filter_width + kx) * output_channel + oc;
                                s0 += x[0] * w[0];
                                s1 += x[1] * w[1];
                                s2 += x[2] * w[2];
                                s3 += x[3] * w[3];
                                s4 += x[4] * w[4];
                                s5 += x[5] * w[5];
                                s6 += x[6] * w[6];
                                s7 += x[7] * w[7];
                            }
                        }
                        out[oc] = depthwise_output(s0, bias_ptr, oc, activation);
                        out[oc + 1] = depthwise_output(s1, bias_ptr, oc + 1, activation);
                        out[oc + 2] = depthwise_output(s2, bias_ptr, oc + 2, activation);
                        out[oc + 3] = depthwise_output(s3, bias_ptr, oc + 3, activation);
                        out[oc + 4] = depthwise_output(s4, bias_ptr, oc + 4, activation);
                        out[oc + 5] = depthwise_output(s5, bias_ptr, oc + 5, activation);
                        out[oc + 6] = depthwise_output(s6, bias_ptr, oc + 6, activation);
                        out[oc + 7] = depthwise_output(s7, bias_ptr, oc + 7, activation);
                    }
                }
#endif
                for (; oc < output_channel; ++oc) {
                    const int input_c = oc / depth_multiplier;
                    float total = 0.f;
                    for (int ky = ky_begin; ky < ky_end; ++ky) {
                        const int iy = origin_y + ky * dilation_height;
                        for (int kx = kx_begin; kx < kx_end; ++kx) {
                            const int ix = origin_x + kx * dilation_width;
                            total += batch_input[(iy * input_width + ix) * input_channel + input_c] *
                                     weight_ptr[(ky * filter_width + kx) * output_channel + oc];
                        }
                    }
                    out[oc] = depthwise_output(total, bias_ptr, oc, activation);
                }
            }
        }
    }

    AIDGET_TIMER_END(configs->identifier, "depthwise conv_2d");

    AIDGET_DUMP_TENSOR_F32(configs->identifier, "depthwise_conv_2d", configs->output);
    return 0;
}
