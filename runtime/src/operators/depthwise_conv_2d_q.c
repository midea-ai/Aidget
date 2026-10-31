/*
 * Copyright (c) 2023-2026 Midea.
 * SPDX-License-Identifier: Apache-2.0
 */

/* depthwise_conv_2d_q: operator implementation. */

#include <math.h>
#include "aidget.h"
#include "aidget_cmsis_nn.h"
#include "aidget_esp_nn.h"

/* One shared epilogue for scalar and channel-blocked accumulation. */
static inline int8_t quantize_depthwise(
    int32_t acc, int oc, const aidget_depthwise_conv_2d_q_config_t *config, int32_t activation_min,
    int32_t activation_max) {
    const int index = config->per_tensor ? 0 : oc;
#ifdef USE_TENSORFLOW_ROUNDING
    acc = aidget_multiply_by_quantized_multiplier(acc, config->scale_factor[index], config->scale_shift[index]);
    acc += config->output->zero_point;
#else
    const float scale = config->bias_scale[index] / config->output->scale;
    acc = aidget_convert_float_to_int8(acc * scale + config->output->zero_point);
#endif
    return (int8_t)AIDGET_MAX(activation_min, AIDGET_MIN(activation_max, acc));
}

int aidget_depthwise_conv_2d_q(aidget_depthwise_conv_2d_q_config_t *configs) {
    AIDGET_TIMER_BEGIN();
#if AIDGET_ESP_NN && AIDGET_ESP_NN_NATIVE && defined(USE_TENSORFLOW_ROUNDING)
    int esp_status = aidget_esp_nn_depthwise_conv_2d_q(configs);
    if (esp_status == 0) {
        goto completed;
    }
#endif
#if AIDGET_CMSIS_NN
    int backend_status = aidget_cmsis_depthwise_conv_2d_q(configs);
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
    bool has_bias = configs->has_bias;
    int input_zero_point = input_tensor->zero_point;
    int output_zero_point = output_tensor->zero_point;
    float output_scale = output_tensor->scale;
    int depth_multiplier = configs->depth_multiplier;
    int filter_height = configs->filter_size.h;
    int filter_width = configs->filter_size.w;
    int stride_height = configs->stride_size.h;
    int stride_width = configs->stride_size.w;
    int dilation_height = configs->dilation_size.h;
    int dilation_width = configs->dilation_size.w;
    int padding_height = configs->padding_size.h;
    int padding_width = configs->padding_size.w;
    const int8_t activation = configs->activation;

    int *input_shape = input_tensor->tensor_shape;
    int *output_shape = output_tensor->tensor_shape;
    int batches = input_shape[0];
    int input_height = input_shape[1];
    int input_width = input_shape[2];
    int input_channel = input_shape[3];

#ifdef DYNAMIC_INPUT
    //shape adjustment for dynamic input
    output_shape[1] = (input_height - filter_height + 2 * padding_height) / stride_height + 1;
    output_shape[2] = (input_width - filter_width + 2 * padding_width) / stride_width + 1;
#endif
    int output_height = output_shape[1];
    int output_width = output_shape[2];
    int output_channel = output_shape[3];

    int8_t *weight_ptr;
    int32_t *bias_ptr;
    if (has_bias) {
        bias_ptr = (int32_t *)configs->p_weight;
        weight_ptr = (int8_t *)configs->p_weight + output_channel * sizeof(int32_t);
    } else {
        bias_ptr = NULL;
        weight_ptr = (int8_t *)configs->p_weight;
    }

    int32_t activation_min = -128, activation_max = 127;
    if (activation == 1 || activation == 3) {
        activation_min = AIDGET_MAX(-128, output_zero_point);
    }
    if (activation == 2) {
        activation_min = AIDGET_MAX(
            -128, (int32_t)roundf(AIDGET_MAX(-128.0f - output_zero_point, -1.0f / output_scale)) + output_zero_point);
        activation_max = AIDGET_MIN(
            127, (int32_t)roundf(AIDGET_MIN(127.0f - output_zero_point, 1.0f / output_scale)) + output_zero_point);
    } else if (activation == 3) {
        activation_max = AIDGET_MIN(
            127, (int32_t)roundf(AIDGET_MIN(127.0f - output_zero_point, 6.0f / output_scale)) + output_zero_point);
    }

    // Direct NHWC convolution; no workspace is needed.
    for (int batch = 0; batch < batches; ++batch) {
        int8_t *output_ptr_b = &output_ptr[aidget_offset(output_shape, batch, 0, 0, 0)];
        for (int oh = 0; oh < output_height; oh++) {
            int8_t *output_ptr_h = output_ptr_b + oh * output_width * output_channel;
            const int in_y_origin = oh * stride_height - padding_height;
            const int fh_begin = AIDGET_MAX(0, (-in_y_origin + dilation_height - 1) / dilation_height);
            const int fh_end =
                AIDGET_MIN(filter_height, (input_height - in_y_origin + dilation_height - 1) / dilation_height);
            for (int ow = 0; ow < output_width; ow++) {
                int8_t *output_ptr_w = output_ptr_h + ow * output_channel;
                const int in_x_origin = ow * stride_width - padding_width;
                const int fw_begin = AIDGET_MAX(0, (-in_x_origin + dilation_width - 1) / dilation_width);
                const int fw_end =
                    AIDGET_MIN(filter_width, (input_width - in_x_origin + dilation_width - 1) / dilation_width);
                int ic = 0;
#if AIDGET_OPT_SPEED
                /* NHWC multiplier-one channels are adjacent in both tensors.
                 * Share address generation across four independent dot products. */
                if (depth_multiplier == 1) {
                    for (; ic + 3 < input_channel; ic += 4) {
                        int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                        for (int fh = fh_begin; fh < fh_end; ++fh) {
                            const int iy = in_y_origin + dilation_height * fh;
                            for (int fw = fw_begin; fw < fw_end; ++fw) {
                                const int ix = in_x_origin + dilation_width * fw;
                                const int8_t *in =
                                    input_ptr + ((batch * input_height + iy) * input_width + ix) * input_channel + ic;
                                const int8_t *w = weight_ptr + (fh * filter_width + fw) * output_channel + ic;
                                a0 += (in[0] - input_zero_point) * w[0];
                                a1 += (in[1] - input_zero_point) * w[1];
                                a2 += (in[2] - input_zero_point) * w[2];
                                a3 += (in[3] - input_zero_point) * w[3];
                            }
                        }
                        if (bias_ptr) {
                            a0 += bias_ptr[ic];
                            a1 += bias_ptr[ic + 1];
                            a2 += bias_ptr[ic + 2];
                            a3 += bias_ptr[ic + 3];
                        }
                        output_ptr_w[ic] = quantize_depthwise(a0, ic, configs, activation_min, activation_max);
                        output_ptr_w[ic + 1] = quantize_depthwise(a1, ic + 1, configs, activation_min, activation_max);
                        output_ptr_w[ic + 2] = quantize_depthwise(a2, ic + 2, configs, activation_min, activation_max);
                        output_ptr_w[ic + 3] = quantize_depthwise(a3, ic + 3, configs, activation_min, activation_max);
                    }
                }
#endif
                for (; ic < input_channel; ic++) {
                    for (int m = 0; m < depth_multiplier; m++) {
                        const int oc = m + ic * depth_multiplier;
                        int8_t *output_ptr_c = output_ptr_w + oc;
                        int8_t *kernel_ptr_c = weight_ptr + oc;
                        int32_t acc = 0;
                        for (int fh = fh_begin; fh < fh_end; ++fh) {
                            const int in_y = in_y_origin + dilation_height * fh;
                            int8_t *kernel_data_h = kernel_ptr_c + fh * filter_width * output_channel;
                            for (int fw = fw_begin; fw < fw_end; ++fw) {
                                const int in_x = in_x_origin + dilation_width * fw;
                                int8_t *kernel_data_w = kernel_data_h + fw * output_channel;
                                int8_t input_value = input_ptr[aidget_offset(input_shape, batch, in_y, in_x, ic)];
                                int8_t kernel_value = kernel_data_w[0];
                                acc += (input_value - input_zero_point) * kernel_value;
                            }
                        }
                        int32_t bias_value = bias_ptr ? bias_ptr[oc] : 0;
                        acc += bias_value;

                        output_ptr_c[0] = quantize_depthwise(acc, oc, configs, activation_min, activation_max);
                    }
                }
            }
        }
    }

#if AIDGET_CMSIS_NN || (AIDGET_ESP_NN && AIDGET_ESP_NN_NATIVE && defined(USE_TENSORFLOW_ROUNDING))
completed:
#endif
    AIDGET_TIMER_END(configs->identifier, "depthwise_conv_2d");

    AIDGET_DUMP_TENSOR_I8(configs->identifier, "depthwise_conv_2d_q", configs->output);
    return 0;
}
