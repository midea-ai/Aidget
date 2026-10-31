/*
 * Copyright (c) 2023-2026 Midea.
 * SPDX-License-Identifier: Apache-2.0
 */

/* conv_2d_q_u: operator implementation. */

#include <math.h>
#include "aidget.h"

int aidget_conv_2d_q_u(aidget_conv_2d_q_config_t *configs) {
    AIDGET_TIMER_BEGIN();

    aidget_tensor_q_t *input_tensor = configs->input;
    aidget_tensor_q_t *output_tensor = configs->output;
    uint8_t *input_ptr = (uint8_t *)input_tensor->p_tensor;
    uint8_t *output_ptr = (uint8_t *)output_tensor->p_tensor;
    bool has_bias = configs->has_bias;

    const int *input_shape = input_tensor->tensor_shape;
    const int batches = input_shape[0];
    const int input_height = input_shape[1];
    const int input_width = input_shape[2];
    const int input_channel = input_shape[3];

    const int *output_shape = output_tensor->tensor_shape;
#ifdef DYNAMIC_INPUT //shape adjustment for dynamic input
    output_tensor->tensor_shape[1] = (input_height - filter_height + 2 * padding_height) / stride_height + 1;
    output_tensor->tensor_shape[2] = (input_width - filter_width + 2 * padding_width) / stride_width + 1;
#endif
    const int output_height = output_tensor->tensor_shape[1];
    const int output_width = output_tensor->tensor_shape[2];
    const int output_channel = output_tensor->tensor_shape[3];

    const int filter_height = configs->filter_size.h;
    const int filter_width = configs->filter_size.w;
    const int stride_height = configs->stride_size.h;
    const int stride_width = configs->stride_size.w;
    const int padding_height = configs->padding_size.h;
    const int padding_width = configs->padding_size.w;
    const int dilation_height = configs->dilation_size.h;
    const int dilation_width = configs->dilation_size.w;

    const int input_zero_point = input_tensor->zero_point;
    const int output_zero_point = output_tensor->zero_point;
    const int filter_zero_point = configs->filter_zero_point;
    const float output_scale = output_tensor->scale;
    const float *bias_scale = configs->bias_scale;
    const int *scale_shift = configs->scale_shift;
    const int *scale_factor = configs->scale_factor;
    const int8_t per_tensor = configs->per_tensor;
    int8_t activation_type = configs->activation;

    uint8_t *weight_ptr;
    int32_t *bias_ptr;
    if (has_bias) {
        bias_ptr = (int32_t *)configs->p_weight;
        weight_ptr = (uint8_t *)configs->p_weight + output_channel * sizeof(int32_t);
    } else {
        bias_ptr = NULL;
        weight_ptr = (uint8_t *)configs->p_weight;
    }
    uint8_t *col_buffer = (uint8_t *)configs->p_temp_buffer;
    bool reordering = configs->reordering;

    if (reordering == false) {
        // naive version
        // int32_t acc;
        float acc;
        float conv_temp;
        for (int oc = 0; oc < output_channel; oc++) {
            for (int oh = 0; oh < output_height; oh++) {
                for (int ow = 0; ow < output_width; ow++) {
                    acc = bias_ptr[oc];
                    for (int fh = 0; fh < filter_height; fh++) {
                        for (int fw = 0; fw < filter_width; fw++) {
                            int ih = stride_height * oh + fh * dilation_height - padding_height;
                            int iw = stride_width * ow + fw * dilation_width - padding_width;
                            if (ih >= 0 && iw >= 0 && ih < input_height && iw < input_width) {
                                for (int ic = 0; ic < input_channel; ic++) {
                                    int in_index = ih * input_width * input_channel + iw * input_channel + ic;
                                    int weight_index = oc * filter_height * filter_width * input_channel +
                                                       fh * filter_width * input_channel + fw * input_channel + ic;
                                    acc += (input_ptr[in_index] - input_zero_point) *
                                           (weight_ptr[weight_index] - filter_zero_point);
                                }
                            }
                        }
                    }
                    if (per_tensor == 0) {
                        conv_temp = aidget_multiply_by_quantized_multiplier(acc, scale_factor[oc], scale_shift[oc]);
                        conv_temp += output_zero_point;
                        // conv_temp = acc * bias_scale[oc] / output_scale + output_zero_point;
                    } else {
                        conv_temp = aidget_multiply_by_quantized_multiplier(acc, scale_factor[0], scale_shift[0]);
                        conv_temp += output_zero_point;
                        // conv_temp = acc * bias_scale[0] / output_scale + output_zero_point;
                    }

                    if (configs->activation == 0) { //NONE
                        // do nothing
                    } else if (configs->activation == 1) { //Relu
                        conv_temp = (conv_temp < output_zero_point) ? output_zero_point : conv_temp;
                    } else if (configs->activation == 3) { //Relu6
                        conv_temp = (conv_temp < output_zero_point) ? output_zero_point : conv_temp;
                        conv_temp = (conv_temp > output_zero_point + 6) ? output_zero_point + 6 : conv_temp;
                    } else {
                        AIDGET_LOGE("[%d]conv_2d_q activation[%d] to do\n", configs->identifier, configs->activation);
                    }
                    output_ptr[(oh * output_width + ow) * output_channel + oc] =
                        aidget_convert_float_to_uint8(conv_temp);
                }
            }
        }
    } else {
        /* Legacy eight-channel layout, evaluated without external kernels or workspace. */
        const int kernel = input_channel * filter_height * filter_width;
        int minimum = 0, maximum = 255;
        if (activation_type == 1 || activation_type == 3) {
            minimum = AIDGET_MAX(minimum, output_zero_point);
        }
        if (activation_type == 2) {
            minimum = AIDGET_MAX(minimum, (int)roundf(-1.f / output_scale) + output_zero_point);
            maximum = AIDGET_MIN(maximum, (int)roundf(1.f / output_scale) + output_zero_point);
        }
        if (activation_type == 3) {
            maximum = AIDGET_MIN(maximum, (int)roundf(6.f / output_scale) + output_zero_point);
        }
        for (int batch = 0; batch < batches; ++batch) {
            for (int oh = 0; oh < output_height; ++oh) {
                for (int ow = 0; ow < output_width; ++ow) {
                    for (int oc = 0; oc < output_channel; ++oc) {
                        const int block = oc / 8 * 8, lane = oc % 8;
                        const unsigned char *params = (const unsigned char *)configs->p_weight + block * (kernel + 8);
                        const int32_t *bias = (const int32_t *)params;
                        const uint8_t *weights = (const uint8_t *)(params + 8 * sizeof(int32_t));
                        const float *scales = (const float *)(params + 8 * sizeof(int32_t) + 8 * kernel);
                        int32_t sum = bias[lane];
                        for (int fh = 0; fh < filter_height; ++fh) {
                            const int ih = oh * stride_height - padding_height + fh * dilation_height;
                            for (int fw = 0; fw < filter_width; ++fw) {
                                const int iw = ow * stride_width - padding_width + fw * dilation_width;
                                for (int ic = 0; ic < input_channel; ++ic) {
                                    const int k = (fh * filter_width + fw) * input_channel + ic;
                                    const int tile = k / 8 * 8;
                                    const int index = tile * 8 + lane * AIDGET_MIN(8, kernel - tile) + k % 8;
                                    const int value =
                                        ((unsigned)ih < (unsigned)input_height && (unsigned)iw < (unsigned)input_width)
                                            ? input_ptr
                                                  [((batch * input_height + ih) * input_width + iw) * input_channel +
                                                   ic]
                                            : input_zero_point;
                                    /* Packed bias already subtracts input_zero_point * sum(weights). */
                                    sum += value * weights[index] - filter_zero_point * (value - input_zero_point);
                                }
                            }
                        }
                        const float scaled = sum * scales[lane] + output_zero_point;
                        const int result = (int)roundf(AIDGET_MINMAX(scaled, minimum, maximum));
                        output_ptr[((batch * output_height + oh) * output_width + ow) * output_channel + oc] =
                            (uint8_t)result;
                    }
                }
            }
        }
    }

    AIDGET_TIMER_END(configs->identifier, "conv_2d_q_u");

    AIDGET_DUMP_TENSOR_U8(configs->identifier, "conv_2d_q_u", configs->output);
    return 0;
}
