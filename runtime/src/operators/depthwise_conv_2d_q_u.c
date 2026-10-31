/*
 * Copyright (c) 2023-2026 Midea.
 * SPDX-License-Identifier: Apache-2.0
 */

/* depthwise_conv_2d_q_u: operator implementation. */

#include "aidget.h"

int aidget_depthwise_conv_2d_q_u(aidget_depthwise_conv_2d_q_config_t *configs) {
    AIDGET_TIMER_BEGIN();

    aidget_tensor_q_t *input_tensor = configs->input;
    aidget_tensor_q_t *output_tensor = configs->output;
    uint8_t *input_ptr = (uint8_t *)input_tensor->p_tensor;
    uint8_t *output_ptr = (uint8_t *)output_tensor->p_tensor;
    bool has_bias = configs->has_bias;
    int input_zero_point = input_tensor->zero_point;
    int output_zero_point = output_tensor->zero_point;
    const int filter_zero_point = configs->filter_zero_point;
    const float *bias_scale = configs->bias_scale;
    const int32_t *scale_factor = configs->scale_factor;
    const int32_t *scale_shift = configs->scale_shift;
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
    const int8_t per_tensor = configs->per_tensor;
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

    uint8_t *weight_ptr;
    int32_t *bias_ptr;
    if (has_bias) {
        bias_ptr = (int32_t *)configs->p_weight;
        weight_ptr = (uint8_t *)configs->p_weight + output_channel * sizeof(int32_t);
    } else {
        bias_ptr = NULL;
        weight_ptr = (uint8_t *)configs->p_weight;
    }

    // naive version
    for (int batch = 0; batch < batches; ++batch) {
        uint8_t *output_ptr_b = &output_ptr[aidget_offset(output_shape, batch, 0, 0, 0)];
        for (int oh = 0; oh < output_height; oh++) {
            uint8_t *output_ptr_h = output_ptr_b + oh * output_width * output_channel;
            for (int ow = 0; ow < output_width; ow++) {
                uint8_t *output_ptr_w = output_ptr_h + ow * output_channel;
                for (int ic = 0; ic < input_channel; ic++) {
                    for (int m = 0; m < depth_multiplier; m++) {
                        const int oc = m + ic * depth_multiplier;
                        uint8_t *output_ptr_c = output_ptr_w + oc;
                        uint8_t *kernel_ptr_c = weight_ptr + oc;
                        const int in_x_origin = (ow * stride_width) - padding_width;
                        const int in_y_origin = (oh * stride_height) - padding_height;
                        int32_t acc = 0;
                        for (int fh = 0; fh < filter_height; ++fh) {
                            const int in_y = in_y_origin + dilation_height * fh;
                            uint8_t *kernel_data_h = kernel_ptr_c + fh * filter_width * output_channel;
                            for (int fw = 0; fw < filter_width; ++fw) {
                                const int in_x = in_x_origin + dilation_width * fw;
                                uint8_t *kernel_data_w = kernel_data_h + fw * output_channel;
                                if ((in_x >= 0) && (in_x < input_width) && (in_y >= 0) && (in_y < input_height)) {
                                    uint8_t input_value = input_ptr[aidget_offset(input_shape, batch, in_y, in_x, ic)];
                                    uint8_t kernel_value = kernel_data_w[0];
                                    acc += (input_value - input_zero_point) * (kernel_value - filter_zero_point);
                                }
                            }
                        }
                        int32_t bias_value = bias_ptr ? bias_ptr[oc] : 0;
                        acc += bias_value;

#ifdef USE_TENSORFLOW_ROUNDING
                        int32_t quantized_multiplier = scale_factor[per_tensor ? 0 : oc];
                        int shift = scale_shift[per_tensor ? 0 : oc];
                        acc = aidget_multiply_by_quantized_multiplier(acc, quantized_multiplier, shift);
                        acc += output_zero_point;
                        // 0 is NONE (no activation function), 1 is RELU, 2 is RELU_N1_TO_1, 3 is RELU6, 4 is TANH, and 5 is SIGN_BIT.
                        if (configs->activation == 0) { //NONE
                            // do nothing
                        } else if (configs->activation == 1) { //Relu
                            if (acc < output_zero_point) {
                                acc = output_zero_point;
                            }
                        } else if (configs->activation == 3) { //Relu6
                            acc = (acc < output_zero_point) ? output_zero_point : acc;
                            acc = (acc > output_zero_point + 6) ? output_zero_point + 6 : acc;
                        } else {
                            AIDGET_LOGE("depthwise conv_2d activation to do\n");
                        }
                        if (acc < 0) {
                            acc = 0;
                        } else if (acc > 255) {
                            acc = 255;
                        }
                        output_ptr_c[0] = (uint8_t)acc;

#else
                        float scale_factor = bias_scale[per_tensor ? 0 : oc] / output_scale;
                        float result = acc * scale_factor + output_zero_point;
                        if (activation == 1 && result < output_zero_point) {
                            result = output_zero_point;
                        }
                        output_ptr_c[0] = aidget_convert_float_to_uint8(result);
#endif
                    }
                }
            }
        }
    }

    AIDGET_TIMER_END(configs->identifier, "depthwise_conv_2d_q_u");

    AIDGET_DUMP_TENSOR_U8(configs->identifier, "depthwise_conv_2d_q_u", configs->output);
    return 0;
}
