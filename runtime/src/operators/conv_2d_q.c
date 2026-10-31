/*
 * Copyright (c) 2023-2026 Midea.
 * SPDX-License-Identifier: Apache-2.0
 */

/* conv_2d_q: operator implementation. */

#include <math.h>
#include "aidget.h"
#include "aidget_cmsis_nn.h"
#include "aidget_esp_nn.h"

int aidget_conv_2d_q(aidget_conv_2d_q_config_t *configs) {
    AIDGET_TIMER_BEGIN();
#if AIDGET_ESP_NN
    int esp_status = aidget_esp_nn_conv_2d_q(configs);
    if (esp_status == 0) {
        goto completed;
    }
#endif
#if AIDGET_CMSIS_NN
    int backend_status = aidget_cmsis_conv_2d_q(configs);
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
    const int output_height = output_shape[1];
    const int output_width = output_shape[2];
    const int output_channel = output_shape[3];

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
    const float output_scale = output_tensor->scale;
    const int32_t *scale_shift = configs->scale_shift;
    const int32_t *scale_factor = configs->scale_factor;
    const int filter_zero_point = configs->filter_zero_point;
    const int8_t per_tensor = configs->per_tensor;
    int8_t activation_type = configs->activation;

    int8_t *weight_ptr;
    int32_t *bias_ptr;
    if (has_bias) {
        bias_ptr = (int32_t *)configs->p_weight;
        weight_ptr = (int8_t *)configs->p_weight + output_channel * sizeof(int32_t);
    } else {
        bias_ptr = NULL;
        weight_ptr = (int8_t *)configs->p_weight;
    }
    int8_t *col_buffer = (int8_t *)configs->p_temp_buffer;
    bool reordering = configs->reordering;

    if (reordering == false) {
        // naive version
        int32_t activation_min = -128;
        int32_t activation_max = 127;
        if (activation_type == 1) { // ReLU
            activation_min = AIDGET_MAX(activation_min, output_zero_point);
        } else if (activation_type == 2) { // ReLU_N1_TO_1
            activation_min = AIDGET_MAX(activation_min, (int32_t)roundf(-1.0f / output_scale) + output_zero_point);
            activation_max = AIDGET_MIN(activation_max, (int32_t)roundf(1.0f / output_scale) + output_zero_point);
        } else if (activation_type == 3) { // ReLU6
            activation_min = AIDGET_MAX(activation_min, output_zero_point);
            activation_max = AIDGET_MIN(activation_max, (int32_t)roundf(6.0f / output_scale) + output_zero_point);
        } else if (activation_type != 0) {
            AIDGET_LOGE("[%d]conv_2d_q activation[%d] to do\n", configs->identifier, activation_type);
        }

        for (int batch = 0; batch < batches; ++batch) {
            for (int oh = 0; oh < output_height; oh++) {
                const int origin_h = stride_height * oh - padding_height;
                const int fh_begin = AIDGET_MAX(0, (-origin_h + dilation_height - 1) / dilation_height);
                const int fh_end =
                    AIDGET_MIN(filter_height, (input_height - origin_h + dilation_height - 1) / dilation_height);
                for (int ow = 0; ow < output_width; ow++) {
                    const int origin_w = stride_width * ow - padding_width;
                    const int fw_begin = AIDGET_MAX(0, (-origin_w + dilation_width - 1) / dilation_width);
                    const int fw_end =
                        AIDGET_MIN(filter_width, (input_width - origin_w + dilation_width - 1) / dilation_width);
                    for (int oc = 0; oc < output_channel; oc++) {
                        int32_t acc = bias_ptr ? bias_ptr[oc] : 0;
                        for (int fh = fh_begin; fh < fh_end; fh++) {
                            const int ih = origin_h + fh * dilation_height;
                            for (int fw = fw_begin; fw < fw_end; fw++) {
                                const int iw = origin_w + fw * dilation_width;
                                const int8_t *in =
                                    input_ptr + ((batch * input_height + ih) * input_width + iw) * input_channel;
                                const int8_t *weight =
                                    weight_ptr + ((oc * filter_height + fh) * filter_width + fw) * input_channel;
                                /* TFLite INT8 filters are normally symmetric. Keep
                                 * the general path for nonzero filter zero points. */
                                if (filter_zero_point == 0 && input_channel >= 8) {
                                    for (int ic = 0; ic < input_channel; ic++) {
                                        acc += (in[ic] - input_zero_point) * weight[ic];
                                    }
                                } else {
                                    for (int ic = 0; ic < input_channel; ic++) {
                                        acc += (in[ic] - input_zero_point) * (weight[ic] - filter_zero_point);
                                    }
                                }
                            }
                        }
                        const int scale_index = per_tensor ? 0 : oc;
                        acc = aidget_multiply_by_quantized_multiplier(
                            acc, scale_factor[scale_index], scale_shift[scale_index]);
                        acc += output_zero_point;
                        acc = AIDGET_MAX(acc, activation_min);
                        acc = AIDGET_MIN(acc, activation_max);
                        const int output_index =
                            ((batch * output_height + oh) * output_width + ow) * output_channel + oc;
                        output_ptr[output_index] = (int8_t)acc;
                    }
                }
            }
        }
    } else {
        /* Legacy eight-channel layout, evaluated without external kernels or workspace. */
        const int kernel = input_channel * filter_height * filter_width;
        int minimum = -128, maximum = 127;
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
                        const int8_t *weights = (const int8_t *)(params + 8 * sizeof(int32_t));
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
                            (int8_t)result;
                    }
                }
            }
        }
    }

#if AIDGET_CMSIS_NN || AIDGET_ESP_NN
completed:
#endif
    AIDGET_TIMER_END(configs->identifier, "conv_2d_q");

    AIDGET_DUMP_TENSOR_I8(configs->identifier, "conv_2d_q", configs->output);
    return 0;
}
