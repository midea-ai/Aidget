/*
 * Copyright (c) 2023-2026 Midea.
 * SPDX-License-Identifier: Apache-2.0
 */

/* Application-facing adapters only. ESP-NN kernels and worker stay upstream. */
#include "aidget_esp_nn.h"
#if AIDGET_ESP_NN
#include <math.h>
#include <string.h>
#include "aidget.h"
#include "esp_nn.h"
#include "common_functions.h"

#if defined(USE_TENSORFLOW_ROUNDING)
static inline act_params_t quantized_activation(const aidget_tensor_q_t *output, int activation) {
    act_params_t limits = {-128, 127};
    if (activation == 1 || activation == 3) limits.min = AIDGET_MAX(-128, output->zero_point);
    if (activation == 2) {
        limits.min = AIDGET_MAX(-128, output->zero_point + (int)roundf(-1.f / output->scale));
        limits.max = AIDGET_MIN(127, output->zero_point + (int)roundf(1.f / output->scale));
    } else if (activation == 3) {
        limits.max = AIDGET_MIN(127, output->zero_point + (int)roundf(6.f / output->scale));
    }
    return limits;
}

#endif

int aidget_esp_nn_fully_connected_q(aidget_fully_connected_q_config_t *c) {
#if !defined(USE_TENSORFLOW_ROUNDING)
    (void)c;
    return 1;
#else
    if (c->reordering || c->activation > 3 || c->input_nodes < 1 || c->input_nodes > 65535 ||
        c->output_nodes < 1 || c->output_nodes > 65535) {
        return 1;
    }
    const act_params_t limits = quantized_activation(c->output, c->activation);
    const int lo = limits.min, hi = limits.max;
    const int32_t *bias = c->has_bias ? (const int32_t *)c->p_weight : NULL;
    const int8_t *weights = (const int8_t *)c->p_weight +
                           (c->has_bias ? c->output_nodes * sizeof(int32_t) : 0);
    const int batches = aidget_get_tensor_q_length(c->input) / c->input_nodes;
    for (int batch = 0; batch < batches; ++batch) {
        esp_nn_fully_connected_s8(
            (const int8_t *)c->input->p_tensor + batch * c->input_nodes,
            -c->input->zero_point, c->input_nodes, weights, 0, bias,
            (int8_t *)c->output->p_tensor + batch * c->output_nodes,
            c->output_nodes, c->output->zero_point, c->scale_shift, c->scale_factor, lo, hi);
    }
    return 0;
#endif
}

int32_t aidget_esp_nn_dot_s8(const int8_t *a, const int8_t *b, int count, int filter_zero_point) {
    if (count <= 0) return 0;
    int32_t sum = 0;
#if CONFIG_IDF_TARGET_ESP32S3
    if (filter_zero_point == 0) {
        /* Peel at most 15 input bytes; the official unaligned-filter kernel
         * bounds its loads. No packing buffer, weight padding, or overread. */
        while (count && ((uintptr_t)a & 15)) {
            sum += (int32_t)*a++ * *b++;
            --count;
        }
        const int chunks = count / 16;
        if (chunks) {
            sum += ((uintptr_t)b & 15)
                       ? esp_nn_dot_s8_unaligned_esp32s3(a, b, chunks)
                       : esp_nn_dot_s8_aligned_esp32s3(a, b, chunks * 16);
            a += chunks * 16;
            b += chunks * 16;
            count -= chunks * 16;
        }
    }
#endif
    for (int i = 0; i < count; ++i) sum += (int32_t)a[i] * ((int32_t)b[i] - filter_zero_point);
    return sum;
}


#if AIDGET_ESP_NN_NATIVE && defined(USE_TENSORFLOW_ROUNDING)
static int native_conv_2d_q(aidget_conv_2d_q_config_t *c) {
    if (c->reordering || c->per_tensor || c->filter_zero_point || c->activation < 0 || c->activation > 3 ||
        c->dilation_size.h != 1 || c->dilation_size.w != 1) return 1;
    const int *x = c->input->tensor_shape, *y = c->output->tensor_shape;
    const data_dims_t in = {x[2], x[1], x[3], 1}, filter = {c->filter_size.w, c->filter_size.h, x[3], 1};
    const data_dims_t out = {y[2], y[1], y[3], 1};
    const conv_params_t p = {.in_offset = -c->input->zero_point, .out_offset = c->output->zero_point,
        .stride = {c->stride_size.w, c->stride_size.h}, .padding = {c->padding_size.w, c->padding_size.h},
        .dilation = {1, 1}, .activation = quantized_activation(c->output, c->activation)};
    /* Official API takes mutable pointers but treats quantization arrays as input. */
    const quant_data_t quant = {(int32_t *)c->scale_shift, (int32_t *)c->scale_factor};
    const int32_t *bias = c->has_bias ? c->p_weight : NULL;
    const int8_t *weights = (const int8_t *)c->p_weight + (c->has_bias ? y[3] * sizeof(int32_t) : 0);
    esp_nn_set_conv_scratch_buf(c->p_temp_buffer);
    for (int batch = 0; batch < x[0]; ++batch) {
        esp_nn_conv_s8(&in, (const int8_t *)c->input->p_tensor + batch * x[1] * x[2] * x[3],
            &filter, weights, bias, &out, (int8_t *)c->output->p_tensor + batch * y[1] * y[2] * y[3], &p, &quant);
    }
    return 0;
}

int aidget_esp_nn_depthwise_conv_2d_q(aidget_depthwise_conv_2d_q_config_t *c) {
    if (c->per_tensor || c->filter_zero_point || c->activation < 0 || c->activation > 3 ||
        c->dilation_size.h != 1 || c->dilation_size.w != 1) return 1;
    const int *x = c->input->tensor_shape, *y = c->output->tensor_shape;
    const data_dims_t in = {x[2], x[1], x[3], 1}, filter = {c->filter_size.w, c->filter_size.h, x[3], 1};
    const data_dims_t out = {y[2], y[1], y[3], 1};
    const dw_conv_params_t p = {.in_offset = -c->input->zero_point, .out_offset = c->output->zero_point,
        .ch_mult = c->depth_multiplier, .stride = {c->stride_size.w, c->stride_size.h},
        .padding = {c->padding_size.w, c->padding_size.h}, .dilation = {1, 1},
        .activation = quantized_activation(c->output, c->activation)};
    const quant_data_t quant = {(int32_t *)c->scale_shift, (int32_t *)c->scale_factor};
    const int32_t *bias = c->has_bias ? c->p_weight : NULL;
    const int8_t *weights = (const int8_t *)c->p_weight + (c->has_bias ? y[3] * sizeof(int32_t) : 0);
    esp_nn_set_depthwise_conv_scratch_buf(c->p_temp_buffer);
    for (int batch = 0; batch < x[0]; ++batch) {
        esp_nn_depthwise_conv_s8(&in, (const int8_t *)c->input->p_tensor + batch * x[1] * x[2] * x[3],
            &filter, weights, bias, &out, (int8_t *)c->output->p_tensor + batch * y[1] * y[2] * y[3], &p, &quant);
    }
    return 0;
}
#endif

/* Four-position lowering bounds workspace to 4 * kernel elements. Direct 1x1
 * convolutions use the original activation tensor and need no workspace.
 * All multiplication, offset correction and requantization stay in ESP-NN. */
int aidget_esp_nn_conv_2d_q(aidget_conv_2d_q_config_t *c) {
#if AIDGET_ESP_NN_NATIVE && defined(USE_TENSORFLOW_ROUNDING)
    return native_conv_2d_q(c);
#elif !defined(USE_TENSORFLOW_ROUNDING)
    (void)c;
    return 1;
#else
    const int *x = c->input->tensor_shape, *y = c->output->tensor_shape;
    const int kh = c->filter_size.h, kw = c->filter_size.w;
    const int channels = x[3], outputs = y[3], positions = y[1] * y[2];
    const int kernel = kh * kw * channels;
    if (c->reordering || c->activation > 3 || kernel < 1 || kernel > 65535 ||
        outputs < 1 || outputs > 65535 || positions < 1) return 1;
    const int direct = kh == 1 && kw == 1 && c->stride_size.h == 1 && c->stride_size.w == 1 &&
                       c->dilation_size.h == 1 && c->dilation_size.w == 1 &&
                       c->padding_size.h == 0 && c->padding_size.w == 0;
    if (!direct && !c->p_temp_buffer) return 1;
    const act_params_t limits = quantized_activation(c->output, c->activation);
    const int lo = limits.min, hi = limits.max;
    const int32_t *bias = c->has_bias ? (const int32_t *)c->p_weight : NULL;
    const int8_t *weights = (const int8_t *)c->p_weight + (c->has_bias ? outputs * sizeof(int32_t) : 0);
    for (int batch = 0; batch < x[0]; ++batch) {
        const int8_t *input = (const int8_t *)c->input->p_tensor + batch * x[1] * x[2] * channels;
        int8_t *output = (int8_t *)c->output->p_tensor + batch * positions * outputs;
        for (int first = 0; first < positions;) {
            const int rows = direct ? positions : AIDGET_MIN(4, positions - first);
            const int8_t *matrix = input;
            if (!direct) {
                int8_t *patch = c->p_temp_buffer;
                for (int row = 0; row < rows; ++row) {
                    const int position = first + row;
                    const int oh = position / y[2], ow = position % y[2];
                    for (int fh = 0; fh < kh; ++fh) {
                        const int ih = oh * c->stride_size.h - c->padding_size.h + fh * c->dilation_size.h;
                        for (int fw = 0; fw < kw; ++fw) {
                            const int iw = ow * c->stride_size.w - c->padding_size.w + fw * c->dilation_size.w;
                            if ((unsigned)ih < (unsigned)x[1] && (unsigned)iw < (unsigned)x[2])
                                memcpy(patch, input + (ih * x[2] + iw) * channels, channels);
                            else memset(patch, c->input->zero_point, channels);
                            patch += channels;
                        }
                    }
                }
                matrix = c->p_temp_buffer;
            }
            if (c->per_tensor) {
                for (int row = 0; row < rows; ++row)
                    esp_nn_fully_connected_s8(matrix + row * kernel, -c->input->zero_point,
                        kernel, weights, -c->filter_zero_point, bias, output + (first + row) * outputs,
                        outputs, c->output->zero_point, c->scale_shift[0], c->scale_factor[0], lo, hi);
            } else {
                esp_nn_fully_connected_per_ch_s8_batch(matrix, -c->input->zero_point, kernel,
                    weights, -c->filter_zero_point, bias, output + first * outputs, outputs,
                    c->output->zero_point, c->scale_shift, c->scale_factor, lo, hi, rows);
            }
            first += rows;
        }
    }
    return 0;
#endif
}

#endif
