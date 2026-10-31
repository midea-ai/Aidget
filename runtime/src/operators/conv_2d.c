/*
 * Copyright (c) 2023-2026 Midea.
 * SPDX-License-Identifier: Apache-2.0
 */

/* conv_2d: operator implementation. */

#include <math.h>
#include <string.h>
#include <float.h>
#include "aidget.h"
#include "aidget_esp_nn.h"

#if AIDGET_CONV_ROW2 && !AIDGET_CONV_DIRECT
#error "CONV_ROW2 requires CONV_DIRECT"
#endif

#if AIDGET_CONV_PACK4
/* Offline interleaved groups of four output channels, with unpacked tail rows.
 * Same parameter extent as OHWI; no run-time packing or scratch allocation. */
static void conv_gemm(int M, int N, int K, const float *a, const float *b, float *c, const float *bias) {
    int j = 0;
    for (; j + 3 < N; j += 4) {
        const float *weights = b + j * K;
        int i = 0;
        for (; i + 1 < M; i += 2) {
            float s0 = bias ? bias[j] : 0.f, s1 = bias ? bias[j + 1] : 0.f;
            float s2 = bias ? bias[j + 2] : 0.f, s3 = bias ? bias[j + 3] : 0.f;
            float t0 = s0, t1 = s1, t2 = s2, t3 = s3;
            for (int k = 0; k < K; ++k) {
                const float x = a[i * K + k], y = a[(i + 1) * K + k];
                const float *w = weights + k * 4;
                s0 += x * w[0];
                s1 += x * w[1];
                s2 += x * w[2];
                s3 += x * w[3];
                t0 += y * w[0];
                t1 += y * w[1];
                t2 += y * w[2];
                t3 += y * w[3];
            }
            c[i * N + j] = s0;
            c[i * N + j + 1] = s1;
            c[i * N + j + 2] = s2;
            c[i * N + j + 3] = s3;
            c[(i + 1) * N + j] = t0;
            c[(i + 1) * N + j + 1] = t1;
            c[(i + 1) * N + j + 2] = t2;
            c[(i + 1) * N + j + 3] = t3;
        }
        for (; i < M; ++i) {
            float s0 = bias ? bias[j] : 0.f, s1 = bias ? bias[j + 1] : 0.f;
            float s2 = bias ? bias[j + 2] : 0.f, s3 = bias ? bias[j + 3] : 0.f;
            for (int k = 0; k < K; ++k) {
                const float x = a[i * K + k];
                const float *w = weights + k * 4;
                s0 += x * w[0];
                s1 += x * w[1];
                s2 += x * w[2];
                s3 += x * w[3];
            }
            c[i * N + j] = s0;
            c[i * N + j + 1] = s1;
            c[i * N + j + 2] = s2;
            c[i * N + j + 3] = s3;
        }
    }
    for (; j < N; ++j) {
        for (int i = 0; i < M; ++i) {
            float sum = bias ? bias[j] : 0.f;
            for (int k = 0; k < K; ++k) {
                sum += a[i * K + k] * b[j * K + k];
            }
            c[i * N + j] = sum;
        }
    }
}
#else
#define conv_gemm aidget_gemm_trans_b_with_bias
#endif

#if AIDGET_CONV_DIRECT
#if !AIDGET_CONV_PACK4
#error "CONV_DIRECT requires CONV_PACK4"
#endif
/* Fused epilogue: keep comparisons identical to the former output pass,
 * including NaNs and signed zero. The optional packed kernel needs no extra IO. */
static inline float conv_output(float sum, int activation) {
#if AIDGET_CONV_ROW2
    if (activation == 1 || activation == 3) {
        if (sum < 0.f) {
            sum = 0.f;
        }
        if (activation == 3 && sum > 6.f) {
            sum = 6.f;
        }
    }

#else
    (void)activation;
#endif
    return sum;
}

#if AIDGET_CONV_ROW2
/* Two interior positions share four weights per reduction step. Border/tail
 * positions retain the single-position kernel; no padding or workspace. */
static void conv_direct_pair(
    const aidget_conv_2d_config_t *c, const float *input, const float *filter, const float *bias, int oc, int origin_h,
    int origin_w, float *out) {
    const int channels = c->input->tensor_shape[3];
    const int width = c->input->tensor_shape[2], height = c->input->tensor_shape[1];
    const int outputs = c->output->tensor_shape[3];
    const int kh = c->filter_size.h, kw = c->filter_size.w;
    const int step = c->stride_size.w * channels;
    float s0 = bias ? bias[oc] : 0.f, s1 = bias ? bias[oc + 1] : 0.f;
    float s2 = bias ? bias[oc + 2] : 0.f, s3 = bias ? bias[oc + 3] : 0.f;
    float t0 = s0, t1 = s1, t2 = s2, t3 = s3;
    for (int fh = 0; fh < kh; ++fh) {
        const int ih = origin_h + fh * c->dilation_size.h;
        if ((unsigned)ih >= (unsigned)height) {
            continue;
        }
        for (int fw = 0; fw < kw; ++fw) {
            const int iw = origin_w + fw * c->dilation_size.w;
            const float *in = input + (ih * width + iw) * channels;
            const float *w = filter + (fh * kw + fw) * channels * 4;
            for (int ic = 0; ic < channels; ++ic, w += 4) {
                const float x = in[ic], y = in[step + ic];
                const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
                s0 += x * w0;
                s1 += x * w1;
                s2 += x * w2;
                s3 += x * w3;
                t0 += y * w0;
                t1 += y * w1;
                t2 += y * w2;
                t3 += y * w3;
            }
        }
    }
    const int activation = c->activation;
    out[0] = conv_output(s0, activation);
    out[1] = conv_output(s1, activation);
    out[2] = conv_output(s2, activation);
    out[3] = conv_output(s3, activation);
    out[outputs] = conv_output(t0, activation);
    out[outputs + 1] = conv_output(t1, activation);
    out[outputs + 2] = conv_output(t2, activation);
    out[outputs + 3] = conv_output(t3, activation);
}
#endif

/* Keep one four-channel filter block resident while visiting the image.
 * No im2col buffer or runtime weight packing. Each output retains its original
 * bias-first, ascending (filter_h, filter_w, input_channel) reduction. */
static void conv_direct_f32(const aidget_conv_2d_config_t *c, const float *weights, const float *bias) {
    const int *x = c->input->tensor_shape, *y = c->output->tensor_shape;
    const int channels = x[3], outputs = y[3], kh = c->filter_size.h, kw = c->filter_size.w;
    const int kernel = kh * kw * channels;
    const int activation = c->activation;
    const float *input = c->input->p_tensor;
    float *output = c->output->p_tensor;
    for (int batch = 0; batch < x[0]; ++batch) {
        int oc = 0;
        for (; oc + 3 < outputs; oc += 4) {
            const float *filter = weights + oc * kernel;
            for (int oh = 0; oh < y[1]; ++oh) {
                const int origin_h = oh * c->stride_size.h - c->padding_size.h;
                for (int ow = 0; ow < y[2]; ++ow) {
                    const int origin_w = ow * c->stride_size.w - c->padding_size.w;
#if AIDGET_CONV_ROW2
                    if (ow + 1 < y[2] && origin_w >= 0 &&
                        origin_w + c->stride_size.w + (kw - 1) * c->dilation_size.w < x[2]) {
                        conv_direct_pair(
                            c, input + batch * x[1] * x[2] * channels, filter, bias, oc, origin_h, origin_w,
                            output + ((batch * y[1] + oh) * y[2] + ow) * outputs + oc);
                        ++ow;
                        continue;
                    }
#endif
                    float s0 = bias ? bias[oc] : 0.f, s1 = bias ? bias[oc + 1] : 0.f;
                    float s2 = bias ? bias[oc + 2] : 0.f, s3 = bias ? bias[oc + 3] : 0.f;
                    for (int fh = 0; fh < kh; ++fh) {
                        const int ih = origin_h + fh * c->dilation_size.h;
                        if ((unsigned)ih >= (unsigned)x[1]) {
                            continue;
                        }
                        for (int fw = 0; fw < kw; ++fw) {
                            const int iw = origin_w + fw * c->dilation_size.w;
                            if ((unsigned)iw >= (unsigned)x[2]) {
                                continue;
                            }
                            const float *in = input + ((batch * x[1] + ih) * x[2] + iw) * channels;
                            const float *w = filter + (fh * kw + fw) * channels * 4;
                            for (int ic = 0; ic < channels; ++ic) {
                                const float value = in[ic];
                                s0 += value * w[ic * 4];
                                s1 += value * w[ic * 4 + 1];
                                s2 += value * w[ic * 4 + 2];
                                s3 += value * w[ic * 4 + 3];
                            }
                        }
                    }
                    float *out = output + ((batch * y[1] + oh) * y[2] + ow) * outputs + oc;
                    out[0] = conv_output(s0, activation);
                    out[1] = conv_output(s1, activation);
                    out[2] = conv_output(s2, activation);
                    out[3] = conv_output(s3, activation);
                }
            }
        }
        /* The converter leaves the last 1--3 weight rows unpacked. */
        for (; oc < outputs; ++oc) {
            for (int oh = 0; oh < y[1]; ++oh) {
                for (int ow = 0; ow < y[2]; ++ow) {
                    float sum = bias ? bias[oc] : 0.f;
                    for (int fh = 0; fh < kh; ++fh) {
                        const int ih = oh * c->stride_size.h - c->padding_size.h + fh * c->dilation_size.h;
                        if ((unsigned)ih >= (unsigned)x[1]) {
                            continue;
                        }
                        for (int fw = 0; fw < kw; ++fw) {
                            const int iw = ow * c->stride_size.w - c->padding_size.w + fw * c->dilation_size.w;
                            if ((unsigned)iw >= (unsigned)x[2]) {
                                continue;
                            }
                            for (int ic = 0; ic < channels; ++ic) {
                                const float value = input[((batch * x[1] + ih) * x[2] + iw) * channels + ic];
                                sum += value * weights[oc * kernel + (fh * kw + fw) * channels + ic];
                            }
                        }
                    }
                    output[((batch * y[1] + oh) * y[2] + ow) * outputs + oc] = conv_output(sum, activation);
                }
            }
        }
    }
}
#endif

int aidget_conv_2d(aidget_conv_2d_config_t *configs) {
    AIDGET_TIMER_BEGIN();

    aidget_tensor_t *input_tensor = configs->input;
    aidget_tensor_t *output_tensor = configs->output;
    float *input_ptr = (float *)input_tensor->p_tensor;
    float *output_ptr = (float *)output_tensor->p_tensor;
    bool has_bias = configs->has_bias;

    const int *input_shape = input_tensor->tensor_shape;
    const int batches = input_shape[0];
    const int input_height = input_shape[1];
    const int input_width = input_shape[2];
    const int input_channel = input_shape[3];

    const int *output_shape = output_tensor->tensor_shape;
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

    /* TFLite dynamic-range/hybrid Conv2D quantizes each FP32 input batch
     * symmetrically, multiplies it by constant INT8 weights, then rescales. */
    if (configs->hybrid) {
        const int input_batch_size = input_height * input_width * input_channel;
        const int output_batch_size = output_height * output_width * output_channel;
        const int kernel_size = input_channel * filter_height * filter_width;
        const int output_positions = output_height * output_width;
        const uint8_t *packed_params = (const uint8_t *)configs->p_weight;
        const float *bias_ptr = configs->has_bias ? (const float *)packed_params : NULL;
        const int8_t *weight_ptr =
            (const int8_t *)(packed_params + (configs->has_bias ? output_channel * sizeof(float) : 0));
        int8_t *quantized_input = (int8_t *)configs->p_temp_buffer;
        int8_t *col_buffer = quantized_input + input_batch_size;

        for (int batch = 0; batch < batches; ++batch) {
            const float *input_batch = input_ptr + batch * input_batch_size;
            float *output_batch = output_ptr + batch * output_batch_size;
            float max_abs = 0.0f;
            for (int i = 0; i < input_batch_size; ++i) {
                max_abs = AIDGET_MAX(max_abs, fabsf(input_batch[i]));
            }

            float input_scale = 1.0f;
            if (max_abs == 0.0f) {
                memset(quantized_input, 0, input_batch_size * sizeof(int8_t));
            } else {
                input_scale = max_abs / 127.0f;
                const float inverse_scale = 127.0f / max_abs;
                for (int i = 0; i < input_batch_size; ++i) {
                    int32_t quantized = (int32_t)roundf(input_batch[i] * inverse_scale);
                    quantized = AIDGET_MIN(127, AIDGET_MAX(-127, quantized));
                    quantized_input[i] = (int8_t)quantized;
                }
            }

            const int8_t *matrix_input = quantized_input;
            if (filter_height != 1 || filter_width != 1 || stride_height != 1 || stride_width != 1 ||
                padding_height != 0 || padding_width != 0) {
                aidget_im2col_nhwc_int8(
                    col_buffer, quantized_input, input_channel, output_height, output_width, input_height, input_width,
                    filter_height, filter_width, padding_height, padding_height, padding_width, padding_width,
                    stride_height, stride_width, dilation_height, dilation_width);
                matrix_input = col_buffer;
            }

            for (int position = 0; position < output_positions; ++position) {
                for (int oc = 0; oc < output_channel; ++oc) {
                    int32_t accumulator = 0;
#if AIDGET_ESP_NN
                    accumulator = aidget_esp_nn_dot_s8(
                        matrix_input + position * kernel_size, weight_ptr + oc * kernel_size, kernel_size,
                        configs->filter_zero_point);
#else
                    for (int k = 0; k < kernel_size; ++k) {
                        accumulator += matrix_input[position * kernel_size + k] *
                                       (weight_ptr[oc * kernel_size + k] - configs->filter_zero_point);
                    }
#endif
                    const int scale_index = configs->per_tensor ? 0 : oc;
                    float value = (float)accumulator * input_scale * configs->weight_scales[scale_index];
                    if (bias_ptr != NULL) {
                        value += bias_ptr[oc];
                    }
                    if (configs->activation == 1) {
                        value = AIDGET_MAX(value, 0.0f);
                    } else if (configs->activation == 2) {
                        value = AIDGET_MIN(1.0f, AIDGET_MAX(-1.0f, value));
                    } else if (configs->activation == 3) {
                        value = AIDGET_MIN(6.0f, AIDGET_MAX(0.0f, value));
                    } else if (configs->activation != 0) {
                        AIDGET_LOGE(
                            "[%d] hybrid conv_2d activation[%d] to do\n", configs->identifier, configs->activation);
                    }
                    output_batch[position * output_channel + oc] = value;
                }
            }
        }

        AIDGET_TIMER_END(configs->identifier, "hybrid conv_2d");
        AIDGET_DUMP_TENSOR_F32(configs->identifier, "conv_2d", configs->output);
        return 0;
    }

    float *weight_ptr;
    float *bias_ptr;
    if (has_bias) {
        bias_ptr = (float *)configs->p_weight;
        weight_ptr = (float *)configs->p_weight + output_channel;
    } else {
        bias_ptr = NULL;
        weight_ptr = (float *)configs->p_weight;
    }

    float *col_buffer = (float *)configs->p_temp_buffer;
    bool reordering = configs->reordering;

    /* Standard weights: lower each batch into the existing scratch buffer, then GEMM. */
    if (reordering == false) {
#if AIDGET_CONV_DIRECT
        conv_direct_f32(configs, weight_ptr, bias_ptr);
#else
        for (int i = 0; i < batches; ++i) {
            float *in = input_ptr + i * input_height * input_width * input_channel;
            float *out = output_ptr + i * output_height * output_width * output_channel;
            const int positions = output_height * output_width;
            const int kernel = input_channel * filter_height * filter_width;
            if (filter_height == 1 && filter_width == 1 && stride_height == 1 && stride_width == 1 &&
                padding_height == 0 && padding_width == 0) {
                conv_gemm(positions, output_channel, kernel, in, weight_ptr, out, bias_ptr);
                continue;
            }
            /* Four-position tiles bound workspace without changing dot-product order.
             * Keep CONV_TILE in converter/utils/scratch.py in sync. */
            for (int begin = 0; begin < positions; begin += 4) {
                const int count = AIDGET_MIN(4, positions - begin);
                float *dst = col_buffer;
                for (int p = begin; p < begin + count; ++p) {
                    const int origin_h = (p / output_width) * stride_height - padding_height;
                    const int origin_w = (p % output_width) * stride_width - padding_width;
                    for (int fh = 0; fh < filter_height; ++fh) {
                        const int ih = origin_h + fh * dilation_height;
                        for (int fw = 0; fw < filter_width; ++fw) {
                            const int iw = origin_w + fw * dilation_width;
                            if (ih >= 0 && ih < input_height && iw >= 0 && iw < input_width) {
                                memcpy(
                                    dst, in + (ih * input_width + iw) * input_channel, input_channel * sizeof(float));
                            } else {
                                memset(dst, 0, input_channel * sizeof(float));
                            }
                            dst += input_channel;
                        }
                    }
                }
                conv_gemm(
                    count, output_channel, kernel, col_buffer, weight_ptr, out + begin * output_channel, bias_ptr);
            }
        }
#endif
#if AIDGET_CONV_ROW2
        if (configs->activation != 0 && configs->activation != 1 && configs->activation != 3) {
            AIDGET_LOGE("[%d]conv_2d activation[%d] to do\n", configs->identifier, configs->activation);
        }
#else
        // 0 is NONE (no activation function), 1 is RELU, 2 is RELU_N1_TO_1, 3 is RELU6, 4 is TANH, and 5 is SIGN_BIT.
        if (configs->activation == 0) { //NONE
            // do nothing
        } else if (configs->activation == 1) { //Relu
            for (int i = 0; i < batches * output_height * output_width * output_channel; ++i) {
                if (output_ptr[i] < 0) {
                    output_ptr[i] = 0;
                }
            }
        } else if (configs->activation == 3) { //Relu6
            for (int i = 0; i < batches * output_height * output_width * output_channel; ++i) {
                if (output_ptr[i] < 0) {
                    output_ptr[i] = 0;
                }
                if (output_ptr[i] > 6) {
                    output_ptr[i] = 6;
                }
            }
        } else {
            AIDGET_LOGE("[%d]conv_2d activation[%d] to do\n", configs->identifier, configs->activation);
        }
#endif
    } else {
        /* Legacy eight-channel layout, evaluated without external kernels or workspace. */
        const int kernel = input_channel * filter_height * filter_width;
        for (int batch = 0; batch < batches; ++batch) {
            for (int oh = 0; oh < output_height; ++oh) {
                for (int ow = 0; ow < output_width; ++ow) {
                    for (int oc = 0; oc < output_channel; ++oc) {
                        const int block = oc / 8 * 8, lane = oc % 8;
                        const float *bias = (const float *)configs->p_weight + block * (kernel + 1);
                        const float *weights = bias + 8;
                        float sum = bias[lane];
                        for (int fh = 0; fh < filter_height; ++fh) {
                            const int ih = oh * stride_height - padding_height + fh * dilation_height;
                            for (int fw = 0; fw < filter_width; ++fw) {
                                const int iw = ow * stride_width - padding_width + fw * dilation_width;
                                if ((unsigned)ih >= (unsigned)input_height || (unsigned)iw >= (unsigned)input_width) {
                                    continue;
                                }
                                for (int ic = 0; ic < input_channel; ++ic) {
                                    const int k = (fh * filter_width + fw) * input_channel + ic;
                                    const float value = input_ptr
                                        [((batch * input_height + ih) * input_width + iw) * input_channel + ic];
                                    sum += value * weights[k * 8 + lane];
                                }
                            }
                        }
                        if (configs->activation == 1 || configs->activation == 3) {
                            sum = AIDGET_MAX(sum, 0.f);
                        }
                        if (configs->activation == 2) {
                            sum = AIDGET_MINMAX(sum, -1.f, 1.f);
                        }
                        if (configs->activation == 3) {
                            sum = AIDGET_MIN(sum, 6.f);
                        }
                        output_ptr[((batch * output_height + oh) * output_width + ow) * output_channel + oc] = sum;
                    }
                }
            }
        }
    }

    AIDGET_TIMER_END(configs->identifier, "conv_2d");

    AIDGET_DUMP_TENSOR_F32(configs->identifier, "conv_2d", configs->output);
    return 0;
}
