/*
 * Copyright (c) 2023-2026 Midea.
 * SPDX-License-Identifier: Apache-2.0
 */

/* transpose_conv: operator implementation. */

#include <string.h>
#include "aidget.h"

static void
GemmNaive(int m, int n, int k, float *a, float *b, float *c, float *bias, bool trans_a, bool trans_b, bool has_bias) {
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
            float tmp = 0.f;
            if (has_bias) {
                tmp = bias[n];
            }
            for (int l = 0; l < k; ++l) {
                float tmp_a = trans_a ? a[l * m + i] : a[i * k + l];
                float tmp_b = trans_b ? b[j * k + l] : b[l * n + j];
                tmp += tmp_a * tmp_b;
            }
            c[i * n + j] = tmp;
        }
    }
};

static void Col2ImNHWC(
    const float *data_col, const int channels, const int im_height, const int im_width, const int kernel_h,
    const int kernel_w, const int pad_h0, const int pad_h1, const int pad_w0, const int pad_w1, const int stride_h,
    const int stride_w, const int dilation_h, const int dilation_w, float *data_im) {
    memset(data_im, 0, im_height * im_width * channels * sizeof(float));
    const int col_height = (im_height + pad_h0 + pad_h1 - (dilation_h * (kernel_h - 1) + 1)) / stride_h + 1;
    const int col_width = (im_width + pad_w0 + pad_w1 - (dilation_w * (kernel_w - 1) + 1)) / stride_w + 1;
    // GEMM: NHWC * C'RRC(CC'RR) = NHWC'RR
    // Col2Im: N HWC'RR --> N H'W'C'
    // GEMM: NHWC * C'RRC(CRRC') = NHWRRC'
    // Col2Im: N HWRRC' --> N H'W'C'(vectorize optimize)
    const int plane_size = channels * kernel_h * kernel_w;
    for (int kh = 0; kh < kernel_h; kh++) {
        for (int kw = 0; kw < kernel_w; kw++) {
            int im_h = -pad_h0 + kh * dilation_h;
            for (int col_h = 0; col_h < col_height; col_h++) {
                int im_w = -pad_w0 + kw * dilation_w;
                for (int col_w = 0; col_w < col_width; col_w++) {
                    if (im_h >= 0 && im_h < im_height && im_w >= 0 && im_w < im_width) {
                        for (int c = 0; c < channels; c++) {
                            int im_offset = (im_h * im_width + im_w) * channels + c;
                            int col_offset =
                                (col_h * col_width + col_w) * plane_size + c * kernel_h * kernel_w + kh * kernel_w + kw;
                            data_im[im_offset] += data_col[col_offset];
                        }
                    }
                    im_w += stride_w;
                }
                im_h += stride_h;
            }
        }
    }
}

int aidget_transpose_conv(aidget_transpose_conv_config_t *configs) {
    AIDGET_TIMER_BEGIN();

    aidget_tensor_t *input_tensor = configs->input;
    aidget_tensor_t *output_tensor = configs->output;
    float *input_ptr = (float *)input_tensor->p_tensor;
    float *output_ptr = (float *)output_tensor->p_tensor;
    bool has_bias = configs->has_bias;

    float *gemm_buffer = (float *)configs->p_temp_buffer;
    int *input_shape = input_tensor->tensor_shape;
    int *output_shape = output_tensor->tensor_shape;

    int batches = input_shape[0];
    int input_height = input_shape[1];
    int input_width = input_shape[2];
    int input_channel = input_shape[3];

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

#endif
    int output_batch = output_shape[0];
    int output_height = output_shape[1];
    int output_width = output_shape[2];
    int output_channel = output_shape[3];

    float *weight_ptr;
    float *bias_ptr;
    if (has_bias) {
        bias_ptr = (float *)configs->p_weight;
        weight_ptr = (float *)configs->p_weight + output_channel;
    } else {
        bias_ptr = NULL;
        weight_ptr = (float *)configs->p_weight;
    }

    const int ic_plane_size = output_height * output_width;
    const int oc_plane_size = input_height * input_width;
    const int kernel_plane_size = filter_height * filter_width;

    int padding_top = padding_height;
    int padding_bottom = padding_height;
    int padding_left = padding_width;
    int padding_right = padding_width;

    for (int i = 0; i < batches; ++i) {
        float *input = input_ptr + i * input_height * input_width * input_channel;
        float *output = output_ptr + i * output_height * output_width * output_channel;

        // GEMM: NHWC * C'RRC(CC'RR) = NHWC'RR, m = HW, k=C, n=C'RR
        // GEMM: NHWC * C'RRC(CRRC') = NHWRRC'

        int M = input_height * input_width;
        int N = output_channel * filter_height * filter_width;
        int K = input_channel;
        aidget_gemm_trans_b_with_bias(M, N, K, input, weight_ptr, gemm_buffer, NULL);

        Col2ImNHWC(
            gemm_buffer, output_channel, output_height, output_width, filter_height, filter_width, padding_top,
            padding_bottom, padding_left, padding_right, stride_height, stride_width, dilation_height, dilation_width,
            output);

        for (int r = 0; r < output_height * output_width; ++r) {
            for (int c = 0; c < output_channel; ++c) {
                int output_offset = r * output_channel + c;
                output[output_offset] += bias_ptr[c];
                if (configs->activation == 1) {
                    if (output[output_offset] < 0) {
                        output[output_offset] = 0;
                    }
                }
            }
        }
    }

    AIDGET_TIMER_END(configs->identifier, "transpose_conv");

    AIDGET_DUMP_TENSOR_F32(configs->identifier, "transpose_conv", configs->output);
    return 0;
}
