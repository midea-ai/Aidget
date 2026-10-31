/*
 * Copyright (c) 2023-2026 Midea.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef AIDGET_UTILS_H_
#define AIDGET_UTILS_H_

#include <stdint.h>
#include "aidget_types.h"

#define AIDGET_MEMORY_ALIGN_DEFAULT 64

/* Dimension arithmetic: nonnegative operands, positive divisors.
 * Macro arguments must have no side effects; rounding must not overflow. */
#define AIDGET_MIN(x, y) ((x) < (y) ? (x) : (y))
#define AIDGET_MAX(x, y) ((x) > (y) ? (x) : (y))
#define AIDGET_MINMAX(x, min, max) ((x) > (max) ? (max) : ((x) < (min) ? (min) : (x)))

#define AIDGET_DIV(x, y) AIDGET_FLOOR_DIV((x), (y))
#define AIDGET_UP_DIV(x, y) AIDGET_CEIL_DIV((x), (y))
#define AIDGET_FLOOR_DIV(x, y)     ((x) / (y))
#define AIDGET_CEIL_DIV(x, y)      (((x) + (y) - (1)) / (y))

#define AIDGET_FLOOR_ROUND(x, y)   ((x) / (y) * (y))
#define AIDGET_CEIL_ROUND(x, y)    (((x) + (y) - (1)) / (y) * (y))

#define AIDGET_ROUND_UP(x, y) AIDGET_CEIL_ROUND((x), (y))
#define AIDGET_ALIGN_UP2(x)        AIDGET_ROUND_UP((x), 2)
#define AIDGET_ALIGN_UP4(x)        AIDGET_ROUND_UP((x), 4)
#define AIDGET_ALIGN_UP8(x)        AIDGET_ROUND_UP((x), 8)

static inline int aidget_offset(const int* dims_data, int batch, int height, int width, int channel) {
    return ((batch * dims_data[1] + height) * dims_data[2] + width) * dims_data[3] + channel;
}

#ifdef __cplusplus
extern "C" {
#endif

void aidget_im2col_nhwc(float* dst, const float* src, int channels,
                int output_h, int output_w, int input_h, int input_w, int kernel_h, int kernel_w,
                int pad_top, int pad_bottom, int pad_left, int pad_right, int stride_h, int stride_w,
                int dilation_h, int dilation_w);
void aidget_im2col_nhwc_int8(int8_t* dst, const int8_t* src, int channels,
                int output_h, int output_w, int input_h, int input_w, int kernel_h, int kernel_w,
                int pad_top, int pad_bottom, int pad_left, int pad_right, int stride_h, int stride_w,
                int dilation_h, int dilation_w);
void aidget_im2col_nhwc_uint8(uint8_t* dst, const uint8_t* src, int channels,
                int output_h, int output_w, int input_h, int input_w, int kernel_h, int kernel_w,
                int pad_top, int pad_bottom, int pad_left, int pad_right, int stride_h, int stride_w,
                int dilation_h, int dilation_w);

void aidget_gemm_trans_b_with_bias_int8(int M, int N, int K, int8_t* a, int8_t* b, int32_t* c, int32_t* bias, int8_t input_zero_point);
void aidget_gemm_trans_b_with_bias(int M, int N, int K, float* a, const float* b, float* c, const float* bias);
int32_t aidget_saturating_rounding_doubling_high_mul(int32_t a, int32_t b);

int aidget_get_tensor_length(aidget_tensor_t* tensor);
int aidget_get_tensor_q_length(aidget_tensor_q_t* tensor);

#ifdef __cplusplus
}
#endif

#endif /* AIDGET_UTILS_H_ */
