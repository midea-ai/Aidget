/*
 * Copyright (c) 2023-2026 Midea.
 * SPDX-License-Identifier: Apache-2.0
 */

/* ----------------------------------------------------------------------
 * Project:      Aidget micro
 * Title:        add_q.c
 * Description:  add two numerical values or two tensors
 *
 * Date:         January 1, 2025
 * Revision:     V.1.0
 * -------------------------------------------------------------------- */

/**
 * @brief  int8 add layer function
 * @param  *configs: Pointer to configs
 * @return The function returns 0
 */
#include <string.h>
#include "aidget.h"

void aidget_im2col_nhwc(float* dst,
                        const float* src,
                        int channels,
                        int output_h,
                        int output_w,
                        int input_h,
                        int input_w,
                        int kernel_h,
                        int kernel_w,
                        int pad_top,
                        int pad_bottom,
                        int pad_left,
                        int pad_right,
                        int stride_h,
                        int stride_w,
                        int dilation_h,
                        int dilation_w) {
    size_t vl;
    const int output_plane_size = output_h * output_w * kernel_h * kernel_w;
    memset(dst, 0, output_plane_size * channels * sizeof(float));
    /* NHWC --> NHWRRC */
    for (int ky = 0, h_offset = 0; ky < kernel_h; ky++, h_offset += dilation_h) {
        int dst_ky_offset = ky * kernel_w * channels;
        for (int kx = 0, w_offset = 0; kx < kernel_w; kx++, w_offset += dilation_w) {
            int dst_kx_offset = kx * channels;
            int oh_begin = AIDGET_MAX(((pad_top - h_offset + stride_h - 1) / stride_h), 0);
            int oh_end =
                AIDGET_MIN(((input_h + pad_bottom - h_offset + stride_h - 1) / stride_h), output_h);
            oh_end = AIDGET_MAX(oh_begin, oh_end);
            int ow_begin = AIDGET_MAX(((pad_left - w_offset + stride_w - 1) / stride_w), 0);
            int ow_end =
                AIDGET_MIN(((input_w + pad_right - w_offset + stride_w - 1) / stride_w), output_w);
            ow_end = AIDGET_MAX(ow_begin, ow_end);
            int ih = oh_begin * stride_h - pad_top + h_offset;
            for (int oh = oh_begin; oh < oh_end; ++oh, ih += stride_h) {
                int iw = ow_begin * stride_w - pad_left + w_offset;
                for (int ow = ow_begin; ow < ow_end; ++ow, iw += stride_w) {
                    const float* src_ptr = src + (ih * input_w + iw) * channels;
                    float* dst_ptr = dst + (oh * output_w + ow) * kernel_h * kernel_w * channels
                                    + dst_ky_offset + dst_kx_offset;
                    /* NHWC --> NHWRRC */
                    memcpy(dst_ptr, src_ptr, sizeof(float) * channels);
                }
            }
        }
    }
}

void aidget_im2col_nhwc_int8(int8_t* dst,
                        const int8_t* src,
                        int channels,
                        int output_h,
                        int output_w,
                        int input_h,
                        int input_w,
                        int kernel_h,
                        int kernel_w,
                        int pad_top,
                        int pad_bottom,
                        int pad_left,
                        int pad_right,
                        int stride_h,
                        int stride_w,
                        int dilation_h,
                        int dilation_w) {
    size_t vl;
    const int output_plane_size = output_h * output_w * kernel_h * kernel_w;
    memset(dst, 0, output_plane_size * channels * sizeof(int8_t));
    /* NHWC --> NHWRRC */
    for (int ky = 0, h_offset = 0; ky < kernel_h; ky++, h_offset += dilation_h) {
        int dst_ky_offset = ky * kernel_w * channels;
        for (int kx = 0, w_offset = 0; kx < kernel_w; kx++, w_offset += dilation_w) {
            int dst_kx_offset = kx * channels;
            int oh_begin = AIDGET_MAX(((pad_top - h_offset + stride_h - 1) / stride_h), 0);
            int oh_end =
                AIDGET_MIN(((input_h + pad_bottom - h_offset + stride_h - 1) / stride_h), output_h);
            oh_end = AIDGET_MAX(oh_begin, oh_end);
            int ow_begin = AIDGET_MAX(((pad_left - w_offset + stride_w - 1) / stride_w), 0);
            int ow_end =
                AIDGET_MIN(((input_w + pad_right - w_offset + stride_w - 1) / stride_w), output_w);
            ow_end = AIDGET_MAX(ow_begin, ow_end);
            int ih = oh_begin * stride_h - pad_top + h_offset;
            for (int oh = oh_begin; oh < oh_end; ++oh, ih += stride_h) {
                int iw = ow_begin * stride_w - pad_left + w_offset;
                for (int ow = ow_begin; ow < ow_end; ++ow, iw += stride_w) {
                    const int8_t* src_ptr = src + (ih * input_w + iw) * channels;
                    int8_t* dst_ptr = dst + (oh * output_w + ow) * kernel_h * kernel_w * channels
                                    + dst_ky_offset + dst_kx_offset;
                    /* NHWC --> NHWRRC */
                    memcpy(dst_ptr, src_ptr, sizeof(int8_t) * channels);
                }
            }
        }
    }
}


void aidget_im2col_nhwc_uint8(uint8_t* dst,
                        const uint8_t* src,
                        int channels,
                        int output_h,
                        int output_w,
                        int input_h,
                        int input_w,
                        int kernel_h,
                        int kernel_w,
                        int pad_top,
                        int pad_bottom,
                        int pad_left,
                        int pad_right,
                        int stride_h,
                        int stride_w,
                        int dilation_h,
                        int dilation_w) {
    size_t vl;
    const int output_plane_size = output_h * output_w * kernel_h * kernel_w;
    memset(dst, 0, output_plane_size * channels * sizeof(uint8_t));
    /* NHWC --> NHWRRC */
    for (int ky = 0, h_offset = 0; ky < kernel_h; ky++, h_offset += dilation_h) {
        int dst_ky_offset = ky * kernel_w * channels;
        for (int kx = 0, w_offset = 0; kx < kernel_w; kx++, w_offset += dilation_w) {
            int dst_kx_offset = kx * channels;
            int oh_begin = AIDGET_MAX(((pad_top - h_offset + stride_h - 1) / stride_h), 0);
            int oh_end =
                AIDGET_MIN(((input_h + pad_bottom - h_offset + stride_h - 1) / stride_h), output_h);
            oh_end = AIDGET_MAX(oh_begin, oh_end);
            int ow_begin = AIDGET_MAX(((pad_left - w_offset + stride_w - 1) / stride_w), 0);
            int ow_end =
                AIDGET_MIN(((input_w + pad_right - w_offset + stride_w - 1) / stride_w), output_w);
            ow_end = AIDGET_MAX(ow_begin, ow_end);
            int ih = oh_begin * stride_h - pad_top + h_offset;
            for (int oh = oh_begin; oh < oh_end; ++oh, ih += stride_h) {
                int iw = ow_begin * stride_w - pad_left + w_offset;
                for (int ow = ow_begin; ow < ow_end; ++ow, iw += stride_w) {
                    const uint8_t* src_ptr = src + (ih * input_w + iw) * channels;
                    uint8_t* dst_ptr = dst + (oh * output_w + ow) * kernel_h * kernel_w * channels
                                    + dst_ky_offset + dst_kx_offset;
                    /* NHWC --> NHWRRC */
                    memcpy(dst_ptr, src_ptr, sizeof(uint8_t) * channels);
                }
            }
        }
    }
}

#if !NEON_ENABLE
void aidget_gemm_trans_b_with_bias(int M, int N, int K, float* a, const float* b, float* c, const float* bias) {
    int i = 0;
#if AIDGET_GEMM_ROW2
    /* Keep four weight rows hot while traversing the input rows. No packing
     * buffer; each output retains bias-first, ascending-K accumulation. */
    if (M > 1) {
        for (int j = 0; j + 3 < N; j += 4) {
            for (i = 0; i + 1 < M; i += 2) {
                float s00 = bias ? bias[j] : 0.f, s01 = bias ? bias[j + 1] : 0.f;
                float s02 = bias ? bias[j + 2] : 0.f, s03 = bias ? bias[j + 3] : 0.f;
                float s10 = s00, s11 = s01, s12 = s02, s13 = s03;
                for (int k = 0; k < K; ++k) {
                    const float a0 = a[i * K + k], a1 = a[(i + 1) * K + k];
                    const float b0 = b[j * K + k], b1 = b[(j + 1) * K + k];
                    const float b2 = b[(j + 2) * K + k], b3 = b[(j + 3) * K + k];
                    s00 += a0 * b0; s01 += a0 * b1;
                    s02 += a0 * b2; s03 += a0 * b3;
                    s10 += a1 * b0; s11 += a1 * b1;
                    s12 += a1 * b2; s13 += a1 * b3;
                }
                c[i * N + j] = s00; c[i * N + j + 1] = s01;
                c[i * N + j + 2] = s02; c[i * N + j + 3] = s03;
                c[(i + 1) * N + j] = s10; c[(i + 1) * N + j + 1] = s11;
                c[(i + 1) * N + j + 2] = s12; c[(i + 1) * N + j + 3] = s13;
            }
        }
        const int paired_rows = M - M % 2;
        for (i = 0; i < paired_rows; ++i) {
            for (int j = N - N % 4; j < N; ++j) {
                float sum = bias ? bias[j] : 0.f;
                for (int k = 0; k < K; ++k) {
                    sum += a[i * K + k] * b[j * K + k];
                }
                c[i * N + j] = sum;
            }
        }
        i = paired_rows;
    }
#endif
    for (; i < M; ++i) {
        int j = 0;
#if AIDGET_OPT_SPEED
        /* Independent accumulators preserve each dot product's order, while
         * reusing the input load and exposing instruction-level parallelism. */
        for (; j + 3 < N; j += 4) {
            float s0 = bias ? bias[j] : 0, s1 = bias ? bias[j+1] : 0;
            float s2 = bias ? bias[j+2] : 0, s3 = bias ? bias[j+3] : 0;
            for (int k = 0; k < K; ++k) {
                float value = a[i*K+k];
                s0 += value * b[j*K+k];
                s1 += value * b[(j+1)*K+k];
                s2 += value * b[(j+2)*K+k];
                s3 += value * b[(j+3)*K+k];
            }
            c[i*N+j] = s0; c[i*N+j+1] = s1;
            c[i*N+j+2] = s2; c[i*N+j+3] = s3;
        }
#else
        /* Two rows share each input load while keeping the size path compact. */
        for (; j + 1 < N; j += 2) {
            float s0 = bias ? bias[j] : 0, s1 = bias ? bias[j + 1] : 0;
            for (int k = 0; k < K; ++k) {
                float value = a[i * K + k];
                s0 += value * b[j * K + k];
                s1 += value * b[(j + 1) * K + k];
            }
            c[i * N + j] = s0;
            c[i * N + j + 1] = s1;
        }
#endif
        for (; j < N; ++j) {
            float sum = bias == NULL ? 0 : bias[j];
            for (int k = 0; k < K; ++k) {
                sum += a[i*K+k] * b[j*K+k];
            }
            c[i*N+j] = sum;
        }
    }
}

void aidget_gemm_trans_b_with_bias_int8(int M, int N, int K, int8_t* a, int8_t* b, int32_t* c, int32_t* bias, int8_t input_zero_point) {
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            c[i*N+j] = bias == NULL? 0:bias[j];
            for (int k = 0; k < K; ++k) {
                c[i*N+j] += ((int32_t)a[i*K+k] - input_zero_point) * b[j*K+k];
            }
        }
    }
}
#else

#include "arm_neon.h"

void aidget_gemm_trans_b_with_bias(int M, int N, int K, float* a, const float* b, float* c, const float* bias) {
    int i, j, k;
    int ii, jj, kk;
    int T = 16;
    if (bias != NULL)
        for (int i = 0; i < M; ++i) {
            memcpy(c+i*N, bias, sizeof(float) * N);
        }
    else {
        memset(c, 0, sizeof(*c) * M*N);
    }
    for (i = 0; i < M; i += T) {
        for (j = 0; j < N; j += T) {
            for (k = 0; k < K; k += T) {
                for (ii = i; ii < AIDGET_MIN(i + T, M); ii++) {
                    for (jj = j; jj < AIDGET_MIN(j + T, N)-3; jj+=4) {
                        // float32x4_t vc = vld1q_f32(c + ii*N + jj);
                        for (kk = k; kk < AIDGET_MIN(k + T, K)-7; kk+=8) {
                            float32x4_t va0 = vld1q_f32(a + ii*K + kk);
                            float32x4_t vb00 = vld1q_f32(b + (jj+0)*K + kk);
                            float32x4_t vb10 = vld1q_f32(b + (jj+1)*K + kk);
                            float32x4_t vb20 = vld1q_f32(b + (jj+2)*K + kk);
                            float32x4_t vb30 = vld1q_f32(b + (jj+3)*K + kk);

                            float32x4_t va1 = vld1q_f32(a + ii*K + kk + 4);
                            float32x4_t vb01 = vld1q_f32(b + (jj+0)*K + kk + 4);
                            float32x4_t vb11 = vld1q_f32(b + (jj+1)*K + kk + 4);
                            float32x4_t vb21 = vld1q_f32(b + (jj+2)*K + kk + 4);
                            float32x4_t vb31 = vld1q_f32(b + (jj+3)*K + kk + 4);
                            
                            float32x4_t va0b0 = vmulq_f32(va0, vb00);
                            float32x4_t va0b1 = vmulq_f32(va0, vb10);
                            float32x4_t va0b2 = vmulq_f32(va0, vb20);
                            float32x4_t va0b3 = vmulq_f32(va0, vb30);

                            float32x4_t va1b0 = vfmaq_f32(va0b0, va1, vb01);
                            float32x4_t va1b1 = vfmaq_f32(va0b1, va1, vb11);
                            float32x4_t va1b2 = vfmaq_f32(va0b2, va1, vb21);
                            float32x4_t va1b3 = vfmaq_f32(va0b3, va1, vb31);

                            float32x4x2_t t0 = vuzpq_f32(va1b0, va1b1);
                            float32x4x2_t t1 = vuzpq_f32(va1b2, va1b3);
                            float32x4x2_t s0 = vuzpq_f32(t0.val[0], t1.val[0]);
                            float32x4x2_t s1 = vuzpq_f32(t0.val[1], t1.val[1]);

                            float32x4_t sum0 = vaddq_f32(s0.val[0], s1.val[0]);
                            float32x4_t sum1 = vaddq_f32(s0.val[1], s1.val[1]);
                            float32x4_t sum2 = vaddq_f32(sum0, sum1);

                            c[ii*N+(jj+0)] += vgetq_lane_f32(sum2, 0);
                            c[ii*N+(jj+1)] += vgetq_lane_f32(sum2, 1);
                            c[ii*N+(jj+2)] += vgetq_lane_f32(sum2, 2);
                            c[ii*N+(jj+3)] += vgetq_lane_f32(sum2, 3);
                            // vc = vaddq_f32(vc, sum2);
                        }
                        for (; kk < AIDGET_MIN(k + T, K); kk++) {
                            c[ii*N+(jj+0)] += a[ii*K+kk] * b[(jj+0)*K+kk];
                            c[ii*N+(jj+1)] += a[ii*K+kk] * b[(jj+1)*K+kk];
                            c[ii*N+(jj+2)] += a[ii*K+kk] * b[(jj+2)*K+kk];
                            c[ii*N+(jj+3)] += a[ii*K+kk] * b[(jj+3)*K+kk];
                        }
                        // vst1q_f32(c + ii*N + jj, vc);
                    }
                    for (; jj < AIDGET_MIN(j + T, N); jj++) {
                        for (kk = k; kk < AIDGET_MIN(k + T, K); kk++) {
                            c[ii*N+jj] += a[ii*K+kk] * b[jj*K+kk];
                        }
                    }
                }
            }
        }
    }
}

void aidget_gemm_trans_b_with_bias_int8(int M, int N, int K, int8_t* a, int8_t* b, int32_t* c, int32_t* bias, int8_t input_zero_point) {
    int i, j, k;
    int ii, jj, kk;
    int T = 16;
    if (bias != NULL)
        for (int i = 0; i < M; ++i) {
            memcpy(c+i*N, bias, sizeof(int32_t) * N);
        }
    else {
        memset(c, 0, sizeof(*c) * M*N);
    }
    int8x8_t vzp = vdup_n_s8(input_zero_point);
    for (i = 0; i < M; i += T) {
        for (j = 0; j < N; j += T) {
            for (k = 0; k < K; k += T) {
                for (ii = i; ii < AIDGET_MIN(i + T, M); ii++) {
                    for (jj = j; jj < AIDGET_MIN(j + T, N)-3; jj+=4) {
                        for (kk = k; kk < AIDGET_MIN(k + T, K)-7; kk+=8) {
                            int8x8_t va = vld1_s8(a + ii*K + kk);
                            int16x8_t vla = vsubl_s8(va, vzp);         // Widening subtraction: 16x8 = 8x8 - 8x8.
                            
                            int8x8_t vb0 = vld1_s8(b + (jj+0)*K + kk);
                            int8x8_t vb1 = vld1_s8(b + (jj+1)*K + kk);
                            int8x8_t vb2 = vld1_s8(b + (jj+2)*K + kk);
                            int8x8_t vb3 = vld1_s8(b + (jj+3)*K + kk);
                            int16x8_t vlb0 = vmovl_s8(vb0);    // Widen 8x8 to 16x8.
                            int16x8_t vlb1 = vmovl_s8(vb1);
                            int16x8_t vlb2 = vmovl_s8(vb2);
                            int16x8_t vlb3 = vmovl_s8(vb3);

                            int16x4_t vlal = vget_low_s16(vla);  // Split into low and high 16x4 halves.
                            int16x4_t vlah = vget_high_s16(vla);

                            int16x4_t vlb0l = vget_low_s16(vlb0);
                            int16x4_t vlb0h = vget_high_s16(vlb0);
                            int16x4_t vlb1l = vget_low_s16(vlb1);
                            int16x4_t vlb1h = vget_high_s16(vlb1);
                            int16x4_t vlb2l = vget_low_s16(vlb2);
                            int16x4_t vlb2h = vget_high_s16(vlb2);
                            int16x4_t vlb3l = vget_low_s16(vlb3);
                            int16x4_t vlb3h = vget_high_s16(vlb3);

                            int32x4_t vc0l = vmull_s16(vlal, vlb0l);  // Widening multiply: 32x4 = 16x4 x 16x4.
                            int32x4_t vc0  = vmlal_s16(vc0l, vlah, vlb0h); // Accumulate products from both four-element halves.
                            int32x4_t vc1l = vmull_s16(vlal, vlb1l);
                            int32x4_t vc1  = vmlal_s16(vc1l, vlah, vlb1h);
                            int32x4_t vc2l = vmull_s16(vlal, vlb2l);
                            int32x4_t vc2  = vmlal_s16(vc2l, vlah, vlb2h);
                            int32x4_t vc3l = vmull_s16(vlal, vlb3l);
                            int32x4_t vc3  = vmlal_s16(vc3l, vlah, vlb3h);

                            int32x4x2_t t0 = vuzpq_s32(vc0, vc1);
                            int32x4x2_t t1 = vuzpq_s32(vc2, vc3);
                            int32x4x2_t s0 = vuzpq_s32(t0.val[0], t1.val[0]);
                            int32x4x2_t s1 = vuzpq_s32(t0.val[1], t1.val[1]);

                            int32x4_t sum0 = vaddq_s32(s0.val[0], s1.val[0]);
                            int32x4_t sum1 = vaddq_s32(s0.val[1], s1.val[1]);
                            int32x4_t sum2 = vaddq_s32(sum0, sum1);

                            c[ii*N+(jj+0)] += vgetq_lane_s32(sum2, 0);
                            c[ii*N+(jj+1)] += vgetq_lane_s32(sum2, 1);
                            c[ii*N+(jj+2)] += vgetq_lane_s32(sum2, 2);
                            c[ii*N+(jj+3)] += vgetq_lane_s32(sum2, 3);
                        }
                        for (; kk < AIDGET_MIN(k + T, K); kk++) {
                            const int32_t value = (int32_t)a[ii*K+kk] - input_zero_point;
                            for (int lane = 0; lane < 4; ++lane) {
                                c[ii*N+jj+lane] += value * b[(jj+lane)*K+kk];
                            }
                        }
                    }
                    for (; jj < AIDGET_MIN(j + T, N); jj++) {
                        for (kk = k; kk < AIDGET_MIN(k + T, K); kk++) {
                            c[ii*N+jj] += (int32_t)(a[ii*K+kk] - input_zero_point) * b[jj*K+kk];
                        }
                    }
                }
            }
        }
    }
}
#endif
