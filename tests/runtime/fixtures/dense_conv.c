/*
 * Copyright (c) 2023-2026 Midea.
 * SPDX-License-Identifier: Apache-2.0
 */

/* Reference checks for batches, packed tails, bias, activation and padding. */
#include <assert.h>
#include <math.h>
#include "aidget.h"

static void check_dense(void) {
    enum { B = 2, K = 5, N = 9, PACKED = 2 * (K + 1) * 8 };
    float input[B * K], weights[N * K], bias[N], plain[N * (K + 1)], packed[PACKED];
    float guarded[B * N + 2];
    for (int i = 0; i < B * K; ++i) input[i] = (i - 4) / 4.f;
    for (int i = 0; i < N * K; ++i) weights[i] = (i % 7 - 3) / 8.f;
    for (int i = 0; i < N; ++i) bias[i] = (i - 4) / 4.f;
    aidget_tensor_t in = {0, {B, 1, 1, K}, input};
    aidget_tensor_t out = {1, {B, 1, 1, N}, guarded + 1};
    aidget_fully_connected_config_t config = {0};
    config.input = &in;
    config.output = &out;
    config.input_nodes = K;
    config.output_nodes = N;
    for (int has_bias = 0; has_bias <= 1; ++has_bias) {
        for (int relu = 0; relu <= 1; ++relu) {
            for (int reorder = 0; reorder <= 1; ++reorder) {
                for (int i = 0; i < PACKED; ++i) packed[i] = 0;
                for (int n = 0; n < N; ++n) {
                    if (has_bias) plain[n] = bias[n];
                    int block = (n / 8) * (K + 1) * 8;
                    packed[block + n % 8] = has_bias ? bias[n] : 0;
                    for (int k = 0; k < K; ++k) {
                        plain[has_bias * N + n * K + k] = weights[n * K + k];
                        packed[block + 8 + k * 8 + n % 8] = weights[n * K + k];
                    }
                }
                config.has_bias = has_bias;
                config.activation = relu;
                config.reordering = reorder;
                config.p_weight = reorder ? packed : plain;
                guarded[0] = guarded[B * N + 1] = 12345.f;
                assert(aidget_fully_connected(&config) == 0);
                for (int b = 0; b < B; ++b) {
                    for (int n = 0; n < N; ++n) {
                        float expected = has_bias ? bias[n] : 0;
                        for (int k = 0; k < K; ++k)
                            expected += input[b * K + k] * weights[n * K + k];
                        if (relu && expected < 0) expected = 0;
                        assert(fabsf(guarded[1 + b * N + n] - expected) < 1.e-6f);
                    }
                }
                assert(guarded[0] == 12345.f && guarded[B * N + 1] == 12345.f);
            }
        }
    }
}

static void check_conv(void) {
    enum { B = 2, H = 4, W = 4, C = 2, N = 3, KH = 2, KW = 2, OH = 5, OW = 5,
           K = KH * KW * C, OUT = B * OH * OW * N, SCRATCH = 4 * K };
    float input[B * H * W * C], weights[N * K], bias[N], params[N * (K + 1)];
    float guarded[OUT + 2], scratch[SCRATCH + 2];
    for (int i = 0; i < B * H * W * C; ++i) input[i] = (i % 11 - 5) / 4.f;
    for (int i = 0; i < N * K; ++i) weights[i] = (i % 7 - 3) / 8.f;
    for (int i = 0; i < N; ++i) bias[i] = i * 4.f;
    aidget_tensor_t in = {0, {B, H, W, C}, input};
    aidget_tensor_t out = {1, {B, OH, OW, N}, guarded + 1};
    aidget_conv_2d_config_t config = {0};
    config.input = &in;
    config.output = &out;
    config.p_weight = params;
    config.p_temp_buffer = scratch + 1;
    config.filter_size = (aidget_matrix_t){KH, KW};
    config.stride_size = config.dilation_size = config.padding_size = (aidget_matrix_t){1, 1};
    const int activations[] = {0, 1, 3};
    for (int has_bias = 0; has_bias <= 1; ++has_bias) {
        for (int a = 0; a < 3; ++a) {
            config.has_bias = has_bias;
            config.activation = activations[a];
            for (int n = 0; n < N; ++n) if (has_bias) params[n] = bias[n];
            for (int i = 0; i < N * K; ++i) params[has_bias * N + i] = weights[i];
            guarded[0] = guarded[OUT + 1] = scratch[0] = scratch[SCRATCH + 1] = 12345.f;
            assert(aidget_conv_2d(&config) == 0);
            for (int b = 0; b < B; ++b) {
                for (int y = 0; y < OH; ++y) {
                    for (int x = 0; x < OW; ++x) {
                        for (int n = 0; n < N; ++n) {
                            float expected = has_bias ? bias[n] : 0;
                            for (int ky = 0; ky < KH; ++ky) {
                                for (int kx = 0; kx < KW; ++kx) {
                                    int iy = y + ky - 1, ix = x + kx - 1;
                                    if (iy < 0 || iy >= H || ix < 0 || ix >= W) continue;
                                    for (int c = 0; c < C; ++c)
                                        expected += input[((b * H + iy) * W + ix) * C + c] *
                                                    weights[((n * KH + ky) * KW + kx) * C + c];
                                }
                            }
                            if (config.activation && expected < 0) expected = 0;
                            if (config.activation == 3 && expected > 6) expected = 6;
                            assert(fabsf(guarded[1 + ((b * OH + y) * OW + x) * N + n] - expected) < 1.e-6f);
                        }
                    }
                }
            }
            assert(guarded[0] == 12345.f && guarded[OUT + 1] == 12345.f);
            assert(scratch[0] == 12345.f && scratch[SCRATCH + 1] == 12345.f);
        }
    }
}

int main(void) {
    check_dense();
    check_conv();
    return 0;
}
