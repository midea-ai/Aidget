/*
 * Copyright (c) 2023-2026 Midea.
 * SPDX-License-Identifier: Apache-2.0
 */

/* fully_connected: operator implementation. */

#include <float.h>
#include "aidget.h"

int aidget_fully_connected(aidget_fully_connected_config_t *configs) {
    AIDGET_TIMER_BEGIN();

    aidget_tensor_t *input_tensor = configs->input;
    aidget_tensor_t *output_tensor = configs->output;
    float *input_ptr = (float *)input_tensor->p_tensor;
    float *output_ptr = (float *)output_tensor->p_tensor;
    bool has_bias = configs->has_bias;

    int *input_shape = input_tensor->tensor_shape;
    const int batches = input_shape[0] * input_shape[1] * input_shape[2] * input_shape[3] / configs->input_nodes;
    const int input_nodes = configs->input_nodes;
    const int output_nodes = configs->output_nodes;
    float *weight_ptr;
    float *bias_ptr;
    if (has_bias) {
        bias_ptr = (float *)configs->p_weight;
        weight_ptr = (float *)configs->p_weight + output_nodes;
    } else {
        bias_ptr = NULL;
        weight_ptr = (float *)configs->p_weight;
    }
    int mc = batches;
    int nc = output_nodes;
    int kc = input_nodes;

    bool reordering = configs->reordering;
    /* Standard output-major weights; bias precedes weights when present. */
    if (reordering == false) {
        aidget_gemm_trans_b_with_bias(mc, nc, kc, input_ptr, weight_ptr, output_ptr, bias_ptr);
        if (configs->activation == 1) { //Relu
            for (int i = 0; i < batches * output_nodes; ++i) {
                if (output_ptr[i] < 0) {
                    output_ptr[i] = 0;
                }
            }
        }
    } else { /* Packed blocks contain 8 bias lanes followed by input_nodes x 8 weights. */

        bias_ptr = (float *)configs->p_weight;
        weight_ptr = (float *)configs->p_weight + 8;
        for (int n = 0; n < nc; n += 8) {
            const uint32_t nb = AIDGET_MIN(nc - n, 8);
            for (int j = 0; j < nb; ++j) {
                for (int m = 0; m < mc; ++m) {
                    output_ptr[m * nc + n + j] = bias_ptr[j];
                    for (int k = 0; k < kc; ++k) {
                        output_ptr[m * nc + n + j] += input_ptr[m * kc + k] * weight_ptr[k * 8 + j];
                    }
                }
            }
            bias_ptr += kc * 8 + 8;
            weight_ptr += kc * 8 + 8;
        }
        if (configs->activation == 1) { //Relu
            for (int i = 0; i < batches * output_nodes; ++i) {
                if (output_ptr[i] < 0) {
                    output_ptr[i] = 0;
                }
            }
        }
    }

    AIDGET_TIMER_END(configs->identifier, "fully_connected");

    AIDGET_DUMP_TENSOR_F32(configs->identifier, "fully_connected", configs->output);
    return 0;
}
