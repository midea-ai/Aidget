/*
 * Copyright (c) 2023-2026 Midea.
 * SPDX-License-Identifier: Apache-2.0
 */

/* batch_matmul: operator implementation. */

#include "aidget.h"

int aidget_batch_matmul(aidget_batch_matmul_config_t *configs) {
    AIDGET_TIMER_BEGIN();

    aidget_tensor_t *input_0_tensor = configs->input[0];
    aidget_tensor_t *input_1_tensor = configs->input[1];
    aidget_tensor_t *output_tensor = configs->output;

    float *input_0 = (float *)input_0_tensor->p_tensor;
    float *input_1 = (float *)input_1_tensor->p_tensor;
    float *output = (float *)output_tensor->p_tensor;

    int batch_num = input_0_tensor->tensor_shape[0] * input_0_tensor->tensor_shape[1];
    int matrix_m = input_0_tensor->tensor_shape[2];
    int matrix_k = input_0_tensor->tensor_shape[3];
    int matrix_n = input_1_tensor->tensor_shape[3];

#ifdef DYNAMIC_INPUT
    int matrix_n_update = 0;
    if (configs->input_1_is_weight == 1) {
        matrix_n_update = matrix_m;
        configs->output->tensor_shape[3] = input_0_tensor->tensor_shape[2];
    } else {
        matrix_n_update = matrix_n;
        configs->output->tensor_shape[3] = input_1_tensor->tensor_shape[3];
    }
    configs->output->tensor_shape[2] = input_0_tensor->tensor_shape[2];

    for (int batch = 0; batch < batch_num; batch++) {
        for (int m = 0; m < matrix_m; m++) {
            for (int n = 0; n < matrix_n_update; n++) {
                float output_temp = 0.f;
                for (int k = 0; k < matrix_k; k++) {
                    output_temp += input_0[m * matrix_k + k] * input_1[k * matrix_n + n];
                }
                output[m * matrix_n_update + n] = output_temp;
            }
        }
        input_0 += matrix_m * matrix_k;
        input_1 += matrix_k * matrix_n;
        output += matrix_m * matrix_n_update;
    }
#else
    const int *as = input_0_tensor->tensor_shape;
    const int *bs = input_1_tensor->tensor_shape;
    const int *os = output_tensor->tensor_shape;
    matrix_m = configs->adj_x ? as[3] : as[2];
    matrix_k = configs->adj_x ? as[2] : as[3];
    matrix_n = configs->adj_y ? bs[2] : bs[3];
    for (int b0 = 0; b0 < os[0]; ++b0) {
        for (int b1 = 0; b1 < os[1]; ++b1) {
            float *a = input_0 + ((as[0] == 1 ? 0 : b0) * as[1] + (as[1] == 1 ? 0 : b1)) * as[2] * as[3];
            float *b = input_1 + ((bs[0] == 1 ? 0 : b0) * bs[1] + (bs[1] == 1 ? 0 : b1)) * bs[2] * bs[3];
            if (!configs->adj_x && configs->adj_y) {
                aidget_gemm_trans_b_with_bias(matrix_m, matrix_n, matrix_k, a, b, output, NULL);
            } else if (!configs->adj_x && !configs->adj_y) {
                for (int m = 0; m < matrix_m; ++m) {
                    int n = 0;
#if AIDGET_MATMUL_BLOCK4
                    /* Reuse A across adjacent columns, without packing B or allocating scratch.
                     * Each accumulator retains the original ascending-K reduction order. */
                    for (; n + 3 < matrix_n; n += 4) {
                        float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
                        const float *bp = b + n;
                        for (int k = 0; k < matrix_k; ++k, bp += matrix_n) {
                            const float av = a[m * matrix_k + k];
                            s0 += av * bp[0];
                            s1 += av * bp[1];
                            s2 += av * bp[2];
                            s3 += av * bp[3];
                        }
                        output[m * matrix_n + n] = s0;
                        output[m * matrix_n + n + 1] = s1;
                        output[m * matrix_n + n + 2] = s2;
                        output[m * matrix_n + n + 3] = s3;
                    }
#endif
                    for (; n < matrix_n; ++n) {
                        float sum = 0.f;
                        for (int k = 0; k < matrix_k; ++k) {
                            sum += a[m * matrix_k + k] * b[k * matrix_n + n];
                        }
                        output[m * matrix_n + n] = sum;
                    }
                }
            } else {
                for (int m = 0; m < matrix_m; ++m) {
                    for (int n = 0; n < matrix_n; ++n) {
                        float sum = 0.f;
                        for (int k = 0; k < matrix_k; ++k) {
                            sum += a[k * matrix_m + m] * b[configs->adj_y ? n * matrix_k + k : k * matrix_n + n];
                        }
                        output[m * matrix_n + n] = sum;
                    }
                }
            }
            output += matrix_m * matrix_n;
        }
    }
#endif

    AIDGET_TIMER_END(configs->identifier, "batch_matmul");

    AIDGET_DUMP_TENSOR_F32(configs->identifier, "batch_matmul", configs->output);
    return 0;
}
