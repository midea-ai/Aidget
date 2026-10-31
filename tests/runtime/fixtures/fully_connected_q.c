/*
 * Copyright (c) 2023-2026 Midea.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <assert.h>
#include <stdint.h>
#include <string.h>
#include "aidget.h"

int main(void) {
    int8_t input[3 * 32769], output[3 * 9 + 2];
    _Alignas(16) unsigned char params[9 * sizeof(int32_t) + 9 * 32769];
    const int widths[] = {1, 3, 8, 17, 64, 65, 32768, 32769};
    const int zeros[] = {-128, -17, 0, 127};
    for (int kcase = 0; kcase < 8; ++kcase)
    for (int n = 1; n <= 9; ++n)
    for (int bias = 0; bias < 2; ++bias)
    for (int relu = 0; relu < 2; ++relu)
    for (int z = 0; z < 4; ++z) {
        int k = widths[kcase];
        int32_t *biases = (int32_t *)params;
        int8_t *weights = (int8_t *)(params + (bias ? n * sizeof(int32_t) : 0));
        if (bias) for (int o = 0; o < n; ++o) biases[o] = o * 97 - 211;
        for (int i = 0; i < n*k; ++i) weights[i] = (i * 31 % 255) - 128;
        for (int i = 0; i < 3*k; ++i) input[i] = (i * 17 % 255) - 128;
        memset(output, 0x55, sizeof(output));
        aidget_tensor_q_t in = {.p_tensor=input, .tensor_shape={3,1,1,k}, .zero_point=zeros[z], .scale=0.125f};
        aidget_tensor_q_t out = {.p_tensor=output+1, .tensor_shape={3,1,1,n}, .zero_point=-3, .scale=1.0f};
        aidget_fully_connected_q_config_t config = {.input=&in, .output=&out,
            .p_weight=params, .input_nodes=k, .output_nodes=n, .weight_scale=0.125f,
            .scale_factor=1073741824, .scale_shift=-5, .has_bias=bias, .activation=relu};
        assert(aidget_fully_connected_q(&config) == 0);
        for (int b = 0; b < 3; ++b) for (int o = 0; o < n; ++o) {
            int32_t sum = bias ? biases[o] : 0;
            for (int i = 0; i < k; ++i) sum += (input[b*k+i]-zeros[z])*weights[o*k+i];
#ifdef USE_TENSORFLOW_ROUNDING
            int32_t value = aidget_multiply_by_quantized_multiplier(sum, 1073741824, -5)-3;
            if (relu && value < -3) value = -3;
            if (value < -128) value = -128;
            if (value > 127) value = 127;
#else
            float value_f = sum * 0.015625f;
            if (relu && value_f < 0) value_f = 0;
            int32_t value = aidget_convert_float_to_int8(value_f-3);
#endif
            assert(output[1+b*n+o] == value);
        }
        assert(output[0] == 0x55 && output[1+3*n] == 0x55);
    }
}
