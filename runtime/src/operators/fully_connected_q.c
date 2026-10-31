/*
 * Copyright (c) 2023-2026 Midea.
 * SPDX-License-Identifier: Apache-2.0
 */

/* fully_connected_q: operator implementation. */

#include "aidget.h"
#include "aidget_cmsis_nn.h"
#include "aidget_esp_nn.h"

int aidget_fully_connected_q(aidget_fully_connected_q_config_t *configs) {
    AIDGET_TIMER_BEGIN();
#if AIDGET_ESP_NN
    int esp_status = aidget_esp_nn_fully_connected_q(configs);
    if (esp_status < 0) {
        return esp_status;
    }
    if (esp_status == 0) {
        goto completed;
    }
#endif
#if AIDGET_CMSIS_NN
    int backend_status = aidget_cmsis_fully_connected_q(configs);
    if (backend_status < 0) {
        return backend_status;
    }
    if (backend_status == 0) {
        goto completed;
    }
#endif
#ifdef DYNAMIC_INPUT
    //shape adjustment for dynamic input
    configs->output->tensor_shape[2] = configs->input->tensor_shape[2];
#endif

    aidget_tensor_q_t *input_tensor = configs->input;
    aidget_tensor_q_t *output_tensor = configs->output;
    int *input_shape = input_tensor->tensor_shape;
    int mc = input_shape[0] * input_shape[1] * input_shape[2] * input_shape[3] / configs->input_nodes;
    int kc = configs->input_nodes;
    int nc = configs->output_nodes;

    int8_t *input_ptr = (int8_t *)input_tensor->p_tensor;
    int8_t *output_ptr = (int8_t *)output_tensor->p_tensor;
    bool has_bias = configs->has_bias;
    int8_t *weight_ptr;
    int32_t *bias_ptr;

    int input_zero_point = input_tensor->zero_point;
    int output_zero_point = output_tensor->zero_point;
    float input_scale = input_tensor->scale;
    float weight_scale = configs->weight_scale;
    float output_scale = output_tensor->scale;
    int32_t scale_factor = configs->scale_factor;
    int scale_shift = configs->scale_shift;
    int8_t activation_type = configs->activation;

    bool reordering = configs->reordering;
    if (reordering == false) {
        if (has_bias) {
            bias_ptr = (int32_t *)configs->p_weight;
            weight_ptr = (int8_t *)configs->p_weight + nc * sizeof(int32_t);
        } else {
            bias_ptr = NULL;
            weight_ptr = (int8_t *)configs->p_weight;
        }
        //version: naive
        float scale = input_scale * weight_scale / output_scale;
        for (int batch = 0; batch < mc; ++batch) {
            const int8_t *input_ptr_b = input_ptr + batch * kc;
            int8_t *output_ptr_b = output_ptr + batch * nc;

            for (int o_n = 0; o_n < nc; ++o_n) {
                int32_t acc = 0;
                const int8_t *weight_ptr_o = weight_ptr + o_n * kc;

#if AIDGET_OPT_SPEED
                /* Separate narrow signed products from input-offset correction.
                 * Bound K so both reductions and their correction fit int32. */
                if (kc <= 32768) {
                    int32_t weight_sum = 0;
                    for (int i_n = 0; i_n < kc; ++i_n) {
                        acc += input_ptr_b[i_n] * weight_ptr_o[i_n];
                        weight_sum += weight_ptr_o[i_n];
                    }
                    acc -= input_zero_point * weight_sum;
                } else
#endif
                {
                    for (int i_n = 0; i_n < kc; ++i_n) {
                        acc += (input_ptr_b[i_n] - input_zero_point) * weight_ptr_o[i_n];
                    }
                }

                if (bias_ptr) {
                    acc += bias_ptr[o_n];
                }
#ifdef USE_TENSORFLOW_ROUNDING
                acc = aidget_multiply_by_quantized_multiplier(acc, scale_factor, scale_shift);
                acc += output_zero_point;
                if (activation_type == 1) { // ReLU
                    if (acc < output_zero_point) {
                        acc = output_zero_point;
                    }
                } else if (activation_type != 0) {
                    AIDGET_LOGI("Unsupported activation type: %d\n", activation_type);
                }
                if (acc < -128) {
                    acc = -128;
                } else if (acc > 127) {
                    acc = 127;
                }
                output_ptr_b[o_n] = (uint8_t)acc;
#else
                // Traditional computing methods
                float output_temp = acc * scale;
                if (activation_type == 1) { // ReLU
                    if (output_temp < 0) {
                        output_temp = 0;
                    }
                } else if (activation_type != 0) {
                    AIDGET_LOGI("Unsupported activation type: %d\n", activation_type);
                }
                output_ptr_b[o_n] = aidget_convert_float_to_int8(output_temp + output_zero_point);
#endif
            }
        }
    } else { //reordering == true
        weight_ptr = (int8_t *)configs->p_weight;
        int mr = 1;
        int nr = 8;
        struct {
            int16_t output_zero_point;
            int8_t output_min;
            int8_t output_max;
        } params;

        params.output_zero_point = output_zero_point;
        if (activation_type == 1) { // ReLU
            params.output_min = output_zero_point;
            params.output_max = 127;
        } else {
            params.output_min = -128;
            params.output_max = 127;
        }
        for (uint32_t m = 0; m < mc; m += mr) {
            for (uint32_t n = 0; n < nc; n += nr) {
                int32_t *bias = (int32_t *)(weight_ptr + n * (kc + 2 * sizeof(int32_t)));
                int8_t *weight = (int8_t *)(weight_ptr + n * (kc + 2 * sizeof(int32_t)) + 8 * sizeof(int32_t));
                float *scale = (float *)(weight_ptr + n * (kc + 2 * sizeof(int32_t)) + 8 * sizeof(int32_t) + 8 * kc);
                const uint32_t nb = AIDGET_MIN(nc - n, nr);
                for (int nn = 0; nn < nb; ++nn) {
                    int32_t temp = bias[nn];
                    for (int k = 0; k < kc; k += 8) {
                        const int tail = AIDGET_MIN(8, kc - k);
                        for (int kk = 0; kk < tail; ++kk) {
                            temp += input_ptr[m * kc + k + kk] * weight[k * 8 + nn * tail + kk];
                        }
                    }
                    output_ptr[m * nc + n + nn] =
                        aidget_convert_float_to_int8(temp * scale[nn] + params.output_zero_point);
                    if (output_ptr[m * nc + n + nn] >= params.output_max) {
                        output_ptr[m * nc + n + nn] = params.output_max;
                    }
                    if (output_ptr[m * nc + n + nn] <= params.output_min) {
                        output_ptr[m * nc + n + nn] = params.output_min;
                    }
                }
            }
        }
    }

#if AIDGET_CMSIS_NN || AIDGET_ESP_NN
completed:
#endif
    AIDGET_TIMER_END(configs->identifier, "fully_connected q");

    AIDGET_DUMP_TENSOR_I8(configs->identifier, "fully_connected_q", configs->output);
    return 0;
}
