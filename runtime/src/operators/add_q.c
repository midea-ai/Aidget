/*
 * Copyright (c) 2023-2026 Midea.
 * SPDX-License-Identifier: Apache-2.0
 */

/* add_q: operator implementation. */

/**
 * @brief  int8 add layer function
 * @param  *configs: Pointer to configs
 * @return The function returns 0
 */
#include <math.h>
#include "aidget.h"
#if AIDGET_ESP_NN
#include "esp_nn.h"
#endif
#if AIDGET_CMSIS_NN
#include "arm_nnfunctions.h"
#endif

typedef struct {
    int left_shift;
    int input_0_zero_point;
    int input_1_zero_point;
    int output_zero_point;
    int32_t input_0_multiplier;
    int input_0_shift;
    int32_t input_1_multiplier;
    int input_1_shift;
    int32_t output_multiplier;
    int output_shift;
    int32_t activation_min;
    int32_t activation_max;
} aidget_add_q_params_t;

static int8_t aidget_add_q_element(int8_t input_0, int8_t input_1, const aidget_add_q_params_t *params) {
    const int32_t shifted_input_0 = ((int32_t)input_0 - params->input_0_zero_point) * (1 << params->left_shift);
    const int32_t shifted_input_1 = ((int32_t)input_1 - params->input_1_zero_point) * (1 << params->left_shift);
    const int32_t scaled_input_0 =
        aidget_multiply_by_quantized_multiplier(shifted_input_0, params->input_0_multiplier, params->input_0_shift);
    const int32_t scaled_input_1 =
        aidget_multiply_by_quantized_multiplier(shifted_input_1, params->input_1_multiplier, params->input_1_shift);
    int32_t output = aidget_multiply_by_quantized_multiplier(
                         scaled_input_0 + scaled_input_1, params->output_multiplier, params->output_shift) +
                     params->output_zero_point;
    output = AIDGET_MAX(output, params->activation_min);
    output = AIDGET_MIN(output, params->activation_max);
    return (int8_t)output;
}

int aidget_add_q(aidget_add_q_config_t *configs) {
    AIDGET_TIMER_BEGIN();

#ifdef DYNAMIC_INPUT
    //shape adjustment for dynamic input
    configs->output->tensor_shape[1] = configs->input[0]->tensor_shape[1];
    configs->output->tensor_shape[2] = configs->input[0]->tensor_shape[2];
#endif

    aidget_tensor_q_t *input_0_tensor = configs->input[0];
    aidget_tensor_q_t *input_1_tensor = configs->input[1];
    aidget_tensor_q_t *output_tensor = configs->output;

    int8_t *input_0 = (int8_t *)input_0_tensor->p_tensor;
    int8_t *input_1 = (int8_t *)input_1_tensor->p_tensor;
    int8_t *output = (int8_t *)output_tensor->p_tensor;
    int input_0_length = aidget_get_tensor_q_length(input_0_tensor);
    int input_1_length = aidget_get_tensor_q_length(input_1_tensor);
    int output_length = aidget_get_tensor_q_length(output_tensor);
    const double input_0_scale = input_0_tensor->scale;
    const double input_1_scale = input_1_tensor->scale;
    const double output_scale = output_tensor->scale;
    const double max_input_scale = input_0_scale > input_1_scale ? input_0_scale : input_1_scale;
    const double twice_max_input_scale = 2.0 * max_input_scale;

    aidget_add_q_params_t params = {
        .left_shift = 20,
        .input_0_zero_point = input_0_tensor->zero_point,
        .input_1_zero_point = input_1_tensor->zero_point,
        .output_zero_point = output_tensor->zero_point,
        .activation_min = -128,
        .activation_max = 127,
    };
    aidget_calculate_quantized_multiplier_and_shift(
        input_0_scale / twice_max_input_scale, &params.input_0_multiplier, &params.input_0_shift);
    aidget_calculate_quantized_multiplier_and_shift(
        input_1_scale / twice_max_input_scale, &params.input_1_multiplier, &params.input_1_shift);
    aidget_calculate_quantized_multiplier_and_shift(
        twice_max_input_scale / ((1 << params.left_shift) * output_scale), &params.output_multiplier,
        &params.output_shift);

    if (configs->activation == 1) { // ReLU
        params.activation_min = AIDGET_MAX(params.activation_min, params.output_zero_point);
    } else if (configs->activation == 2) { // ReLU_N1_TO_1
        params.activation_min =
            AIDGET_MAX(params.activation_min, (int32_t)round(-1.0 / output_scale) + params.output_zero_point);
        params.activation_max =
            AIDGET_MIN(params.activation_max, (int32_t)round(1.0 / output_scale) + params.output_zero_point);
    } else if (configs->activation == 3) { // ReLU6
        params.activation_min = AIDGET_MAX(params.activation_min, params.output_zero_point);
        params.activation_max =
            AIDGET_MIN(params.activation_max, (int32_t)round(6.0 / output_scale) + params.output_zero_point);
    } else if (configs->activation != 0) {
        AIDGET_LOGE("[%d]add_q activation[%d] to do\n", configs->identifier, configs->activation);
    }

#if AIDGET_ESP_NN
    if (input_0_length == output_length && input_1_length == output_length) {
        esp_nn_add_elementwise_s8(
            input_0, input_1, -params.input_0_zero_point, -params.input_1_zero_point, params.input_0_multiplier,
            params.input_1_multiplier, params.input_0_shift, params.input_1_shift, params.left_shift, output,
            params.output_zero_point, params.output_multiplier, params.output_shift, params.activation_min,
            params.activation_max, output_length);
        goto completed;
    }
#endif
#if AIDGET_CMSIS_NN
    if (input_0_length == output_length && input_1_length == output_length) {
        int status = arm_elementwise_add_s8(
            input_0, input_1, -params.input_0_zero_point, params.input_0_multiplier, params.input_0_shift,
            -params.input_1_zero_point, params.input_1_multiplier, params.input_1_shift, params.left_shift, output,
            params.output_zero_point, params.output_multiplier, params.output_shift, params.activation_min,
            params.activation_max, output_length);
        if (status) {
            return status;
        }
        goto completed;
    }
#endif
    if (input_0_length == input_1_length) {
        for (int i = 0; i < output_length; i++) {
            output[i] = aidget_add_q_element(input_0[i], input_1[i], &params);
        }
    } else if (input_1_length == 1) {
        for (int i = 0; i < input_0_length; i++) {
            output[i] = aidget_add_q_element(input_0[i], input_1[0], &params);
        }
    } else if (input_0_tensor->tensor_shape[3] == input_1_tensor->tensor_shape[3]) {
        int loop_length =
            input_0_tensor->tensor_shape[0] * input_0_tensor->tensor_shape[1] * input_0_tensor->tensor_shape[2];
        int share_length = input_0_tensor->tensor_shape[3];
        for (int i = 0; i < loop_length; i++) {
            for (int j = 0; j < share_length; j++) {
                output[i * share_length + j] = aidget_add_q_element(input_0[i * share_length + j], input_1[j], &params);
            }
        }
    } else {
        int loop_length =
            input_0_tensor->tensor_shape[0] * input_0_tensor->tensor_shape[1] * input_0_tensor->tensor_shape[2];
        int share_length = input_0_tensor->tensor_shape[3];
        for (int i = 0; i < loop_length; i++) {
            for (int j = 0; j < share_length; j++) {
                output[i * share_length + j] = aidget_add_q_element(input_0[i * share_length + j], input_1[i], &params);
            }
        }
    }

#if AIDGET_CMSIS_NN || AIDGET_ESP_NN
completed:
#endif
    AIDGET_TIMER_END_FLOPS(configs->identifier, "add_q", input_0_length);
    AIDGET_DUMP_TENSOR_I8(configs->identifier, "add_q", configs->output);
    return 0;
}
