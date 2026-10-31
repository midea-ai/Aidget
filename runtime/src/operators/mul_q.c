/*
 * Copyright (c) 2023-2026 Midea.
 * SPDX-License-Identifier: Apache-2.0
 */

/* mul_q: operator implementation. */

/**
 * @brief  int8 mul layer function
 * @param  *configs: Pointer to configs
 * @return The function returns 0
 */
#include "aidget.h"
#if AIDGET_CMSIS_NN
#include "arm_nnfunctions.h"
#endif

int aidget_mul_q(aidget_mul_q_config_t *configs) {
    AIDGET_TIMER_BEGIN();

#ifdef DYNAMIC_INPUT
    //shape adjustment for dynamic input
    configs->output->tensor_shape[2] = configs->input[0]->tensor_shape[2];
    configs->output->tensor_shape[3] = configs->input[0]->tensor_shape[3];
#endif
    aidget_tensor_q_t *input_0_tensor = configs->input[0];
    aidget_tensor_q_t *input_1_tensor = configs->input[1];
    aidget_tensor_q_t *output_tensor = configs->output;

    int8_t *input_0 = (int8_t *)input_0_tensor->p_tensor;
    int8_t *input_1 = (int8_t *)input_1_tensor->p_tensor;
    int8_t *output = (int8_t *)output_tensor->p_tensor;
    int input_0_length = aidget_get_tensor_q_length(input_0_tensor);
    int input_1_length = aidget_get_tensor_q_length(input_1_tensor);
    int input_0_zero_point = input_0_tensor->zero_point;
    float input_0_multiplier = input_0_tensor->scale;
    int input_1_zero_point = input_1_tensor->zero_point;
    float input_1_multiplier = input_1_tensor->scale;
    int output_zero_point = output_tensor->zero_point;
    float output_multiplier = output_tensor->scale;
    float temp;

#if AIDGET_CMSIS_NN
    if (input_0_length == input_1_length && input_0_length == aidget_get_tensor_q_length(output_tensor)) {
        int32_t multiplier;
        int shift;
        aidget_calculate_quantized_multiplier_and_shift(
            (double)input_0_multiplier * input_1_multiplier / output_multiplier, &multiplier, &shift);
        int status = arm_elementwise_mul_s8(
            input_0, input_1, -input_0_zero_point, -input_1_zero_point, output, output_zero_point, multiplier, shift,
            -128, 127, input_0_length);
        if (status) {
            return status;
        }
        goto completed;
    }
#endif
    if (input_0_length == input_1_length) {
#ifdef DSP_HIFI5
        int scale_shift = configs->scale_shift;
        int scale_factor = configs->scale_factor;
#ifdef MODEL_ANALYSIS
        double scale = input_0_multiplier * input_1_multiplier / output_multiplier;
        int quantizedMultiplier, shift;
        QuantizeMultiplier(scale, &quantizedMultiplier, &shift);
#endif
        int status = xa_nn_elm_mul_asym8sxasym8s_asym8s(
            output, output_zero_point, scale_shift, scale_factor, INT8_MIN, INT8_MAX, input_0, -input_0_zero_point,
            input_1, -input_1_zero_point, input_0_length);
        AIDGET_ASSERT(status == 0);
#else
        for (int i = 0; i < input_0_length; i++) {
            temp = (input_0[i] - input_0_zero_point) * input_0_multiplier * (input_1[i] - input_1_zero_point) *
                       input_1_multiplier / output_multiplier +
                   output_zero_point;
            output[i] = aidget_convert_float_to_int8(temp);
        }
#endif
    } else if (input_1_length == 1) {
        for (int i = 0; i < input_0_length; i++) {
            temp = (input_0[i] - input_0_zero_point) * input_0_multiplier * (input_1[0] - input_1_zero_point) *
                       input_1_multiplier / output_multiplier +
                   output_zero_point;
            output[i] = aidget_convert_float_to_int8(temp);
        }
    } else if (input_0_tensor->tensor_shape[2] == input_1_tensor->tensor_shape[2]) {
        int loop_length = input_0_tensor->tensor_shape[0] * input_0_tensor->tensor_shape[1];
        int share_length = input_0_tensor->tensor_shape[2];
        for (int i = 0; i < loop_length; i++) {
            for (int j = 0; j < share_length; j++) {
                temp = (input_0[i * share_length + j] - input_0_zero_point) * input_0_multiplier *
                           (input_1[j] - input_1_zero_point) * input_1_multiplier / output_multiplier +
                       output_zero_point;
                output[i * share_length + j] = aidget_convert_float_to_int8(temp);
            }
        }
    } else {
        int loop_length = input_0_tensor->tensor_shape[0] * input_0_tensor->tensor_shape[1];
        int share_length = input_0_tensor->tensor_shape[2];
        for (int i = 0; i < loop_length; i++) {
            for (int j = 0; j < share_length; j++) {
                temp = (input_0[i * share_length + j] - input_0_zero_point) * input_0_multiplier *
                           (input_1[i] - input_1_zero_point) * input_1_multiplier / output_multiplier +
                       output_zero_point;
                output[i * share_length + j] = aidget_convert_float_to_int8(temp);
            }
        }
    }

#if AIDGET_CMSIS_NN
completed:
#endif
    AIDGET_TIMER_END_FLOPS(configs->identifier, "mul_q", input_0_length);
    AIDGET_DUMP_TENSOR_I8(configs->identifier, "mul_q", configs->output);
    return 0;
}
