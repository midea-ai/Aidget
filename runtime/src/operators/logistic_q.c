/*
 * Copyright (c) 2023-2026 Midea.
 * SPDX-License-Identifier: Apache-2.0
 */

/* logistic_q: operator implementation. */

/**
 * @brief  logistic_q layer function
 * @param  *configs         pointer to configs
 * @return The function returns 0
 */
#include <math.h>
#include "aidget.h"

int aidget_logistic_q(aidget_logistic_q_config_t *configs) {
    AIDGET_TIMER_BEGIN();

#ifdef DYNAMIC_INPUT
    //shape adjustment for dynamic input
    configs->output->tensor_shape[2] = configs->input->tensor_shape[2];
    configs->output->tensor_shape[3] = configs->input->tensor_shape[3];
#endif
    aidget_tensor_q_t *input_tensor = configs->input;
    aidget_tensor_q_t *output_tensor = configs->output;
    int8_t *input = (int8_t *)input_tensor->p_tensor;
    int8_t *output = (int8_t *)output_tensor->p_tensor;
    int input_zero_point = input_tensor->zero_point;
    int mInputRangeRadius = configs->mInputRangeRadius;
    int mInputMultiplier = configs->mInputMultiplier;
    int mInputLeftShift = configs->mInputLeftShift;
    int input_length = aidget_get_tensor_q_length(input_tensor);

#ifdef DSP_HIFI5
    int status = xa_nn_vec_sigmoid_asym8s_asym8s(
        output, input, input_zero_point, mInputRangeRadius, mInputMultiplier, mInputLeftShift, input_length);
    AIDGET_ASSERT(status == 0);
#else
    int output_zero_point = output_tensor->zero_point;
    float input_multiplier = input_tensor->scale;
    float output_multiplier = output_tensor->scale;
    float temp;

    for (int i = 0; i < input_length; i++) {
        temp = (input[i] - input_zero_point) * input_multiplier;
        temp = 1.0 / (1.0 + exp(-temp)) / output_multiplier + output_zero_point;
        output[i] = aidget_convert_float_to_int8(temp);
    }
#endif

    AIDGET_TIMER_END_FLOPS(configs->identifier, "logistic_q", aidget_get_tensor_q_length(configs->input));
    AIDGET_DUMP_TENSOR_I8(configs->identifier, "logistic_q", configs->output);
    return 0;
}
