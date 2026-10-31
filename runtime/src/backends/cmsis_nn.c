/*
 * Copyright (c) 2023-2026 Midea.
 * SPDX-License-Identifier: Apache-2.0
 */

/* Aidget-owned adapter to the unmodified Arm CMSIS-NN library.
 * This file is not an upstream kernel; official arm_* symbols remain unchanged.
 * Weights remain in Aidget's standard layout, with no runtime packing. */
#if AIDGET_CMSIS_NN
#include <math.h>
#include "aidget.h"
#include "aidget_cmsis_nn.h"
#include "arm_nnfunctions.h"

/* The converter's workspace contract currently targets scalar/DSP kernels. */
#if defined(ARM_MATH_MVEI)
#error "Aidget CMSIS-NN workspace planning supports scalar/DSP targets; MVE is not yet supported"
#endif

static cmsis_nn_dims dims(const aidget_tensor_q_t *t) {
    cmsis_nn_dims d = {t->tensor_shape[0], t->tensor_shape[1], t->tensor_shape[2], t->tensor_shape[3]};
    return d;
}

static cmsis_nn_activation activation(const aidget_tensor_q_t *t, int type) {
    cmsis_nn_activation a = {-128, 127};
    if (type == 1 || type == 3) {
        a.min = AIDGET_MAX(a.min, t->zero_point);
    }
    if (type == 2) {
        a.min = AIDGET_MAX(a.min, t->zero_point + (int)roundf(-1.f / t->scale));
        a.max = AIDGET_MIN(a.max, t->zero_point + (int)roundf(1.f / t->scale));
    } else if (type == 3) {
        a.max = AIDGET_MIN(a.max, t->zero_point + (int)roundf(6.f / t->scale));
    }
    return a;
}

int aidget_cmsis_conv_2d_q(aidget_conv_2d_q_config_t *c) {
    if (c->reordering || c->per_tensor || c->filter_zero_point || c->activation > 3) {
        return 1;
    }
    cmsis_nn_dims in = dims(c->input), out = dims(c->output);
    cmsis_nn_dims filter = {out.c, c->filter_size.h, c->filter_size.w, in.c};
    cmsis_nn_conv_params p = {
        .input_offset = -c->input->zero_point,
        .output_offset = c->output->zero_point,
        .stride = {c->stride_size.w, c->stride_size.h},
        .padding = {c->padding_size.w, c->padding_size.h},
        .dilation = {c->dilation_size.w, c->dilation_size.h},
        .activation = activation(c->output, c->activation)};
    cmsis_nn_per_channel_quant_params q = {(int32_t *)c->scale_factor, (int32_t *)c->scale_shift};
    cmsis_nn_context ctx = {c->p_temp_buffer, 0};
    const int32_t *bias = c->has_bias ? c->p_weight : NULL;
    const int8_t *w = (const int8_t *)c->p_weight + (c->has_bias ? out.c * sizeof(int32_t) : 0);
    if (filter.h == 1 && filter.w == 1 && p.stride.h == 1 && p.stride.w == 1 && p.padding.h == 0 && p.padding.w == 0 &&
        p.dilation.h == 1 && p.dilation.w == 1) {
        return arm_convolve_1x1_s8_fast(
            &ctx, &p, &q, &in, c->input->p_tensor, &filter, w, NULL, bias, &out, c->output->p_tensor);
    }
    return arm_convolve_s8(
        &ctx, &p, &q, &in, c->input->p_tensor, &filter, w, NULL, bias, NULL, &out, c->output->p_tensor);
}

int aidget_cmsis_depthwise_conv_2d_q(aidget_depthwise_conv_2d_q_config_t *c) {
    if (c->per_tensor || c->filter_zero_point || c->activation > 3) {
        return 1;
    }
    cmsis_nn_dims in = dims(c->input), out = dims(c->output);
    cmsis_nn_dims filter = {1, c->filter_size.h, c->filter_size.w, out.c};
    cmsis_nn_dw_conv_params p = {
        .input_offset = -c->input->zero_point,
        .output_offset = c->output->zero_point,
        .ch_mult = c->depth_multiplier,
        .stride = {c->stride_size.w, c->stride_size.h},
        .padding = {c->padding_size.w, c->padding_size.h},
        .dilation = {c->dilation_size.w, c->dilation_size.h},
        .activation = activation(c->output, c->activation)};
    cmsis_nn_per_channel_quant_params q = {(int32_t *)c->scale_factor, (int32_t *)c->scale_shift};
    cmsis_nn_context ctx = {c->p_temp_buffer, 0};
    const int32_t *bias = c->has_bias ? c->p_weight : NULL;
    const int8_t *w = (const int8_t *)c->p_weight + (c->has_bias ? out.c * sizeof(int32_t) : 0);
    return arm_depthwise_conv_wrapper_s8(
        &ctx, &p, &q, &in, c->input->p_tensor, &filter, w, NULL, bias, &out, c->output->p_tensor);
}

int aidget_cmsis_fully_connected_q(aidget_fully_connected_q_config_t *c) {
    if (c->reordering || c->activation > 3) {
        return 1;
    }
    cmsis_nn_dims in = {aidget_get_tensor_q_length(c->input) / c->input_nodes, 1, 1, c->input_nodes};
    cmsis_nn_dims out = {in.n, 1, 1, c->output_nodes};
    cmsis_nn_dims filter = {c->input_nodes, 1, 1, c->output_nodes};
    cmsis_nn_fc_params p = {
        .input_offset = -c->input->zero_point,
        .filter_offset = 0,
        .output_offset = c->output->zero_point,
        .activation = activation(c->output, c->activation)};
    cmsis_nn_per_tensor_quant_params q = {c->scale_factor, c->scale_shift};
    cmsis_nn_context ctx = {NULL, 0};
    const int32_t *bias = c->has_bias ? c->p_weight : NULL;
    const int8_t *w = (const int8_t *)c->p_weight + (c->has_bias ? out.c * sizeof(int32_t) : 0);
    return arm_fully_connected_s8(
        &ctx, &p, &q, &in, c->input->p_tensor, &filter, w, NULL, bias, &out, c->output->p_tensor);
}

int aidget_cmsis_average_pool_2d_q(aidget_average_pool_2d_q_config_t *c) {
    if (c->input->scale != c->output->scale || c->input->zero_point != c->output->zero_point || c->activation > 3) {
        return 1;
    }
    cmsis_nn_dims in = dims(c->input), out = dims(c->output);
    cmsis_nn_dims filter = {1, c->filter_size.h, c->filter_size.w, 1};
    cmsis_nn_pool_params p = {
        .stride = {c->stride_size.w, c->stride_size.h},
        .padding = {c->padding_size.w, c->padding_size.h},
        .activation = activation(c->output, c->activation)};
    cmsis_nn_context ctx = {c->p_temp_buffer, 0};
    return arm_avgpool_s8(&ctx, &p, &in, c->input->p_tensor, &filter, &out, c->output->p_tensor);
}
#endif
