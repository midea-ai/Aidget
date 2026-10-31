/*
 * Copyright (c) 2023-2026 Midea.
 * SPDX-License-Identifier: Apache-2.0
 */

/* ----------------------------------------------------------------------
 * Project:      Aidget
 * Title:        aidget_operators.h
 * Description:  function headers
 *
 * Date:         January 1, 2025
 * Revision:     V.1.0
 * -------------------------------------------------------------------- */

#ifndef AIDGET_OPERATORS_H_
#define AIDGET_OPERATORS_H_

#include "aidget_configs.h"
#ifdef __cplusplus
extern "C" {
#endif
int aidget_add(aidget_add_config_t *configs);
int aidget_add_q(aidget_add_q_config_t *configs);
int aidget_arg_max(aidget_arg_max_config_t *configs);
int aidget_atan2(aidget_atan2_config_t *configs);
int aidget_average_pool_2d(aidget_average_pool_2d_config_t *configs);
int aidget_average_pool_2d_q(aidget_average_pool_2d_q_config_t *configs);
int aidget_average_pool_2d_q_u(aidget_average_pool_2d_q_config_t *configs);
int aidget_batch_matmul(aidget_batch_matmul_config_t *configs);
int aidget_concatenation(aidget_concatenation_config_t *configs);
int aidget_concatenation_q(aidget_concatenation_q_config_t *configs);
int aidget_conv_2d(aidget_conv_2d_config_t *configs);
int aidget_conv_2d_q(aidget_conv_2d_q_config_t *configs);
int aidget_conv_2d_q_u(aidget_conv_2d_q_config_t *configs);
int aidget_cos(aidget_cos_config_t *configs);
int aidget_depthwise_conv_2d(aidget_depthwise_conv_2d_config_t *configs);
int aidget_depthwise_conv_2d_q(aidget_depthwise_conv_2d_q_config_t *configs);
int aidget_depthwise_conv_2d_q_u(aidget_depthwise_conv_2d_q_config_t *configs);
int aidget_div(aidget_div_config_t *configs);
int aidget_dequantize(aidget_dequantize_config_t *configs);
int aidget_elu(aidget_elu_config_t *configs);
int aidget_fully_connected(aidget_fully_connected_config_t *configs);
int aidget_fully_connected_q(aidget_fully_connected_q_config_t *configs);
int aidget_gather(aidget_gather_config_t *configs);
int aidget_leaky_relu(aidget_leaky_relu_config_t *configs);
int aidget_log(aidget_log_config_t *configs);
int aidget_logistic(aidget_logistic_config_t *configs);
int aidget_logistic_q(aidget_logistic_q_config_t *configs);
int aidget_log_softmax(aidget_log_softmax_config_t *configs);
int aidget_max_pool_2d(aidget_max_pool_2d_config_t *configs);
int aidget_maximum(aidget_maximum_config_t *configs);
int aidget_mean(aidget_mean_config_t *configs);
int aidget_neg(aidget_neg_config_t *configs);
int aidget_resize_bilinear(aidget_resize_bilinear_config_t *configs);
int aidget_mean_spatial(aidget_mean_config_t *configs);
int aidget_hard_swish(aidget_mean_config_t *configs);
int aidget_mean_q(aidget_mean_q_config_t *configs);
int aidget_minimum(aidget_minimum_config_t *configs);
int aidget_mul(aidget_mul_config_t *configs);
int aidget_mul_q(aidget_mul_q_config_t *configs);
int aidget_pack(aidget_pack_config_t *configs);
int aidget_pack_q(aidget_pack_q_config_t *configs);
int aidget_pad(aidget_pad_config_t *configs);
int aidget_pad_q(aidget_pad_q_config_t *configs);
int aidget_pow(aidget_pow_config_t *configs);
int aidget_quantize(aidget_quantize_config_t *configs);
int aidget_requantize(aidget_requantize_config_t *configs);
int aidget_relu(aidget_relu_config_t *configs);
int aidget_relu_q(aidget_relu_q_config_t *configs);
int aidget_reshape(aidget_reshape_config_t *configs);
int aidget_reshape_q(aidget_reshape_q_config_t *configs);
int aidget_reshape_q_u(aidget_reshape_q_config_t *configs);
int aidget_rsqrt(aidget_rsqrt_config_t *configs);
int aidget_rsqrt_q(aidget_rsqrt_q_config_t *configs);
int aidget_sin(aidget_sin_config_t *configs);
int aidget_slice(aidget_slice_config_t *configs);
int aidget_slice_q(aidget_slice_q_config_t *configs);
int aidget_softmax(aidget_softmax_config_t *configs);
int aidget_softmax_q(aidget_softmax_q_config_t *configs);
int aidget_softmax_q_u(aidget_softmax_q_config_t *configs);
int aidget_split(aidget_split_config_t *configs);
int aidget_split_q(aidget_split_q_config_t *configs);
int aidget_split_v(aidget_split_v_config_t *configs);
int aidget_split_v_q(aidget_split_v_q_config_t *configs);
int aidget_sqrt(aidget_sqrt_config_t *configs);
int aidget_sqrt_q(aidget_sqrt_q_config_t *configs);
int aidget_squared_difference(aidget_squared_difference_config_t *configs);
int aidget_squared_difference_q(aidget_squared_difference_q_config_t *configs);
int aidget_strided_slice(aidget_strided_slice_config_t *configs);
int aidget_strided_slice_q(aidget_strided_slice_q_config_t *configs);
int aidget_sub(aidget_sub_config_t *configs);
int aidget_sub_q(aidget_sub_q_config_t *configs);
int aidget_sum(aidget_sum_config_t *configs);
int aidget_prelu(aidget_prelu_config_t *configs);
int aidget_gelu(aidget_gelu_config_t *configs);
int aidget_tanh(aidget_tanh_config_t *configs);
int aidget_tanh_q(aidget_tanh_q_config_t *configs);
int aidget_transpose(aidget_transpose_config_t *configs);
int aidget_transpose_q(aidget_transpose_q_config_t *configs);
int aidget_transpose_conv(aidget_transpose_conv_config_t *configs);
int aidget_transpose_conv_q(aidget_transpose_conv_q_config_t *configs);
int aidget_unpack(aidget_unpack_config_t *configs);

#ifdef __cplusplus
}
#endif
#endif
