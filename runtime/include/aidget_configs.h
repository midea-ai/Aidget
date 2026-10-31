/*
 * Copyright (c) 2023-2026 Midea.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef AIDGET_CONFIGS_H_
#define AIDGET_CONFIGS_H_

#include <stdbool.h>
#include <stdint.h>
#include "aidget_types.h"

/* Fixed capacities are part of the public configuration layout. */
#define AIDGET_PACK_MAX_INPUTS 64
#define AIDGET_UNPACK_MAX_OUTPUTS 64
#define AIDGET_CONCATENATION_MAX_INPUTS 8

typedef struct aidget_add_config {
    int identifier;
    aidget_tensor_t *input[2];
    aidget_tensor_t *output;
    int8_t activation;
} aidget_add_config_t;

typedef struct aidget_add_q_config {
    int identifier;
    aidget_tensor_q_t *input[2];
    aidget_tensor_q_t *output;
    int8_t activation;
} aidget_add_q_config_t;

typedef struct aidget_arg_max_config {
    int identifier;
    aidget_tensor_t *input;
    aidget_tensor_t *output;
} aidget_arg_max_config_t;

typedef struct aidget_atan2_config {
    int identifier;
    aidget_tensor_t *input[2];
    aidget_tensor_t *output;
} aidget_atan2_config_t;

typedef struct aidget_average_pool_2d_config {
    int identifier;
    aidget_tensor_t *input;
    aidget_tensor_t *output;
    aidget_matrix_t filter_size;
    aidget_matrix_t stride_size;
    aidget_matrix_t padding_size;
    int8_t activation;
} aidget_average_pool_2d_config_t;

typedef struct aidget_average_pool_2d_q_config {
    int identifier;
    aidget_tensor_q_t *input;
    aidget_tensor_q_t *output;
    aidget_matrix_t filter_size;
    aidget_matrix_t stride_size;
    aidget_matrix_t padding_size;
    int8_t activation;
#if AIDGET_CMSIS_NN
    void *p_temp_buffer;
#endif
} aidget_average_pool_2d_q_config_t;

typedef struct aidget_batch_matmul_config {
    int identifier;
    aidget_tensor_t *input[2];
    aidget_tensor_t *output;
    int8_t input_1_is_weight;
    int8_t adj_x;
    int8_t adj_y;
} aidget_batch_matmul_config_t;

typedef struct aidget_concatenation_config {
    int identifier;
    aidget_tensor_t *input[AIDGET_CONCATENATION_MAX_INPUTS];
    aidget_tensor_t *output;
    int8_t input_num;
    int8_t axis;
} aidget_concatenation_config_t;

typedef struct aidget_concatenation_q_config {
    int identifier;
    aidget_tensor_q_t *input[AIDGET_CONCATENATION_MAX_INPUTS];
    aidget_tensor_q_t *output;
    int8_t input_num;
    int8_t axis;
} aidget_concatenation_q_config_t;

typedef struct aidget_conv_2d_config {
    int identifier;
    aidget_tensor_t *input;
    aidget_tensor_t *output;
    const void *p_weight;
    void *p_temp_buffer;
    aidget_matrix_t filter_size;
    aidget_matrix_t stride_size;
    aidget_matrix_t dilation_size;
    aidget_matrix_t padding_size;
    const float *weight_scales;
    int32_t filter_zero_point;
    int8_t per_tensor; // 0: per channel, 1: per tensor
    bool hybrid;
    bool has_bias;
    bool reordering;
    int8_t activation;
} aidget_conv_2d_config_t;

typedef struct aidget_conv_2d_q_config {
    int identifier;
    aidget_tensor_q_t *input;
    aidget_tensor_q_t *output;
    const void *p_weight;
    void *p_temp_buffer;
    aidget_matrix_t filter_size;
    aidget_matrix_t stride_size;
    aidget_matrix_t dilation_size;
    aidget_matrix_t padding_size;
    float weight_scale;
    const float* bias_scale;
    const int32_t* scale_factor;
    const int32_t* scale_shift;
    int32_t filter_zero_point;
    int8_t per_tensor; // 0:per channel 1:per tensor
    bool has_bias;
    bool reordering;
    int8_t activation;
} aidget_conv_2d_q_config_t;

typedef struct aidget_cos_config {
    int identifier;
    aidget_tensor_t *input;
    aidget_tensor_t *output;
} aidget_cos_config_t;

typedef struct aidget_depthwise_conv_2d_config {
    int identifier;
    aidget_tensor_t *input;
    aidget_tensor_t *output;
    const void *p_weight;
    void *p_temp_buffer;
    aidget_matrix_t filter_size;
    aidget_matrix_t stride_size;
    aidget_matrix_t dilation_size;
    aidget_matrix_t padding_size;
    int8_t depth_multiplier;
    bool has_bias;
    int8_t activation;
} aidget_depthwise_conv_2d_config_t;

typedef struct aidget_depthwise_conv_2d_q_config {
    int identifier;
    aidget_tensor_q_t *input;
    aidget_tensor_q_t *output;
    const void *p_weight;
    void *p_temp_buffer;
    aidget_matrix_t filter_size;
    aidget_matrix_t stride_size;
    aidget_matrix_t dilation_size;
    aidget_matrix_t padding_size;
    const float* bias_scale;
    const int32_t* scale_factor;
    const int32_t* scale_shift;
    int32_t filter_zero_point;
    int8_t depth_multiplier;
    int8_t per_tensor; // 0:per channel 1:per tensor
    bool has_bias;
    int8_t activation;
} aidget_depthwise_conv_2d_q_config_t;

typedef struct aidget_dequantize_config {
    int identifier;
    aidget_tensor_q_t *input;
    aidget_tensor_t *output;
} aidget_dequantize_config_t;

typedef struct aidget_div_config {
    int identifier;
    aidget_tensor_t *input[2];
    aidget_tensor_t *output;
} aidget_div_config_t;

typedef struct aidget_elu_config {
    int identifier;
    aidget_tensor_t *input;
    aidget_tensor_t *output;
} aidget_elu_config_t;

typedef struct aidget_fully_connected_config {
    int identifier;
    aidget_tensor_t *input;
    aidget_tensor_t *output;
    const void *p_weight;
    int32_t input_nodes;
    int32_t output_nodes;
    bool has_bias;
    bool reordering;
    int8_t activation;
} aidget_fully_connected_config_t;

typedef struct aidget_fully_connected_q_config {
    int identifier;
    aidget_tensor_q_t *input;
    aidget_tensor_q_t *output;
    const void *p_weight;
    int32_t input_nodes;
    int32_t output_nodes;
    float weight_scale;
    float bias_scale;
    int32_t scale_factor;
    int scale_shift;
    bool has_bias;
    bool reordering;
    int8_t activation;
} aidget_fully_connected_q_config_t;

typedef struct aidget_gather_config {
    int identifier;
    aidget_tensor_t *input;
    aidget_tensor_t *output;
    aidget_tensor_t *positions;
    int8_t axis;
} aidget_gather_config_t;

typedef struct aidget_gather_q_config {
    int identifier;
    aidget_tensor_q_t *input;
    aidget_tensor_q_t *output;
    int positions;
    int8_t axis;
} aidget_gather_q_config_t;

typedef struct aidget_leaky_relu_config {
    int identifier;
    aidget_tensor_t *input;
    aidget_tensor_t *output;
} aidget_leaky_relu_config_t;

typedef struct aidget_log_config {
    int identifier;
    aidget_tensor_t *input;
    aidget_tensor_t *output;
} aidget_log_config_t;

typedef struct aidget_logistic_config {
    int identifier;
    aidget_tensor_t *input;
    aidget_tensor_t *output;
} aidget_logistic_config_t;

typedef struct aidget_logistic_q_config {
    int identifier;
    aidget_tensor_q_t *input;
    aidget_tensor_q_t *output;
    int mInputRangeRadius;
    int mInputMultiplier;
    int mInputLeftShift;
} aidget_logistic_q_config_t;

typedef struct aidget_log_softmax_config {
    int identifier;
    aidget_tensor_t *input;
    aidget_tensor_t *output;
} aidget_log_softmax_config_t;

typedef struct _aidget_max_pool_2d_config_t {
    int identifier;
    aidget_tensor_t *input;
    aidget_tensor_t *output;
    aidget_matrix_t filter_size;
    aidget_matrix_t stride_size;
    aidget_matrix_t padding_size;
    int8_t activation;
} aidget_max_pool_2d_config_t;

typedef struct _aidget_maximum_config_t {
    int identifier;
    aidget_tensor_t *input;
    aidget_tensor_t *output;
    float num;
} aidget_maximum_config_t;

typedef struct aidget_mean_config {
    int identifier;
    aidget_tensor_t *input;
    aidget_tensor_t *output;
} aidget_mean_config_t;
typedef aidget_mean_config_t aidget_hard_swish_config_t;
typedef aidget_mean_config_t aidget_neg_config_t;
typedef struct aidget_resize_bilinear_config {
    int identifier;
    aidget_tensor_t *input;
    aidget_tensor_t *output;
    bool align_corners;
    bool half_pixel_centers;
} aidget_resize_bilinear_config_t;

typedef struct aidget_mean_q_config {
    int identifier;
    aidget_tensor_q_t *input;
    aidget_tensor_q_t *output;
} aidget_mean_q_config_t;

typedef struct _aidget_minimum_config_t {
    int identifier;
    aidget_tensor_t *input;
    aidget_tensor_t *output;
    float num;
} aidget_minimum_config_t;

typedef struct aidget_mul_config {
    int identifier;
    aidget_tensor_t *input[2];
    aidget_tensor_t *output;
} aidget_mul_config_t;

typedef aidget_mul_config_t aidget_prelu_config_t;

typedef struct aidget_mul_q_config {
    int identifier;
    aidget_tensor_q_t *input[2];
    aidget_tensor_q_t *output;
    int scale_factor;
    int scale_shift;
} aidget_mul_q_config_t;

typedef struct aidget_pack_config {
    int identifier;
    aidget_tensor_t *input[AIDGET_PACK_MAX_INPUTS];
    aidget_tensor_t *output;
    int values_cnt;
    int8_t axis;
} aidget_pack_config_t;

typedef struct aidget_pack_q_config {
    int identifier;
    aidget_tensor_q_t *input[AIDGET_PACK_MAX_INPUTS];
    aidget_tensor_q_t *output;
    int values_cnt;
    int8_t axis;
} aidget_pack_q_config_t;

typedef struct aidget_pad_config {
    int identifier;
    aidget_tensor_t *input;
    aidget_tensor_t *output;
    int8_t paddings[8];
} aidget_pad_config_t;

typedef struct aidget_pad_q_config {
    int identifier;
    aidget_tensor_q_t *input;
    aidget_tensor_q_t *output;
    int8_t paddings[8];
} aidget_pad_q_config_t;

typedef struct aidget_pow_config {
    int identifier;
    aidget_tensor_t *input;
    aidget_tensor_t *output;
    float exponent;
} aidget_pow_config_t;

typedef struct aidget_quantize_config {
    int identifier;
    aidget_tensor_t *input;
    aidget_tensor_q_t *output;
} aidget_quantize_config_t;

typedef struct aidget_requantize_config {
    int identifier;
    aidget_tensor_q_t *input;
    aidget_tensor_q_t *output;
} aidget_requantize_config_t;

typedef struct aidget_relu_config {
    int identifier;
    aidget_tensor_t *input;
    aidget_tensor_t *output;
} aidget_relu_config_t;

typedef struct aidget_relu_q_config {
    int identifier;
    aidget_tensor_q_t *input;
    aidget_tensor_q_t *output;
} aidget_relu_q_config_t;

typedef struct aidget_reshape_config {
    int identifier;
    aidget_tensor_t *input;
    aidget_tensor_t *output;
} aidget_reshape_config_t;

typedef struct aidget_reshape_q_config {
    int identifier;
    aidget_tensor_q_t *input;
    aidget_tensor_q_t *output;
} aidget_reshape_q_config_t;

typedef struct aidget_rsqrt_config {
    int identifier;
    aidget_tensor_t *input;
    aidget_tensor_t *output;
} aidget_rsqrt_config_t;

typedef struct aidget_rsqrt_q_config {
    int identifier;
    aidget_tensor_q_t *input;
    aidget_tensor_q_t *output;
} aidget_rsqrt_q_config_t;

typedef struct aidget_sin_config {
    int identifier;
    aidget_tensor_t *input;
    aidget_tensor_t *output;
} aidget_sin_config_t;

typedef struct aidget_slice_config {
    int identifier;
    aidget_tensor_t *input;
    aidget_tensor_t *output;
    int begin[4];
} aidget_slice_config_t;

typedef struct aidget_slice_q_config {
    int identifier;
    aidget_tensor_q_t *input;
    aidget_tensor_q_t *output;
    int begin[4];
} aidget_slice_q_config_t;

typedef struct aidget_softmax_config {
    int identifier;
    aidget_tensor_t *input;
    aidget_tensor_t *output;
} aidget_softmax_config_t;

typedef struct aidget_softmax_q_config {
    int identifier;
    aidget_tensor_q_t *input;
    aidget_tensor_q_t *output;
    // int32_t scale_factor;
    // int scale_shift;
    // int diff_min;
} aidget_softmax_q_config_t;

typedef struct aidget_split_config {
    int identifier;
    aidget_tensor_t *input;
    aidget_tensor_t *output[4];
    uint8_t num_splits;
    int8_t axis;
} aidget_split_config_t;

typedef struct aidget_split_q_config {
    int identifier;
    aidget_tensor_q_t *input;
    aidget_tensor_q_t *output[4];
    uint8_t num_splits;
    int8_t axis;
} aidget_split_q_config_t;

typedef struct aidget_split_v_config {
    int identifier;
    aidget_tensor_t *input;
    aidget_tensor_t *output[4];
    int8_t num_splits;
    int8_t axis;
} aidget_split_v_config_t;

typedef struct aidget_split_v_q_config {
    int identifier;
    aidget_tensor_q_t *input;
    aidget_tensor_q_t *output[4];
    int size_splits[4];
    int8_t num_splits;
    int8_t axis;
} aidget_split_v_q_config_t;

typedef struct aidget_sqrt_config {
    int identifier;
    aidget_tensor_t *input;
    aidget_tensor_t *output;
} aidget_sqrt_config_t;

typedef struct aidget_sqrt_q_config {
    int identifier;
    aidget_tensor_q_t *input;
    aidget_tensor_q_t *output;
} aidget_sqrt_q_config_t;

typedef struct aidget_squared_difference_config {
    int identifier;
    aidget_tensor_t *input[2];
    aidget_tensor_t *output;
} aidget_squared_difference_config_t;

typedef struct aidget_squared_difference_q_config {
    int identifier;
    aidget_tensor_q_t *input[2];
    aidget_tensor_q_t *output;
} aidget_squared_difference_q_config_t;

typedef struct aidget_strided_slice_config {
    int identifier;
    aidget_tensor_t *input;
    aidget_tensor_t *output;
    int begin[4];
    int end[4];
    int strides[4];
} aidget_strided_slice_config_t;

typedef struct aidget_strided_slice_q_config {
    int identifier;
    aidget_tensor_q_t *input;
    aidget_tensor_q_t *output;
    int begin[4];
    int end[4];
    int strides[4];
} aidget_strided_slice_q_config_t;

typedef struct aidget_sub_config {
    int identifier;
    aidget_tensor_t *input[2];
    aidget_tensor_t *output;
    int8_t activation;
} aidget_sub_config_t;

typedef struct aidget_sub_q_config {
    int identifier;
    aidget_tensor_q_t *input[2];
    aidget_tensor_q_t *output;
    int8_t activation;
} aidget_sub_q_config_t;

typedef struct aidget_sum_config {
    int identifier;
    aidget_tensor_t *input;
    aidget_tensor_t *output;
    int8_t axis;
} aidget_sum_config_t;

typedef struct aidget_gelu_config {
    int identifier;
    aidget_tensor_t *input;
    aidget_tensor_t *output;
    int8_t approximate;
} aidget_gelu_config_t;

typedef struct aidget_tanh_config {
    int identifier;
    aidget_tensor_t *input;
    aidget_tensor_t *output;
} aidget_tanh_config_t;

typedef struct aidget_tanh_q_config {
    int identifier;
    aidget_tensor_q_t *input;
    aidget_tensor_q_t *output;
} aidget_tanh_q_config_t;

typedef struct aidget_transpose_config {
    int identifier;
    aidget_tensor_t *input;
    aidget_tensor_t *output;
    int perm[4];
} aidget_transpose_config_t;

typedef struct aidget_transpose_q_config {
    int identifier;
    aidget_tensor_q_t *input;
    aidget_tensor_q_t *output;
    int perm[4];
} aidget_transpose_q_config_t;

typedef struct aidget_transpose_conv_config {
    int identifier;
    aidget_tensor_t *input;
    aidget_tensor_t *output;
    const void *p_weight;
    void *p_temp_buffer;
    aidget_matrix_t filter_size;
    aidget_matrix_t stride_size;
    aidget_matrix_t dilation_size;
    aidget_matrix_t padding_size;
    bool has_bias;
    bool reordering;
    int8_t activation;
} aidget_transpose_conv_config_t;

typedef struct aidget_transpose_conv_q_config {
    int identifier;
    aidget_tensor_q_t *input;
    aidget_tensor_q_t *output;
    const void *p_weight;
    void *p_temp_buffer;
    aidget_matrix_t filter_size;
    aidget_matrix_t stride_size;
    aidget_matrix_t dilation_size;
    aidget_matrix_t padding_size;
    float weight_scale;
    float bias_scale;
    int bias_zero_point;
    int scale_factor;
    int scale_shift;
    bool has_bias;
    bool reordering;
    int8_t activation;
} aidget_transpose_conv_q_config_t;

typedef struct aidget_unidirectional_sequence_lstm_config {
    int identifier;
    aidget_tensor_t *input;
    aidget_tensor_t *output;
    const void *input_input_weights;
    const void *input_forget_weights;
    const void *input_cell_weights;
    const void *input_output_weights;
    const void *recurrent_input_weights;
    const void *recurrent_forget_weights;
    const void *recurrent_cell_weights;
    const void *recurrent_output_weights;
    const void *input_gate_bias;
    const void *forget_gate_bias;
    const void *cell_gate_bias;
    const void *output_gate_bias;
    const void *output_state_in;
    const void *cell_state_in;
    int8_t cell_clip;
    int8_t activation;
    int8_t proj_clip;
    bool asymmetric_quantize_inputs;
} aidget_unidirectional_sequence_lstm_config_t;

typedef struct aidget_unpack_config {
    int identifier;
    aidget_tensor_t* input;
    aidget_tensor_t* outputs[AIDGET_UNPACK_MAX_OUTPUTS];
    int num;
    int8_t axis;
} aidget_unpack_config_t;

#endif /* AIDGET_CONFIGS_H_ */
