/*
 * Copyright (c) 2023-2026 Midea.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef AIDGET_ESP_NN_H_
#define AIDGET_ESP_NN_H_

/* Aidget-owned adapters to the unchanged official ESP-NN package.
 * Disabled builds introduce no SDK includes, fields, or runtime dependencies.
 * Quantized adapters return 1 for native fallback and 0 for completion.
 */
#if AIDGET_ESP_NN
#include "aidget_configs.h"
#ifdef __cplusplus
extern "C" {
#endif
#if AIDGET_ESP_NN_NATIVE && defined(USE_TENSORFLOW_ROUNDING)
int aidget_esp_nn_depthwise_conv_2d_q(aidget_depthwise_conv_2d_q_config_t *config);
#endif
int aidget_esp_nn_conv_2d_q(aidget_conv_2d_q_config_t *config);
int aidget_esp_nn_fully_connected_q(aidget_fully_connected_q_config_t *config);
int32_t aidget_esp_nn_dot_s8(const int8_t *a, const int8_t *b, int count, int filter_zero_point);
#ifdef __cplusplus
}
#endif
#endif
#endif
