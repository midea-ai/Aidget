/*
 * Copyright (c) 2023-2026 Midea.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef AIDGET_CMSIS_NN_H_
#define AIDGET_CMSIS_NN_H_

/* Aidget-owned adapter declarations, not CMSIS-NN vendor code.
 * Official headers and arm_* APIs remain unchanged in the upstream checkout.
 * Optional backend. Return 1 for native fallback, 0 for success, <0 for error.
 */
#if AIDGET_CMSIS_NN
#include "aidget_configs.h"
#ifdef __cplusplus
extern "C" {
#endif
int aidget_cmsis_conv_2d_q(aidget_conv_2d_q_config_t *config);
int aidget_cmsis_depthwise_conv_2d_q(
    aidget_depthwise_conv_2d_q_config_t *config);
int aidget_cmsis_fully_connected_q(aidget_fully_connected_q_config_t *config);
int aidget_cmsis_average_pool_2d_q(aidget_average_pool_2d_q_config_t *config);
#ifdef __cplusplus
}
#endif
#endif
#endif
