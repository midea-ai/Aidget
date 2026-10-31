/*
 * Copyright (c) 2023-2026 Midea.
 * SPDX-License-Identifier: Apache-2.0
 */

/* reshape: operator implementation. */

#include "aidget.h"

int aidget_reshape(aidget_reshape_config_t *configs) {
    AIDGET_TIMER_BEGIN();
    // do nothing
    AIDGET_TIMER_END(configs->identifier, "reshape");
    AIDGET_DUMP_TENSOR_F32(configs->identifier, "reshape", configs->output);
    return 0;
}

int aidget_reshape_q(aidget_reshape_q_config_t *configs) {
    AIDGET_TIMER_BEGIN();
    // do nothing
    AIDGET_TIMER_END(configs->identifier, "reshape");
    AIDGET_DUMP_TENSOR_I8(configs->identifier, "reshape_q", configs->output);
    return 0;
}

int aidget_reshape_q_u(aidget_reshape_q_config_t *configs) {
    AIDGET_TIMER_BEGIN();
    // do nothing
    AIDGET_TIMER_END(configs->identifier, "reshape");
    AIDGET_DUMP_TENSOR_U8(configs->identifier, "reshape_q_u", configs->output);
    return 0;
}