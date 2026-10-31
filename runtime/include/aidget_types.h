/*
 * Copyright (c) 2023-2026 Midea.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef AIDGET_TYPES_H_
#define AIDGET_TYPES_H_

typedef struct aidget_tensor {
    int identifier;
    int tensor_shape[4];
    void *p_tensor;
} aidget_tensor_t;

typedef struct aidget_tensor_q {
    int identifier;
    int tensor_shape[4];
    int zero_point;
    float scale;
    void *p_tensor;
} aidget_tensor_q_t;

typedef struct aidget_memory_pool {
    void* tensor_memory_pool;
    /* Optional external workspace. Default generated models reuse tensor_memory_pool. */
    void* temp_buffer;
} aidget_memory_pool_t;

typedef struct aidget_matrix {
    int h;
    int w;
} aidget_matrix_t;

#endif /* AIDGET_TYPES_H_ */
