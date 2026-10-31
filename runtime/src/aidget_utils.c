/*
 * Copyright (c) 2023-2026 Midea.
 * SPDX-License-Identifier: Apache-2.0
 */

/* ----------------------------------------------------------------------
 * Project:      Aidget
 * Title:        aidget_utils.c
 * Description:  
 *
 * Date:         January 1, 2025
 * Revision:     V.1.0
 * -------------------------------------------------------------------- */

#include <stdlib.h>
#include <math.h>
#include <limits.h>
#include "aidget.h"
#if AIDGET_ENABLE_ASSERTS
#include <assert.h>
#endif

const char* aidget_get_version(void) {
    return AIDGET_VERSION_STRING;
}

static inline void **alignPointer(void **ptr, size_t alignment) {
    return (void **)((intptr_t)((unsigned char *)ptr + alignment - 1) & -alignment);
}

int aidget_get_tensor_length(aidget_tensor_t* tensor) {
    int tensor_length;
    int* tensor_shape = tensor->tensor_shape;
    tensor_length = tensor_shape[0] * tensor_shape[1] * tensor_shape[2] * tensor_shape[3];
    return tensor_length;
}

int aidget_get_tensor_q_length(aidget_tensor_q_t* tensor) {
    int tensor_length;
    int* tensor_shape = tensor->tensor_shape;
    tensor_length = tensor_shape[0] * tensor_shape[1] * tensor_shape[2] * tensor_shape[3];
    return tensor_length;
}

void *aidget_memory_alloc_align(size_t size, size_t alignment) {
    AIDGET_ASSERT(size > 0);
    void **origin = (void **)malloc(size + sizeof(void *) + alignment);
    AIDGET_ASSERT(origin != NULL);
    if (!origin) {
        return NULL;
    }
    void **aligned = alignPointer(origin + 1, alignment);
    aligned[-1]    = origin;
    return aligned;
}

void *aidget_memory_calloc_align(size_t size, size_t alignment) {
    AIDGET_ASSERT(size > 0);
    void **origin = (void **)calloc(size + sizeof(void *) + alignment, 1);
    AIDGET_ASSERT(origin != NULL);
    if (!origin) {
        return NULL;
    }
    void **aligned = alignPointer(origin + 1, alignment);
    aligned[-1]    = origin;
    return aligned;
}

void aidget_memory_free_align(void *aligned) {
    if (aligned) {
        void *origin = ((void **)aligned)[-1];
        free(origin);
    }
}

char aidget_convert_int32_to_int8(int int32_val) {
    // Check the range before conversion
    if (int32_val > 127) {
        int32_val = 127;
    } else if (int32_val < -128) {
        int32_val = -128;
    }
    char int8_val = (char)int32_val; // Convert to int8

    return int8_val;
}

char aidget_convert_float_to_int8(float float_val) {
    // Check the range before conversion
    if (float_val > 127) {
        float_val = 127;
    } else if (float_val < -128) {
        float_val = -128;
    }
    char int8_val = (int8_t)(roundf(float_val)); // Convert to int8

    return int8_val;
}

char aidget_convert_float_to_uint8(float float_val) {
    // Check the range before conversion
    if (float_val > 255) {
        float_val = 255;
    } else if (float_val < 0) {
        float_val = 0;
    }
    char int8_val = (int8_t)(roundf(float_val)); // Convert to uint8

    return int8_val;
}

void aidget_calculate_quantized_multiplier_and_shift(double doubleMultiplier, int32_t* quantizedMultiplier, int* shift) {
    if (doubleMultiplier == 0.) {
        *quantizedMultiplier = 0;
        *shift = 0;
        return;
    }
    double q = frexp(doubleMultiplier, shift);
    int64_t qFixed = (int64_t)round(q * ((int64_t)1 << 31));
#if AIDGET_ENABLE_ASSERTS
    assert(qFixed <= ((int64_t)1 << 31));
#endif
    if (qFixed == ((int64_t)1 << 31)) {
        qFixed /= 2;
        ++*shift;
    }
#if AIDGET_ENABLE_ASSERTS
    assert(qFixed <= INT_MAX);
#endif
    if (*shift < -31) {
        *shift = 0;
        qFixed = 0;
    }
    if (*shift > 30) {
        *shift = 30;
        qFixed = (1LL << 31) - 1;
    }
    *quantizedMultiplier = (int32_t)qFixed;
}

int32_t aidget_saturating_rounding_doubling_high_mul(int32_t a, int32_t b) {
    bool overflow = (a == b) && (a == INT32_MIN);
    
    int64_t a_64 = (int64_t)a;
    int64_t b_64 = (int64_t)b;
    int64_t ab_64 = a_64 * b_64;
    
    int32_t nudge = (ab_64 >= 0) ? (1 << 30) : (1 - (1 << 30));
    
    int32_t ab_x2_high32 = (int32_t)((ab_64 + nudge) / (1LL << 31));
    
    return overflow ? INT32_MAX : ab_x2_high32;
}

static inline int32_t RoundingDivideByPOT(int32_t x, int exponent) {
#if AIDGET_ENABLE_ASSERTS
    assert(exponent >= 0);
#endif
#if AIDGET_ENABLE_ASSERTS
    assert(exponent <= 31);
#endif

    int32_t mask = (1LL << exponent) - 1;// Mask the lowest exponent bits.
    int32_t remainder = x & mask; // Extract the remainder from the lowest exponent bits.
    int32_t threshold = (mask >> 1) + (((x < 0) ? 1 : 0) & 1);// Rounding threshold with a correction for negative values.
    int32_t result = x >> exponent;
    if (remainder > threshold) {
        result += 1;
    }

    return result;
}

// Double-rounding MultiplyByQuantizedMultiplier
int32_t aidget_multiply_by_quantized_multiplier(int32_t x,
                                      int32_t quantized_multiplier,
                                      int shift) {
    // TFLite flushes scales with shifts below -31 to zero.  Keep the runtime
    // safe when loading model headers generated by an older converter too.
    if (quantized_multiplier == 0 || shift < -31) {
        return 0;
    }
    if (shift > 30) {
        shift = 30;
    }
    int left_shift = shift > 0 ? shift : 0;
    int right_shift = shift > 0 ? 0 : -shift;
    return RoundingDivideByPOT(
        aidget_saturating_rounding_doubling_high_mul(x * (1 << left_shift), quantized_multiplier)
        , right_shift);

    // if (quantized_multiplier < 0) return 0;
    // if (shift < -31 || shift > 30) return 0;
    // const int64_t total_shift = 31 - shift;
    // const int64_t round = (int64_t)1 << (total_shift - 1);
    // int64_t result = (int64_t)x * (int64_t)quantized_multiplier + round;
    // result = result >> total_shift;
    // if (result < INT32_MIN || result > INT32_MAX) {
    //     return 0;
    // }

    // return (int32_t)result;
}
