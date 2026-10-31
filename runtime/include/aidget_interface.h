/*
 * Copyright (c) 2023-2026 Midea.
 * SPDX-License-Identifier: Apache-2.0
 */

/* ----------------------------------------------------------------------
 * Project:      Aidget
 * Title:        aidget_interface.h
 * Description:  function headers
 *
 * Date:         January 1, 2025
 * Revision:     V.1.0
 * -------------------------------------------------------------------- */

#ifndef AIDGET_INTERFACE_H_
#define AIDGET_INTERFACE_H_
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define AIDGET_VERSION_MAJOR 1
#define AIDGET_VERSION_MINOR 0
#define AIDGET_VERSION_PATCH 0
#define AIDGET_VERSION_STRING "1.0.0"

/* Returns a static, NUL-terminated string; do not free or modify it. */
const char* aidget_get_version(void);

void*   aidget_memory_alloc_align(size_t size, size_t align);
void*   aidget_memory_calloc_align(size_t size, size_t align);
void    aidget_memory_free_align(void* mem);

char    aidget_convert_int32_to_int8(int int32_val);
char    aidget_convert_float_to_int8(float float_val);
char    aidget_convert_float_to_uint8(float float_val);

void    aidget_calculate_quantized_multiplier_and_shift(double doubleMultiplier, int32_t* quantizedMultiplier, int* shift);
int32_t aidget_multiply_by_quantized_multiplier(int32_t x, int32_t quantized_multiplier, int shift);

#ifdef __cplusplus
}
#endif
#endif
