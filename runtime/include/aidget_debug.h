/*
 * Copyright (c) 2023-2026 Midea.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef AIDGET_DEBUG_H_
#define AIDGET_DEBUG_H_

/* Production defaults: no logging, assertions, timers, or dump dependencies. */
#ifndef AIDGET_ENABLE_LOGGING
#define AIDGET_ENABLE_LOGGING 0
#endif
#ifndef AIDGET_ENABLE_ASSERTS
#define AIDGET_ENABLE_ASSERTS 0
#endif
#ifndef AIDGET_ENABLE_DEBUG_PRINTF
#define AIDGET_ENABLE_DEBUG_PRINTF 0
#endif
#ifndef AIDGET_ENABLE_TIME_TEST
#define AIDGET_ENABLE_TIME_TEST 0
#endif
#ifndef AIDGET_ENABLE_TENSOR_DUMP
#define AIDGET_ENABLE_TENSOR_DUMP 0
#endif

#if AIDGET_ENABLE_LOGGING || AIDGET_ENABLE_ASSERTS || AIDGET_ENABLE_DEBUG_PRINTF || AIDGET_ENABLE_TIME_TEST || AIDGET_ENABLE_TENSOR_DUMP
#if !defined(AIDGET_LOGI) || !defined(AIDGET_LOGE)
#include <stdio.h>
#endif
#ifndef AIDGET_LOGI
#define AIDGET_LOGI(...) do { printf(__VA_ARGS__); } while (0)
#endif
#ifndef AIDGET_LOGE
#define AIDGET_LOGE(...) do { printf(__VA_ARGS__); } while (0)
#endif
#else
/* Custom hooks are disabled too unless diagnostics are explicitly enabled. */
#ifdef AIDGET_LOGI
#undef AIDGET_LOGI
#endif
#ifdef AIDGET_LOGE
#undef AIDGET_LOGE
#endif
#define AIDGET_LOGI(...) ((void)0)
#define AIDGET_LOGE(...) ((void)0)
#endif

#if AIDGET_ENABLE_DEBUG_PRINTF
#ifndef AIDGET_LOGD
#define AIDGET_LOGD(...) AIDGET_LOGI(__VA_ARGS__)
#endif
#else
#ifdef AIDGET_LOGD
#undef AIDGET_LOGD
#endif
#define AIDGET_LOGD(...) ((void)0)
#endif

#if AIDGET_ENABLE_ASSERTS
/* Diagnostic only: records a failed condition and continues execution. */
#define AIDGET_ASSERT(condition) \
    do { \
        if (!(condition)) { \
            AIDGET_LOGE("Error for %s, %d\n", __FILE__, __LINE__); \
        } \
    } while (0)
#else
#define AIDGET_ASSERT(condition) ((void)0)
#endif

#if AIDGET_ENABLE_TIME_TEST
#include <stdint.h>
/* MCU ports can supply a monotonic microsecond clock via AIDGET_TIME_US(). */
#ifndef AIDGET_TIME_US
#include <sys/time.h>
static inline uint64_t aidget_time_us(void) {
    struct timeval now;
    gettimeofday(&now, NULL);
    return (uint64_t)now.tv_sec * 1000000ULL + (uint64_t)now.tv_usec;
}
#define AIDGET_TIME_US() aidget_time_us()
#endif

static inline float aidget_elapsed_ms(uint64_t start) {
    uint64_t end = AIDGET_TIME_US();
    return end >= start ? (float)(end - start) / 1000.f : 0.f;
}

#define AIDGET_TIMER_BEGIN() uint64_t aidget_timer_start_us = AIDGET_TIME_US()
#define AIDGET_TIMER_END(identifier, op_name) \
    do { \
        float elapsed = aidget_elapsed_ms(aidget_timer_start_us); \
        AIDGET_LOGI("[%3d][%*s]               %.4f ms\r\n", (identifier), 20, (op_name), elapsed); \
    } while (0)
#define AIDGET_TIMER_END_RATE(identifier, op_name, amount, divisor, unit) \
    do { \
        float elapsed = aidget_elapsed_ms(aidget_timer_start_us); \
        float count = (float)(amount); \
        float rate = elapsed > 0.f ? count / (divisor) / (elapsed / 1000.f) : 0.f; \
        AIDGET_LOGI("[%3d][%*s]               %.4f ms, %.2f " unit "\r\n", \
             (identifier), 20, (op_name), elapsed, rate); \
    } while (0)
#define AIDGET_TIMER_END_BW(identifier, op_name, nbytes) \
    AIDGET_TIMER_END_RATE(identifier, op_name, nbytes, (1024.f * 1024.f), "MiB/s")
#define AIDGET_TIMER_END_FLOPS(identifier, op_name, flops) \
    AIDGET_TIMER_END_RATE(identifier, op_name, flops, 1.0e6f, "MFLOPS")
#else
#define AIDGET_TIMER_BEGIN() ((void)0)
#define AIDGET_TIMER_END(identifier, op_name) ((void)0)
#define AIDGET_TIMER_END_BW(identifier, op_name, nbytes) ((void)0)
#define AIDGET_TIMER_END_FLOPS(identifier, op_name, flops) ((void)0)
#endif

#ifndef AIDGET_DUMP_MATCH_ID
#define AIDGET_DUMP_MATCH_ID (-1)
#endif

#if AIDGET_ENABLE_TENSOR_DUMP
#include "aidget_utils.h"
/* Inline helpers ensure each diagnostic argument is evaluated once. */
typedef enum {
    AIDGET_DUMP_KIND_F32,
    AIDGET_DUMP_KIND_I8,
    AIDGET_DUMP_KIND_U8
} aidget_dump_kind_t;

static inline void aidget_dump_buffer(int op_id, int match_id, const char *tag,
                                     const void *ptr, int len, aidget_dump_kind_t kind) {
    if (match_id >= 0 && op_id != match_id) return;
    AIDGET_LOGI("%s: identifier[%d] len=%d\n", tag, op_id, len);
    for (int i = 0; i < len; ++i) {
        switch (kind) {
        case AIDGET_DUMP_KIND_F32: AIDGET_LOGI("%f ", (double)((const float *)ptr)[i]); break;
        case AIDGET_DUMP_KIND_I8: AIDGET_LOGI("%d ", (int)((const int8_t *)ptr)[i]); break;
        case AIDGET_DUMP_KIND_U8: AIDGET_LOGI("%d ", (int)((const uint8_t *)ptr)[i]); break;
        }
    }
    AIDGET_LOGI("\n");
}

static inline void aidget_dump_tensor(int op_id, const char *tag, aidget_tensor_t *tensor) {
    if (AIDGET_DUMP_MATCH_ID >= 0 && op_id != AIDGET_DUMP_MATCH_ID) return;
    aidget_dump_buffer(op_id, AIDGET_DUMP_MATCH_ID, tag, tensor->p_tensor,
                       aidget_get_tensor_length(tensor), AIDGET_DUMP_KIND_F32);
}

static inline void aidget_dump_tensor_q(int op_id, const char *tag,
                                       aidget_tensor_q_t *tensor, aidget_dump_kind_t kind) {
    if (AIDGET_DUMP_MATCH_ID >= 0 && op_id != AIDGET_DUMP_MATCH_ID) return;
    aidget_dump_buffer(op_id, AIDGET_DUMP_MATCH_ID, tag, tensor->p_tensor,
                       aidget_get_tensor_q_length(tensor), kind);
}

#define AIDGET_DUMP_F32(op_id, match_id, tag, ptr, len) \
    aidget_dump_buffer((op_id), (match_id), (tag), (ptr), (len), AIDGET_DUMP_KIND_F32)
#define AIDGET_DUMP_I8(op_id, match_id, tag, ptr, len) \
    aidget_dump_buffer((op_id), (match_id), (tag), (ptr), (len), AIDGET_DUMP_KIND_I8)
#define AIDGET_DUMP_U8(op_id, match_id, tag, ptr, len) \
    aidget_dump_buffer((op_id), (match_id), (tag), (ptr), (len), AIDGET_DUMP_KIND_U8)
#define AIDGET_DUMP_TENSOR_F32(op_id, tag, tensor) \
    aidget_dump_tensor((op_id), (tag), (tensor))
#define AIDGET_DUMP_TENSOR_I8(op_id, tag, tensor) \
    aidget_dump_tensor_q((op_id), (tag), (tensor), AIDGET_DUMP_KIND_I8)
#define AIDGET_DUMP_TENSOR_U8(op_id, tag, tensor) \
    aidget_dump_tensor_q((op_id), (tag), (tensor), AIDGET_DUMP_KIND_U8)
#else
#define AIDGET_DUMP_F32(op_id, match_id, tag, ptr, len) ((void)0)
#define AIDGET_DUMP_TENSOR_F32(op_id, tag, tensor) ((void)0)
#define AIDGET_DUMP_I8(op_id, match_id, tag, ptr, len) ((void)0)
#define AIDGET_DUMP_TENSOR_I8(op_id, tag, tensor) ((void)0)
#define AIDGET_DUMP_U8(op_id, match_id, tag, ptr, len) ((void)0)
#define AIDGET_DUMP_TENSOR_U8(op_id, tag, tensor) ((void)0)
#endif

#endif /* AIDGET_DEBUG_H_ */
