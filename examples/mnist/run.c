/*
 * Copyright (c) 2023-2026 Midea.
 * SPDX-License-Identifier: Apache-2.0
 */

/* Native tutorial runner: one FP32 image, repeated inference, JSON results. */
#define _POSIX_C_SOURCE 200809L
#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <windows.h>
#else
#include <time.h>
#endif

#include "aidget.h"
#include "mnist.h"

#ifndef MNIST_ARENA_BYTES
#error "Build with evaluate.py to set memory sizes from resources.json."
#endif

enum { INPUT_ELEMENTS = 32 * 32, OUTPUT_ELEMENTS = 10 };
_Static_assert(sizeof(float) == 4, "The example requires 32-bit float.");

static double monotonic_ms(void) {
#ifdef _WIN32
    LARGE_INTEGER count, frequency;
    if (!QueryPerformanceFrequency(&frequency) || !QueryPerformanceCounter(&count)) {
        return -1.0;
    }
    return 1000.0 * (double)count.QuadPart / (double)frequency.QuadPart;
#else
    struct timespec value;
    if (clock_gettime(CLOCK_MONOTONIC, &value) != 0) {
        return -1.0;
    }
    return 1000.0 * (double)value.tv_sec + (double)value.tv_nsec / 1000000.0;
#endif
}

static long parse_count(const char *text, long minimum) {
    char *end;
    errno = 0;
    long value = strtol(text, &end, 10);
    if (errno || end == text || *end || value < minimum || value > 1000000) {
        return -1;
    }
    return value;
}

int main(int argc, char **argv) {
    if (argc != 4) {
        printf("Usage: %s input.f32 warmup runs\n", argv[0]);
        return EXIT_FAILURE;
    }
    long warmup = parse_count(argv[2], 0);
    long runs = parse_count(argv[3], 1);
    if (warmup < 0 || runs < 0) {
        printf("warmup must be 0..1000000; runs must be 1..1000000.\n");
        return EXIT_FAILURE;
    }

    float image[INPUT_ELEMENTS];
    FILE *file = fopen(argv[1], "rb");
    if (!file) {
        printf("Cannot open input: %s\n", strerror(errno));
        return EXIT_FAILURE;
    }
    size_t count = fread(image, sizeof(float), INPUT_ELEMENTS, file);
    int extra = fgetc(file);
    int read_error = ferror(file);
    fclose(file);
    if (count != INPUT_ELEMENTS || extra != EOF || read_error) {
        printf("Input must contain exactly 1024 native-endian FP32 values.\n");
        return EXIT_FAILURE;
    }
    for (size_t i = 0; i < INPUT_ELEMENTS; ++i) {
        if (!isfinite(image[i])) {
            printf("Input contains NaN or infinity.\n");
            return EXIT_FAILURE;
        }
    }

    int status = EXIT_FAILURE;
    aidget_memory_pool_t memory = {0};
    double *samples = calloc((size_t)runs, sizeof(double));
    memory.tensor_memory_pool = aidget_memory_calloc_align(MNIST_ARENA_BYTES, AIDGET_MEMORY_ALIGN_DEFAULT);
#if MNIST_SCRATCH_BYTES > 0
    memory.temp_buffer = aidget_memory_calloc_align(MNIST_SCRATCH_BYTES, AIDGET_MEMORY_ALIGN_DEFAULT);
    if (!memory.temp_buffer) {
        printf("Scratch allocation failed.\n");
        goto cleanup;
    }
#endif
    if (!samples || !memory.tensor_memory_pool) {
        printf("Memory allocation failed.\n");
        goto cleanup;
    }
    mnist_address_initialize(memory);
    float *input = get_mnist_input(memory, 0);
    float *output = get_mnist_output(memory, 0);

    for (long i = 0; i < warmup + runs; ++i) {
        /* The planner may reuse input storage. Refill it before EVERY call. */
        memcpy(input, image, sizeof(image));
        double start = i >= warmup ? monotonic_ms() : 0.0;
        int result = mnist_model_run();
        double end = i >= warmup ? monotonic_ms() : 0.0;
        if (result != 0) {
            printf("Inference failed with status %d.\n", result);
            goto cleanup;
        }
        if (i >= warmup) {
            if (start < 0.0 || end < start) {
                printf("Monotonic clock failed.\n");
                goto cleanup;
            }
            samples[i - warmup] = end - start;
        }
    }
    for (size_t i = 0; i < OUTPUT_ELEMENTS; ++i) {
        if (!isfinite(output[i])) {
            printf("Output contains NaN or infinity.\n");
            goto cleanup;
        }
    }
    printf("{\"output\":[");
    for (size_t i = 0; i < OUTPUT_ELEMENTS; ++i) {
        printf("%s%.9g", i ? "," : "", (double)output[i]);
    }
    printf("],\"latency_ms\":[");
    for (long i = 0; i < runs; ++i) {
        printf("%s%.9g", i ? "," : "", samples[i]);
    }
    printf("]}\n");
    status = EXIT_SUCCESS;

cleanup:
    free(samples);
    if (memory.temp_buffer) aidget_memory_free_align(memory.temp_buffer);
    if (memory.tensor_memory_pool) aidget_memory_free_align(memory.tensor_memory_pool);
    return status;
}
