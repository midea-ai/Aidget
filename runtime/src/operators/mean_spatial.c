/*
 * Copyright (c) 2023-2026 Midea.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "aidget.h"

/* FP32 NHWC reduction over H,W. Separate symbol keeps the trailing-axis
 * kernel and its deployed size unchanged when this path is not selected. */
int aidget_mean_spatial(aidget_mean_config_t *configs) {
    const int *shape = configs->input->tensor_shape;
    const int channels = shape[3], spatial = shape[1] * shape[2];
    const float *input = configs->input->p_tensor;
    float *output = configs->output->p_tensor;
    for (int n = 0; n < shape[0]; ++n) {
        for (int c = 0; c < channels; ++c) {
            output[c] = 0.f;
        }
        for (int p = 0; p < spatial; ++p) {
            for (int c = 0; c < channels; ++c) {
                output[c] += input[p * channels + c];
            }
        }
        for (int c = 0; c < channels; ++c) {
            output[c] /= spatial;
        }
        input += spatial * channels;
        output += channels;
    }
    return 0;
}
