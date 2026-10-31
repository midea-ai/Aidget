/*
 * Copyright (c) 2023-2026 Midea.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "aidget.h"

/* NHWC FP32, with explicit TFLite coordinate modes. No temporary buffer. */
int aidget_resize_bilinear(aidget_resize_bilinear_config_t *configs) {
    const int *in = configs->input->tensor_shape;
    const int *out = configs->output->tensor_shape;
    const float *input = configs->input->p_tensor;
    float *output = configs->output->p_tensor;
    const float sy = configs->align_corners && out[1] > 1 ? (float)(in[1] - 1) / (out[1] - 1) : (float)in[1] / out[1];
    const float sx = configs->align_corners && out[2] > 1 ? (float)(in[2] - 1) / (out[2] - 1) : (float)in[2] / out[2];
    for (int n = 0; n < out[0]; ++n) {
        for (int y = 0; y < out[1]; ++y) {
            float fy = configs->half_pixel_centers ? (y + .5f) * sy - .5f : y * sy;
            if (fy < 0.f) {
                fy = 0.f;
            }
            int y0 = (int)fy;
            if (y0 >= in[1]) {
                y0 = in[1] - 1;
            }
            int y1 = y0 + 1 < in[1] ? y0 + 1 : y0;
            float wy = fy - y0;
            for (int x = 0; x < out[2]; ++x) {
                float fx = configs->half_pixel_centers ? (x + .5f) * sx - .5f : x * sx;
                if (fx < 0.f) {
                    fx = 0.f;
                }
                int x0 = (int)fx;
                if (x0 >= in[2]) {
                    x0 = in[2] - 1;
                }
                int x1 = x0 + 1 < in[2] ? x0 + 1 : x0;
                float wx = fx - x0;
                for (int c = 0; c < in[3]; ++c) {
                    float a = input[((n * in[1] + y0) * in[2] + x0) * in[3] + c];
                    float b = input[((n * in[1] + y0) * in[2] + x1) * in[3] + c];
                    float d = input[((n * in[1] + y1) * in[2] + x0) * in[3] + c];
                    float e = input[((n * in[1] + y1) * in[2] + x1) * in[3] + c];
                    float top = a + (b - a) * wx;
                    float bottom = d + (e - d) * wx;
                    *output++ = top + (bottom - top) * wy;
                }
            }
        }
    }
    return 0;
}
