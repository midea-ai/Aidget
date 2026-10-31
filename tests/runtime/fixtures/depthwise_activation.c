/*
 * Copyright (c) 2023-2026 Midea.
 * SPDX-License-Identifier: Apache-2.0
 */

/* Quantized activation limits are real-valued bounds, not integer offsets. */
#include <assert.h>
#include "aidget.h"

static void check_dilated_convolutions(int depth_multiplier) {
    enum { B=2, H=3, W=4, C=9, KH=3, KW=2 };
    const int N=C*depth_multiplier, OUT=B*H*W*N;
    int8_t input[B*H*W*C], weights[N*KH*KW*C], guarded[OUT+2];
    for (int i=0; i<B*H*W*C; ++i) input[i] = i % 5 - 2;
    for (int i=0; i<N*KH*KW*C; ++i) weights[i] = i % 7 - 3;
    int32_t multiplier=1073741824, shift=1;
    float scale=0.25f;
    aidget_tensor_q_t in={0,{B,H,W,C},1,0.25f,input};
    aidget_tensor_q_t out={1,{B,H,W,N},-3,0.25f,guarded+1};
    aidget_conv_2d_q_config_t conv={0};
    conv.input=&in; conv.output=&out; conv.p_weight=weights;
    conv.filter_size=(aidget_matrix_t){KH,KW};
    conv.stride_size=(aidget_matrix_t){1,1};
    conv.dilation_size=(aidget_matrix_t){2,2};
    conv.padding_size=(aidget_matrix_t){2,1};
    conv.filter_zero_point=-2; conv.per_tensor=1;
    conv.scale_factor=&multiplier; conv.scale_shift=&shift; conv.bias_scale=&scale;
    aidget_depthwise_conv_2d_q_config_t depth={0};
    depth.input=&in; depth.output=&out; depth.p_weight=weights;
    depth.filter_size=conv.filter_size; depth.stride_size=conv.stride_size;
    depth.dilation_size=conv.dilation_size; depth.padding_size=conv.padding_size;
    depth.per_tensor=1; depth.depth_multiplier=N/C;
    depth.scale_factor=&multiplier; depth.scale_shift=&shift; depth.bias_scale=&scale;
    for (int variant=0; variant<3; ++variant) {
        int is_depth=variant==2; conv.filter_zero_point=variant==0 ? -2 : 0;
        guarded[0]=91; guarded[OUT+1]=92;
        assert((is_depth ? aidget_depthwise_conv_2d_q(&depth) : aidget_conv_2d_q(&conv)) == 0);
        for (int b=0; b<B; ++b) for (int y=0; y<H; ++y) for (int x=0; x<W; ++x)
            for (int oc=0; oc<N; ++oc) {
                int sum=0;
                for (int ky=0; ky<KH; ++ky) for (int kx=0; kx<KW; ++kx) {
                    int iy=y+2*ky-2, ix=x+2*kx-1;
                    if (iy<0 || iy>=H || ix<0 || ix>=W) continue;
                    if (is_depth) {
                        int ic=oc/(N/C);
                        sum += (input[((b*H+iy)*W+ix)*C+ic]-1) * weights[(ky*KW+kx)*N+oc];
                    } else for (int ic=0; ic<C; ++ic) {
                        sum += (input[((b*H+iy)*W+ix)*C+ic]-1) * (weights[((oc*KH+ky)*KW+kx)*C+ic]-conv.filter_zero_point);
                    }
                }
                int expected=AIDGET_MAX(-128,AIDGET_MIN(127,sum-3));
                assert(guarded[1+((b*H+y)*W+x)*N+oc] == expected);
            }
        assert(guarded[0]==91 && guarded[OUT+1]==92);
    }
}

int main(void) {
    check_dilated_convolutions(1);
    check_dilated_convolutions(2);
    int8_t input[] = {-100, -16, -4, 0, 4, 16, 64, 100};
    int8_t output[10] = {91, 0, 0, 0, 0, 0, 0, 0, 0, 92};
    int8_t weights[] = {1};
    int32_t multiplier = 1073741824, shift = 1;
    float bias_scale = 0.25f;
    aidget_tensor_q_t in = {0, {2, 1, 4, 1}, 0, 0.25f, input};
    aidget_tensor_q_t out = {1, {2, 1, 4, 1}, -3, 0.25f, output + 1};
    aidget_depthwise_conv_2d_q_config_t config = {0};
    config.input = &in;
    config.output = &out;
    config.p_weight = weights;
    config.filter_size = config.stride_size = config.dilation_size = (aidget_matrix_t){1, 1};
    config.depth_multiplier = 1;
    config.per_tensor = 1;
    config.scale_factor = &multiplier;
    config.scale_shift = &shift;
    config.bias_scale = &bias_scale;
    for (int activation = 0; activation <= 3; ++activation) {
        config.activation = activation;
        assert(aidget_depthwise_conv_2d_q(&config) == 0);
        int low = activation == 2 ? -7 : (activation ? -3 : -128);
        int high = activation == 2 ? 1 : (activation == 3 ? 21 : 127);
        for (int i = 0; i < 8; ++i) {
            int expected = input[i] - 3;
            if (expected < low) expected = low;
            if (expected > high) expected = high;
            assert(output[i + 1] == expected);
        }
        assert(output[0] == 91 && output[9] == 92);
    }
    return 0;
}
