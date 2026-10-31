# Copyright (c) 2023-2026 Midea.
# SPDX-License-Identifier: Apache-2.0

"""ESP-NN adapter validation with unchanged official ANSI kernels on the host.

Target-specific SIMD dispatch requires separate validation on the device.
These tests use independent scalar expectations, dilation, batches, offsets, and
workspace guards rather than reproducing the adapter's lowering implementation.
"""

import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
# Test dependencies are fixed repository-local checkouts, never environment paths.
NN = ROOT / "third_party/esp-nn"
pytestmark = pytest.mark.skipif(
    not NN.exists(), reason="Official ESP-NN checkout required"
)


@pytest.mark.parametrize("per_channel", [False, True])
def test_convolution_against_scalar_with_workspace_guards(tmp_path, per_channel):
    text = (ROOT / "tests/runtime/fixtures/depthwise_activation.c").read_text()
    text = text.replace(
        "#include <assert.h>", "#include <assert.h>\n#include <string.h>"
    )
    text = text.replace(
        "    aidget_conv_2d_q_config_t conv={0};",
        """    _Alignas(16) unsigned char scratch[4*KH*KW*C+16];
    memset(scratch,0xa5,sizeof(scratch));
    aidget_conv_2d_q_config_t conv={0};
    conv.p_temp_buffer=scratch;""",
    )
    if per_channel:
        text = text.replace(
            "int32_t multiplier=1073741824, shift=1;",
            """int32_t multiplier[18],shift[18];
    for(int i=0;i<18;++i){multiplier[i]=1073741824;shift[i]=1;}""",
        )
        text = text.replace("conv.per_tensor=1;", "conv.per_tensor=0;").replace(
            "depth.per_tensor=1;", "depth.per_tensor=0;"
        )
        text = text.replace(
            "conv.scale_factor=&multiplier; conv.scale_shift=&shift;",
            "conv.scale_factor=multiplier; conv.scale_shift=shift;",
        )
        text = text.replace(
            "depth.scale_factor=&multiplier; depth.scale_shift=&shift;",
            "depth.scale_factor=multiplier; depth.scale_shift=shift;",
        )
    text = text.replace(
        "        assert(guarded[0]==91",
        """        for(unsigned i=4*KH*KW*C;i<sizeof(scratch);++i) assert(scratch[i]==0xa5);
        assert(guarded[0]==91""",
    )
    source = tmp_path / "reference.c"
    source.write_text(text)
    exe = tmp_path / "reference"
    sources = [
        "runtime/src/common/common.c",
        "runtime/src/aidget_utils.c",
        "runtime/src/operators/conv_2d_q.c",
        "runtime/src/operators/depthwise_conv_2d_q.c",
        "runtime/src/backends/esp_nn.c",
        str(NN / "src/fully_connected/esp_nn_fully_connected_ansi.c"),
    ]
    subprocess.run(
        [
            "cc",
            "-O3",
            "-DUSE_TENSORFLOW_ROUNDING",
            "-DAIDGET_ESP_NN=1",
            "-DCONFIG_NN_ANSI_C=1",
            "-Iruntime/include",
            f"-I{NN}/include",
            f"-I{NN}/src/common",
            str(source),
            *sources,
            "-lm",
            "-o",
            str(exe),
        ],
        cwd=ROOT,
        check=True,
    )
    subprocess.run([str(exe)], check=True)


def test_official_workspace_queries_are_required(tmp_path):
    from int8_model import convolution_model

    from converter.utils.scratch import scratch_sizes
    from converter.utils.tflite_model import load_model

    path = tmp_path / "conv.tflite"
    path.write_bytes(convolution_model())
    model = load_model(path)
    with pytest.raises(ValueError, match="official workspace query"):
        scratch_sizes(model, esp_nn=True, esp_nn_native=True)
    with pytest.raises(ValueError, match="operator index"):
        scratch_sizes(model, workspace_overrides={-1: 16})
    with pytest.raises(ValueError, match="nonnegative"):
        scratch_sizes(model, workspace_overrides={0: -16})


def test_elementwise_and_pool_match_native_with_guards(tmp_path):
    source = tmp_path / "ops.c"
    source.write_text("""#include <stdio.h>
#include <assert.h>
#include "aidget.h"
int main(void){
 enum{N=120};int8_t x[N],y[N],guard[N+2];
 for(int i=0;i<N;++i){x[i]=(i*37)%256-128;y[i]=(i*53)%256-128;}
 aidget_tensor_q_t a={0,{2,3,5,4},-5,0.025f,x};
 aidget_tensor_q_t b={1,{2,3,5,4},7,0.03125f,y};
 aidget_tensor_q_t o={2,{2,3,5,4},-11,0.05f,guard+1};
 aidget_add_q_config_t add={0};add.input[0]=&a;add.input[1]=&b;add.output=&o;
 for(int act=0;act<4;++act){guard[0]=91;guard[N+1]=92;add.activation=act;
 assert(!aidget_add_q(&add));assert(guard[0]==91&&guard[N+1]==92);fwrite(guard+1,1,N,stdout);}
 o.zero_point=a.zero_point;o.scale=a.scale;
 aidget_average_pool_2d_q_config_t pool={0};pool.input=&a;pool.output=&o;
 pool.filter_size=(aidget_matrix_t){3,3};pool.stride_size=(aidget_matrix_t){1,1};pool.padding_size=(aidget_matrix_t){1,1};
 for(int act=0;act<4;++act){guard[0]=91;guard[N+1]=92;pool.activation=act;
 assert(!aidget_average_pool_2d_q(&pool));assert(guard[0]==91&&guard[N+1]==92);fwrite(guard+1,1,N,stdout);}
}
""")
    outputs = []
    for enabled in [0, 1]:
        exe = tmp_path / f"ops-{enabled}"
        subprocess.run(
            [
                "cc",
                "-O3",
                "-DUSE_TENSORFLOW_ROUNDING",
                f"-DAIDGET_ESP_NN={enabled}",
                "-DCONFIG_NN_ANSI_C=1",
                "-Iruntime/include",
                f"-I{NN}/include",
                f"-I{NN}/src/common",
                str(source),
                "runtime/src/aidget_utils.c",
                "runtime/src/operators/add_q.c",
                "runtime/src/operators/average_pool_2d_q.c",
                str(NN / "src/basic_math/esp_nn_add_ansi.c"),
                str(NN / "src/pooling/esp_nn_avg_pool_ansi.c"),
                "-lm",
                "-o",
                str(exe),
            ],
            cwd=ROOT,
            check=True,
        )
        outputs.append(subprocess.check_output([str(exe)]))
    assert outputs[0] == outputs[1]
