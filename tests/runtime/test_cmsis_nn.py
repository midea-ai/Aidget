# Copyright (c) 2023-2026 Midea.
# SPDX-License-Identifier: Apache-2.0

"""Optional CMSIS-NN backend: real TFLite comparisons and workspace canaries."""

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
import tflite
from int8_model import convolution_model
from test_tflite_alignment import single_op_model

from converter.pipeline import ConversionOptions, convert_model

litert = pytest.importorskip("ai_edge_litert.interpreter")
Interpreter, OpResolverType = litert.Interpreter, litert.OpResolverType

ROOT = Path(__file__).resolve().parents[2]
# Test dependencies are fixed repository-local checkouts, never environment paths.
CMSIS = ROOT / "third_party/CMSIS-NN"
pytestmark = pytest.mark.skipif(not CMSIS.exists(), reason="CMSIS-NN checkout required")


@pytest.fixture(scope="module")
def backend(tmp_path_factory):
    build = tmp_path_factory.mktemp("cmsis-build")
    subprocess.run(
        ["make", "-j8", "CMSIS_NN=1", f"CMSIS_NN_PATH={CMSIS}", f"BUILD_DIR={build}"],
        cwd=ROOT,
        check=True,
        stdout=subprocess.DEVNULL,
    )
    return build / "libaidget.a"


@pytest.mark.parametrize("external", [False, True])
@pytest.mark.parametrize(
    "model",
    ["CONV_2D", "DEPTHWISE_CONV_2D", "pool_relu1", "pool_relu6"],
)
def test_model_against_tflite(tmp_path, backend, model, external):
    if model.startswith("pool_"):
        path = tmp_path / "pool.tflite"
        path.write_bytes(
            single_op_model(
                "AVERAGE_POOL_2D",
                [2, 5, 4, 3],
                activation=2 if model == "pool_relu1" else 3,
                dtype=tflite.TensorType.INT8,
            )
        )
    else:
        path = tmp_path / "conv.tflite"
        path.write_bytes(convolution_model(model, per_channel=True))
    ref = Interpreter(
        model_path=str(path), experimental_op_resolver_type=OpResolverType.BUILTIN_REF
    )
    ref.allocate_tensors()
    inp, out = ref.get_input_details()[0], ref.get_output_details()[0]
    data = bytearray(path.read_bytes())
    graph = tflite.Model.GetRootAsModel(data, 0).Subgraphs(0)
    for i in range(graph.TensorsLength()):
        tensor = graph.Tensors(i)
        if tensor.ShapeSignatureLength():
            signature = tensor.ShapeSignatureAsNumpy()
            signature[signature < 0] = tensor.ShapeAsNumpy()[signature < 0]
    path = tmp_path / "static.tflite"
    path.write_bytes(data)
    result = convert_model(
        ConversionOptions(
            path,
            "check",
            tmp_path / "gen",
            "greedy_llf",
            weight_storage="const",
            external_scratch=external,
            cmsis_nn=True,
        )
    )
    report = json.loads(result.paths.resource_report.read_text())
    assert report["int8_backend"] == "cmsis-nn-scalar-dsp"
    n, s = max(1, result.tensor_memory_pool_size), max(1, result.temp_buffer_size)
    source = tmp_path / "run.c"
    source.write_text(f"""#include <stdio.h>
#include <string.h>
#include "check.h"
static _Alignas(16) unsigned char arena[{n}+32], scratch[{s}+32];
int main(int argc, char **argv) {{
    memset(arena, 0xa5, sizeof(arena)); memset(scratch, 0xa5, sizeof(scratch));
    aidget_memory_pool_t m = {{arena, scratch}};
    check_address_initialize(m);
    FILE *f = fopen(argv[1], "rb");
    fread(get_check_input(m, 0), 1, {int(np.prod(inp["shape"]))}, f); fclose(f);
    if (check_model_run()) return 2;
    for (int i=0; i<32; ++i) if (arena[{n}+i]!=0xa5 || scratch[{s}+i]!=0xa5) return 3;
    f = fopen(argv[2], "wb"); fwrite(get_check_output(m, 0), 1, {int(np.prod(out["shape"]))}, f); fclose(f);
    return 0;
}}""")
    exe = tmp_path / "run"
    command = [
        "cc",
        "-O3",
        "-DAIDGET_CMSIS_NN=1",
        "-Iruntime/include",
        f"-I{result.paths.output_dir}",
        str(source),
        str(backend),
        str(backend.with_name("libcmsis-nn.a")),
        "-lm",
        "-o",
        str(exe),
    ]
    subprocess.run(command, cwd=ROOT, check=True)
    # Matching compile/conversion is mandatory even if the model contains only FC.
    mismatch = subprocess.run(
        [x for x in command if x != "-DAIDGET_CMSIS_NN=1"],
        cwd=ROOT,
        capture_output=True,
        check=False,
    )
    assert mismatch.returncode != 0 and b"workspace does not match" in mismatch.stderr
    rng = np.random.default_rng(1729)
    for values in [
        np.full(inp["shape"], inp["quantization"][1], np.int8),
        rng.integers(-128, 128, size=inp["shape"], dtype=np.int8),
    ]:
        values.tofile(tmp_path / "input")
        subprocess.run(
            [str(exe), str(tmp_path / "input"), str(tmp_path / "output")], check=True
        )
        actual = np.fromfile(tmp_path / "output", np.int8).astype(np.int32)
        ref.set_tensor(inp["index"], values)
        ref.invoke()
        expected = ref.get_tensor(out["index"]).flatten().astype(np.int32)
        # CMSIS-NN's documented two-stage integer rounding can differ by a few LSB.
        assert np.max(np.abs(actual - expected)) <= 4


def test_dilated_multibatch_and_native_fallback(tmp_path, backend):
    # Reuse the independent scalar reference with per-channel scales so CMSIS
    # handles symmetric cases; the asymmetric case must take native fallback.
    fixture = (ROOT / "tests/runtime/fixtures/depthwise_activation.c").read_text()
    fixture = fixture.replace(
        "int32_t multiplier=1073741824, shift=1;",
        """
    int32_t multiplier[18], shift[18];
    for (int i=0; i<18; ++i) { multiplier[i]=1073741824; shift[i]=1; }
    _Alignas(16) unsigned char workspace[4*((KH*KW*C+3)/4*4)+16];
    memset(workspace, 0xa5, sizeof(workspace));
    """,
    )
    fixture = fixture.replace(
        "#include <assert.h>", "#include <assert.h>\n#include <string.h>"
    )
    fixture = fixture.replace(
        "conv.per_tensor=1;", "conv.per_tensor=0; conv.p_temp_buffer=workspace;"
    )
    fixture = fixture.replace("depth.per_tensor=1;", "depth.per_tensor=0;")
    fixture = fixture.replace(
        "conv.scale_factor=&multiplier; conv.scale_shift=&shift;",
        "conv.scale_factor=multiplier; conv.scale_shift=shift;",
    )
    fixture = fixture.replace(
        "depth.scale_factor=&multiplier; depth.scale_shift=&shift;",
        "depth.scale_factor=multiplier; depth.scale_shift=shift;",
    )
    fixture = fixture.replace("config.per_tensor = 1;", "config.per_tensor = 0;")
    fixture = fixture.replace(
        "assert(guarded[0]==91",
        "for (int i=sizeof(workspace)-16; i<sizeof(workspace); ++i) assert(workspace[i]==0xa5);\n        assert(guarded[0]==91",
    )
    source = tmp_path / "reference.c"
    source.write_text(fixture)
    exe = tmp_path / "reference"
    subprocess.run(
        [
            "cc",
            "-O3",
            "-DAIDGET_CMSIS_NN=1",
            "-Iruntime/include",
            str(source),
            str(backend),
            str(backend.with_name("libcmsis-nn.a")),
            "-lm",
            "-o",
            str(exe),
        ],
        cwd=ROOT,
        check=True,
    )
    subprocess.run([str(exe)], check=True)


def test_cpp_linkage(tmp_path, backend):
    source = tmp_path / "link.cc"
    source.write_text("""#include "aidget_cmsis_nn.h"
int main() {
    aidget_fully_connected_q_config_t c = {};
    c.reordering = true;
    return aidget_cmsis_fully_connected_q(&c) == 1 ? 0 : 1;
}
""")
    exe = tmp_path / "link"
    subprocess.run(
        [
            "c++",
            "-DAIDGET_CMSIS_NN=1",
            "-Iruntime/include",
            str(source),
            str(backend),
            str(backend.with_name("libcmsis-nn.a")),
            "-o",
            str(exe),
        ],
        cwd=ROOT,
        check=True,
    )
    subprocess.run([str(exe)], check=True)


def test_optional_timers_cover_cmsis_elementwise_paths(tmp_path, backend):
    source = tmp_path / "timers.c"
    source.write_text("""#include <assert.h>
#include "aidget.h"
int main(void) {
    int8_t x[2]={1,2}, z[2]={3,4}, y[2]={0};
    aidget_tensor_q_t a={0,{1,1,1,2},0,0.5f,x}, b={1,{1,1,1,2},0,0.5f,z};
    aidget_tensor_q_t out={2,{1,1,1,2},0,0.25f,y};
    aidget_add_q_config_t add={.input={&a,&b},.output=&out};
    aidget_mul_q_config_t mul={.input={&a,&b},.output=&out};
    assert(aidget_add_q(&add)==0 && y[0]==8 && y[1]==12);
    assert(aidget_mul_q(&mul)==0 && y[0]==3 && y[1]==8);
    return 0;
}
""")
    exe = tmp_path / "timers"
    subprocess.run(
        [
            "cc",
            "-O3",
            "-DAIDGET_CMSIS_NN=1",
            "-DAIDGET_ENABLE_TIME_TEST=1",
            "-Iruntime/include",
            f"-I{CMSIS}/Include",
            str(source),
            "runtime/src/operators/add_q.c",
            "runtime/src/operators/mul_q.c",
            str(backend),
            str(backend.with_name("libcmsis-nn.a")),
            "-lm",
            "-o",
            str(exe),
        ],
        cwd=ROOT,
        check=True,
    )
    result = subprocess.run([str(exe)], check=True, capture_output=True, text=True)
    assert "add_q" in result.stdout and "mul_q" in result.stdout
