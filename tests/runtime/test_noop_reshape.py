# Copyright (c) 2023-2026 Midea.
# SPDX-License-Identifier: Apache-2.0

"""Shape aliasing stays live; no-op calls/configs are diagnostic-only."""

import subprocess
from pathlib import Path

import pytest
from test_input_storage import reshape_relu_chain

from converter.pipeline import ConversionOptions, convert_model

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("only", [False, True])
@pytest.mark.parametrize("preserve", [False, True])
@pytest.mark.parametrize("diagnostic", [None, "AIDGET_ENABLE_TIME_TEST", "AIDGET_ENABLE_TENSOR_DUMP"])
def test_reshape_elision(tmp_path, only, preserve, diagnostic):
    model = tmp_path / "chain.tflite"
    model.write_bytes(reshape_relu_chain(reshape_only=only))
    result = convert_model(
        ConversionOptions(
            model, "chain", tmp_path / "gen", "greedy_llf", preserve_inputs=preserve
        )
    )
    code = tmp_path / "run.c"
    code.write_text(f"""#include <assert.h>
#include "chain.h"
#if AIDGET_ENABLE_TIME_TEST || AIDGET_ENABLE_TENSOR_DUMP
int aidget_reshape(aidget_reshape_config_t *config) {{
    assert(config->input->p_tensor==config->output->p_tensor);
    return -17;
}}
#endif
_Alignas(16) unsigned char arena[{result.tensor_memory_pool_size}];
int main(void) {{
    aidget_memory_pool_t m={{arena,NULL}};
    chain_address_initialize(m);
    float *x=get_chain_input(m,0);
    x[0]=-3.f;x[1]=-1.f;x[2]=0.f;x[3]=4.f;
    assert(chain_tensor_0.p_tensor==chain_tensor_2.p_tensor);
    assert(chain_model_run()=={(-17 if diagnostic else 0)});
    {'return 0;' if diagnostic else f'float *y=get_chain_output(m,0); assert(y[0]=={(-3 if only else 0)}.f && y[3]==4.f);return 0;'}
}}
""")
    exe = tmp_path / "run"
    command = [
        "cc",
        "-Os",
        "-Wall",
        "-Werror",
        "-Iruntime/include",
        f"-I{result.paths.output_dir}",
        str(code),
        "runtime/src/operators/relu.c",
        "runtime/src/aidget_utils.c",
        "-lm",
        "-o",
        str(exe),
    ]
    if diagnostic:
        command.append(f"-D{diagnostic}=1")
    # No reshape.c or reshape stub is linked in production.
    subprocess.run(command, cwd=ROOT, check=True)
    subprocess.run([str(exe)], check=True)
    symbols = subprocess.check_output(["nm", str(exe)], text=True)
    assert ("chain_op_0_reshape_config" in symbols) == bool(diagnostic)
    assert ("aidget_reshape" in symbols) == bool(diagnostic)
