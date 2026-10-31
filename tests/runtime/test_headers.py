# Copyright (c) 2023-2026 Midea.
# SPDX-License-Identifier: Apache-2.0

"""Public headers must work alone, from C++, and with optional MCU diagnostics."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
INCLUDE = ROOT / "runtime/include"
pytestmark = pytest.mark.skipif(not shutil.which("cc"), reason="C compiler required")


def run(*args):
    result = subprocess.run(args, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


@pytest.mark.parametrize("header", sorted(p.name for p in INCLUDE.glob("*.h")))
@pytest.mark.parametrize("compiler,standard", [("cc", "c99"), ("c++", "c++11")])
def test_headers_are_self_contained(tmp_path, header, compiler, standard):
    if not shutil.which(compiler):
        pytest.skip(f"{compiler} required")
    source = tmp_path / ("include.cpp" if compiler == "c++" else "include.c")
    source.write_text(f'#include "{header}"\n#include "{header}"\nint main(void) {{ return 0; }}\n')
    run(compiler, f"-std={standard}", "-Wall", "-Wextra", "-Werror",
        "-pedantic", "-fsyntax-only", f"-I{INCLUDE}", str(source))


@pytest.fixture
def runtime_objects(tmp_path):
    objects = []
    for name in ("aidget_utils.c", "common/common.c"):
        obj = tmp_path / (Path(name).stem + ".o")
        run("cc", "-std=c99", f"-I{INCLUDE}", "-c",
            str(ROOT / "runtime/src" / name), "-o", str(obj))
        objects.append(str(obj))
    return objects


def test_cpp_links_to_c_helpers(tmp_path, runtime_objects):
    if not shutil.which("c++"):
        pytest.skip("C++ compiler required")
    source = tmp_path / "client.cpp"
    source.write_text('''#include <cstring>
#include "aidget.h"
int main() {
    aidget_tensor_t tensor = {0, {1, 2, 3, 4}, nullptr};
    const char *version = aidget_get_version();
    if (aidget_get_tensor_length(&tensor) != 24 || std::strcmp(version, "1.0.0")) return 1;
    if (aidget_saturating_rounding_doubling_high_mul(0, 42) != 0) return 2;
    if (aidget_multiply_by_quantized_multiplier(0, 0, 0) != 0) return 3;
    return 0;
}
''')
    exe = tmp_path / "client"
    run("c++", "-std=c++11", f"-I{INCLUDE}", str(source), *runtime_objects,
        "-lm", "-o", str(exe))
    run(str(exe))


def test_runtime_and_converter_versions_agree(tmp_path, runtime_objects):
    from converter.utils.save_model_to_header import AIDGET_VERSION

    source = tmp_path / "version.c"
    source.write_text('''#include <stdio.h>
#include "aidget.h"
int main(void) {
    printf("%s\\n%d.%d.%d\\n", aidget_get_version(),
           AIDGET_VERSION_MAJOR, AIDGET_VERSION_MINOR, AIDGET_VERSION_PATCH);
    return 0;
}
''')
    exe = tmp_path / "version"
    run("cc", f"-I{INCLUDE}", str(source), *runtime_objects, "-lm", "-o", str(exe))
    assert run(str(exe)).splitlines() == [".".join(map(str, AIDGET_VERSION))] * 2


@pytest.mark.parametrize("diagnostics", [0, 1])
def test_public_headers_preserve_application_macros(tmp_path, diagnostics):
    source = tmp_path / "host.c"
    source.write_text('''#define MIN(x, y) 17
#define MAX(x, y) 19
#define LOGI(...) 21
#define LOGE(...) 23
#define LOGD(...) 25
#define ENABLE_LOGGING 27
static int messages;
#define AIDGET_LOGI(...) do { ++messages; } while (0)
#define AIDGET_LOGE(...) do { ++messages; } while (0)
#include "aidget.h"
int main(void) {
    if (MIN(0, 0) != 17 || MAX(0, 0) != 19 || LOGI() != 21 || LOGE() != 23 || LOGD() != 25) return 1;
    if (ENABLE_LOGGING != 27) return 2;
    AIDGET_LOGI("info");
    AIDGET_LOGE("error");
    return messages != 2 * AIDGET_ENABLE_LOGGING;
}
''')
    exe = tmp_path / "host"
    run("cc", "-Werror", f"-DAIDGET_ENABLE_LOGGING={diagnostics}", f"-I{INCLUDE}",
        str(source), "-o", str(exe))
    run(str(exe))


def test_diagnostics_evaluate_arguments_once(tmp_path, runtime_objects):
    source = tmp_path / "debug.c"
    source.write_text('''#include <assert.h>
#include <stdint.h>
static uint64_t ticks;
static uint64_t clock_us(void) { ticks += 1000; return ticks; }
#define AIDGET_ENABLE_TIME_TEST 1
#define AIDGET_ENABLE_ASSERTS 1
#define AIDGET_ENABLE_TENSOR_DUMP 1
#define AIDGET_TIME_US() clock_us()
#include "aidget_debug.h"
int main(void) {
    int side_effect = 0;
    float values[] = {1.f, 2.f};
    aidget_tensor_t tensors[] = {{0, {1, 1, 1, 2}, values}};
    aidget_tensor_t *tensor = tensors;
    if (1) AIDGET_ASSERT(++side_effect); else return 1;
    assert(side_effect == 1);
    AIDGET_DUMP_F32(0, -1, "raw", values, ++side_effect);
    assert(side_effect == 2);
    AIDGET_DUMP_TENSOR_F32(0, "tensor", tensor++);
    assert(tensor == tensors + 1);
    AIDGET_TIMER_BEGIN();
    AIDGET_TIMER_END(0, "timer");
    AIDGET_TIMER_END_BW(0, "bw", 1024 * 1024);
    AIDGET_TIMER_END_FLOPS(0, "flops", 1000000);
    assert(ticks == 4000);
    assert(AIDGET_UP_DIV(7, 4) == 2 && AIDGET_ROUND_UP(7, 4) == 8);
    return 0;
}
''')
    exe = tmp_path / "debug"
    run("cc", "-std=c99", "-Wall", "-Wextra", "-Werror", f"-I{INCLUDE}",
        str(source), *runtime_objects, "-lm", "-o", str(exe))
    output = run(str(exe))
    assert "tensor: identifier[0] len=2" in output
    assert "1.0000 ms" in output
    assert "500.00 MiB/s" in output


def test_disabled_diagnostics_do_not_evaluate_arguments(tmp_path):
    source = tmp_path / "disabled.c"
    source.write_text('''#include "aidget_debug.h"
int main(void) {
    int count = 0;
    AIDGET_TIMER_BEGIN();
    AIDGET_TIMER_END(++count, "time");
    AIDGET_TIMER_END_BW(++count, "bw", ++count);
    AIDGET_TIMER_END_FLOPS(++count, "flops", ++count);
    AIDGET_DUMP_F32(++count, ++count, "f", 0, ++count);
    AIDGET_DUMP_I8(++count, ++count, "i", 0, ++count);
    AIDGET_DUMP_U8(++count, ++count, "u", 0, ++count);
    AIDGET_DUMP_TENSOR_F32(++count, "f", 0);
    AIDGET_DUMP_TENSOR_I8(++count, "i", 0);
    AIDGET_DUMP_TENSOR_U8(++count, "u", 0);
    AIDGET_LOGD("%d", ++count);
    AIDGET_LOGI("%d", ++count);
    AIDGET_LOGE("%d", ++count);
    AIDGET_ASSERT(++count);
    return count;
}
''')
    exe = tmp_path / "disabled"
    run("cc", "-std=c99", "-Wall", "-Wextra", "-Werror", f"-I{INCLUDE}",
        str(source), "-o", str(exe))
    assert run(str(exe)) == ""


def test_quantization_dumps_int8_values(tmp_path, runtime_objects):
    source = tmp_path / "quantization.c"
    source.write_text('''#include "aidget.h"
int main(void) {
    float values[] = {-1.f, 2.f};
    int8_t quantized[2], requantized[2];
    aidget_tensor_t input = {0, {1, 1, 1, 2}, values};
    aidget_tensor_q_t output = {1, {1, 1, 1, 2}, 0, 1.f, quantized};
    aidget_tensor_q_t final = {2, {1, 1, 1, 2}, 0, 1.f, requantized};
    aidget_quantize_config_t q = {0};
    aidget_requantize_config_t r = {0};
    q.input = &input;
    q.output = &output;
    r.input = &output;
    r.output = &final;
    if (aidget_quantize(&q) || aidget_requantize(&r)) return 1;
    return requantized[0] != -1 || requantized[1] != 2;
}
''')
    exe = tmp_path / "quantization"
    kernels = [str(ROOT / f"runtime/src/operators/{name}.c")
               for name in ("quantize", "requantize")]
    run("cc", "-std=c99", "-Werror=incompatible-pointer-types",
        "-DAIDGET_ENABLE_TENSOR_DUMP", f"-I{INCLUDE}", str(source),
        *kernels, *runtime_objects, "-lm", "-o", str(exe))
    output = run(str(exe))
    assert output.count("len=2\n-1 2 \n") == 2


def test_default_header_has_no_io_math_or_debug_headers(tmp_path):
    source = tmp_path / "headers.c"
    source.write_text('#include "aidget.h"\n')
    dependencies = run("cc", "-M", f"-I{INCLUDE}", str(source))
    for header in ("stdio.h", "stdlib.h", "string.h", "math.h", "assert.h", "sys/time.h"):
        assert header not in dependencies


def test_deployment_archive_has_no_diagnostic_dependencies(tmp_path):
    if not shutil.which("make") or not shutil.which("nm") or not shutil.which("ar"):
        pytest.skip("make, nm and ar required")
    # No optimization: the preprocessor must remove diagnostics, not the linker.
    run("make", "-C", str(ROOT), "-j2", f"BUILD_DIR={tmp_path / 'build'}",
        "CFLAGS=-O0", "AIDGET_ENABLE_LOGGING=0", "AIDGET_ENABLE_ASSERTS=0",
        "AIDGET_ENABLE_DEBUG_PRINTF=0", "AIDGET_ENABLE_TIME_TEST=0", "AIDGET_ENABLE_TENSOR_DUMP=0")
    archive = tmp_path / "build/libaidget.a"
    symbols = run("nm", "-u", str(archive))
    forbidden = ("printf", "puts", "putchar", "gettimeofday", "assert", "abort")
    for line in symbols.splitlines():
        if line.strip() and not line.rstrip().endswith(":"):
            assert not any(name in line for name in forbidden), line
    contents = archive.read_bytes()
    for diagnostic in (b"Error for %s", b"MiB/s", b"MFLOPS"):
        assert diagnostic not in contents
    # Archive exports must not collide with application-owned helper symbols.
    defined = run("nm", "-g", str(archive))
    for line in defined.splitlines():
        match = re.search(r"\b[TDBRSC]\s+_?([A-Za-z][A-Za-z0-9_]*)$", line)
        if match:
            assert match[1].startswith("aidget_"), line
