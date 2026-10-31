# Copyright (c) 2023-2026 Midea.
# SPDX-License-Identifier: Apache-2.0

"""Exercise incremental builds with small C fixtures, without model downloads."""

import shutil
import subprocess
import time
from pathlib import Path

import pytest

MAKEFILE = Path(__file__).resolve().parents[2] / "makefile"
pytestmark = pytest.mark.skipif(
    not shutil.which("make") or not shutil.which("cc") or not shutil.which("ar"),
    reason="Native make, C compiler and archiver are required",
)


@pytest.fixture
def project(tmp_path):
    include = tmp_path / "runtime/include"
    source = tmp_path / "runtime/src"
    models = tmp_path / "models/generated"
    for directory in (include, source, models):
        directory.mkdir(parents=True)
    (include / "value.h").write_text("#define VALUE 7\nint runtime_value(void);\n")
    (source / "value.c").write_text(
        '#include "value.h"\n'
        "#ifndef EXTRA\n#define EXTRA 0\n#endif\n"
        "int runtime_value(void) { return VALUE + EXTRA; }\n"
    )
    for name in ("first", "second"):
        (models / f"{name}_demo.c").write_text(
            '#include <stdio.h>\n#include "value.h"\n'
            f'int main(void) {{ printf("{name} %d\\n", runtime_value()); return 0; }}\n'
        )
    return tmp_path


def make(project, *args, ok=True):
    result = subprocess.run(
        ["make", "-f", str(MAKEFILE), "-j2", *args],
        cwd=project,
        text=True,
        capture_output=True,
        check=False,
    )
    if ok:
        assert result.returncode == 0, result.stdout + result.stderr
    else:
        assert result.returncode != 0, result.stdout + result.stderr
    return result


def output(project):
    return subprocess.check_output([str(project / "build/aidget")], text=True).strip()


def test_switching_back_to_previously_built_model_relinks(project):
    for name in ("first", "second", "first"):
        make(project, f"MODEL={name}")
        assert output(project) == f"{name} 7"


def test_header_changes_recompile_and_noop_preserves_objects(project):
    make(project, "MODEL=first")
    obj = project / "build/obj/runtime/src/value.o"
    before = obj.stat().st_mtime_ns
    make(project, "MODEL=first")
    assert obj.stat().st_mtime_ns == before
    # macOS ships Make 3.81, which compares file timestamps at second precision.
    time.sleep(1.1)
    (project / "runtime/include/value.h").write_text(
        "#define VALUE 29\nint runtime_value(void);\n"
    )
    make(project, "MODEL=first")
    assert output(project) == "first 29"


def test_compile_flags_invalidate_existing_objects(project):
    make(project, "MODEL=first")
    make(project, "MODEL=first", "CPPFLAGS=-DEXTRA=9")
    assert output(project) == "first 16"
    make(project, "MODEL=first")
    assert output(project) == "first 7"


@pytest.mark.parametrize("option_name", ["MATMUL_BLOCK4", "GEMM_ROW2", "CONV_PACK4"])
def test_matmul_option_invalidates_objects_and_rejects_typos(project, option_name):
    source = project / "runtime/src/value.c"
    source.write_text(
        f"#ifndef AIDGET_{option_name}\n#define AIDGET_{option_name} 0\n#endif\n"
        f"int runtime_value(void) {{ return AIDGET_{option_name}; }}\n"
    )
    for option, expected in [("0", 0), ("1", 1), ("0", 0)]:
        make(project, "MODEL=first", f"{option_name}={option}")
        assert output(project) == f"first {expected}"
    make(project, f"{option_name}=yes", ok=False)


def test_removed_sources_do_not_remain_in_archive(project):
    extra = project / "runtime/src/obsolete.c"
    extra.write_text("int obsolete(void) { return 1; }\n")
    make(project)
    archive = str(project / "build/libaidget.a")
    assert "obsolete.o" in subprocess.check_output(["ar", "t", archive], text=True)
    extra.unlink()
    make(project)
    assert "obsolete.o" not in subprocess.check_output(["ar", "t", archive], text=True)


def test_library_only_and_missing_model_fails(project):
    make(project, "CHECK=0")
    assert (project / "build/libaidget.a").exists()
    assert not (project / "build/aidget").exists()
    make(project, "MODEL=missing", ok=False)
    assert not (project / "build/aidget").exists()


def test_alternate_build_directory(project):
    make(project, "BUILD_DIR=build/native", "MODEL=first")
    binary = project / "build/native/aidget"
    assert subprocess.check_output([str(binary)], text=True).strip() == "first 7"
    assert not (project / "build/libaidget.a").exists()


def test_cmsis_dependency_is_optional_and_switch_invalidates_objects(project):
    make(project, "CMSIS_NN=yes", ok=False)
    make(project, "CMSIS_NN=1", "CMSIS_NN_PATH=missing", ok=False)
    dependency = project / "cmsis/Include"
    dependency.mkdir(parents=True)
    (dependency / "arm_nnfunctions.h").write_text("/* Test dependency marker. */\n")
    kernels = project / "cmsis/Source/TestFunctions"
    kernels.mkdir(parents=True)
    (kernels / "stub.c").write_text("int arm_test_stub(void) { return 0; }\n")
    (project / "runtime/src/value.c").write_text(
        "#ifndef AIDGET_CMSIS_NN\n#define AIDGET_CMSIS_NN 0\n#endif\n"
        "int runtime_value(void) { return AIDGET_CMSIS_NN; }\n"
    )
    for enabled in [0, 1, 0]:
        make(project, "MODEL=first", f"CMSIS_NN={enabled}", "CMSIS_NN_PATH=cmsis")
        assert output(project) == f"first {enabled}"


def test_cmsis_archive_is_separate_and_unused_kernel_is_not_linked(project):
    include = project / "cmsis/Include"
    source = project / "cmsis/Source/TestFunctions"
    include.mkdir(parents=True)
    source.mkdir(parents=True)
    (include / "arm_nnfunctions.h").write_text("int arm_test_used(void);\n")
    (source / "used.c").write_text(
        "int arm_test_used(void) { return 42; }\nint arm_test_unused_section(void) { return 123; }\n"
    )
    (source / "unused.c").write_text("int arm_test_unused(void) { return 99; }\n")
    (project / "runtime/src/value.c").write_text(
        '#include "arm_nnfunctions.h"\nint runtime_value(void) { return arm_test_used(); }\n'
    )
    make(project, "MODEL=first", "CMSIS_NN=1", "CMSIS_NN_PATH=cmsis")
    assert output(project) == "first 42"

    def symbols(path):
        return subprocess.check_output(["nm", str(path)], text=True)

    vendor = symbols(project / "build/libcmsis-nn.a")
    assert "arm_test_used" in vendor and "arm_test_unused" in vendor
    runtime = subprocess.check_output(
        ["ar", "t", str(project / "build/libaidget.a")], text=True
    )
    assert "used.o" not in runtime and "unused.o" not in runtime
    deployed = symbols(project / "build/aidget")
    assert "arm_test_used" in deployed and "arm_test_unused" not in deployed
    assert "arm_test_unused_section" not in deployed


def test_direct_row2_is_explicit_and_invalidates_objects(project):
    (project / "runtime/src/value.c").write_text(
        "#ifndef AIDGET_CONV_ROW2\n#define AIDGET_CONV_ROW2 0\n#endif\n"
        "int runtime_value(void) { return AIDGET_CONV_ROW2; }\n"
    )
    make(project, "CONV_ROW2=1", ok=False)
    make(project, "CONV_ROW2=yes", ok=False)
    for value in ("0", "1", "0"):
        make(
            project,
            "MODEL=first",
            "CONV_PACK4=1",
            "CONV_DIRECT=1",
            f"CONV_ROW2={value}",
        )
        assert output(project) == f"first {value}"
