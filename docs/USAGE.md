<p><a href="../README.md"><img src="./assets/aidget-logo.png" alt="Aidget" width="160"></a></p>

# Usage and deployment

[Project overview](../README.md) · [Environment](#python-environment) · [Local demo](#run-the-local-demo) · [Conversion](#convert-a-model) · [Deployment](#deployment-options)

Prepare the model on a development host, then deploy its generated C code with the Aidget runtime. Python is needed for conversion and host tools; it is not required on the inference device. Run the examples from the repository root unless stated otherwise.

For a complete first example with a bundled model, follow the [LeNet-5 beginner tutorial](./GETTING_STARTED.md).

## Python environment

Use **an existing Python installation, Conda, or venv** with Python 3.10 or later. In the commands below, `python` is the interpreter used for both dependency installation and conversion; substitute `python3` or its full path if needed.

If the current environment is suitable, install the converter dependencies directly:

```sh
python -m pip install -r requirements/converter.txt
```

Optional Conda setup:

```sh
conda create -n aidget python=3.12 pip
conda activate aidget
python -m pip install -r requirements/converter.txt
```

Optional venv setup, shown with POSIX shell activation:

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements/converter.txt
```

For a native Windows venv, PowerShell activation is `.\.venv\Scripts\Activate.ps1`. C build tools are configured separately.

## Run the local demo

With converter dependencies and the host build tools installed:

```sh
make demo PYTHON=python
```

This creates a small TFLite model locally, converts it to C, compiles it, and runs it. No model weights, TensorFlow, or PyTorch need to be downloaded. With an all-ones input, the model computes `y = x + [1, 2, 3, 4]`:

```text
Output 0 (tensor 2): [2, 3, 4, 5]
```

`Output 0` is the first output; `tensor 2` is its TFLite tensor index. Generated sources and build products are written to `build/demo/`.

## Platforms and toolchains

The portable C runtime supports integration into desktop, embedded Linux, RTOS, and bare-metal applications with a suitable target toolchain, C library functions, and application-provided memory. Optional acceleration must match the target CPU and backend.

The supplied Makefile and shell examples use GNU Make, POSIX utilities, and GCC/Clang-style compiler and linker options. Generated parameter headers use GNU-style alignment attributes. Native Windows/MSVC requires adaptation of the build rules and compiler-specific declarations; it is not a verified build path.

Other build systems can compile the runtime and generated model directly. Provide the target's memory and library services and, when diagnostics are enabled, logging and timing hooks as described in the [runtime integration guide](../runtime/include/README.md#diagnostics-and-mcu-platform-hooks).

## Convert a model

Open your `.tflite` file in [Netron](https://netron.app) to inspect its structure, operator indices, attributes, and input/output tensors. **Aidget preserves TFLite's zero-based operator indices** in generated operator configurations (`identifier`) and timing/debug logs, so you can locate the corresponding operator in Netron. The [beginner tutorial](./GETTING_STARTED.md) includes a LeNet-5 model graph as an example.

```sh
python tools/converter/converter.py /path/to/model.tflite my_model
```

The model name must begin with an ASCII letter and contain only letters, digits, and underscores. It becomes both the output filename prefix and the C symbol prefix.

| Option | Purpose |
| --- | --- |
| `--out-dir PATH` | Output directory; defaults to `models/generated` |
| `--alloc-method METHOD` | Static allocation algorithm; run `--help` for available methods |
| `--inplace` | Enable in-place reuse; validate numerical equivalence for the model |
| `--neon` | Retain the legacy eight-channel packed weight layout; native C execution, no bundled external assembly. See [backend details](./BACKENDS.md#native-arm-neon) |
| `--preserve-inputs` | Keep graph inputs intact through the end of inference |
| `--external-scratch` | Use a separate operator workspace region |

Each model produces `<name>.h`, `<name>_params.h`, and `<name>_demo.c`. Analysis CSV files and plots are written to `analysis/<name>/` within the output directory. Different model names have separate analysis results; converting the same name again replaces its previous outputs.

Models must have fixed shapes and one subgraph. The converter rejects known unsupported operators and options; validate generated outputs for your model. See [input requirements](../tools/converter/README.md#input-requirements) for current limitations.

```sh
python tools/converter/converter.py model.tflite my_model --out-dir build/my-model
make MODEL=my_model GENERATED_DIR=build/my-model
./build/aidget
```

After conversion fails, do not run a stale executable from an earlier build. Use `set -e` or conditional execution in scripts to stop subsequent steps on failure.

## Deployment options

All three integration routes use the same generated model and C interfaces. Choose the form that fits the application build:

| Route | Files integrated into the application | Typical use |
| --- | --- | --- |
| [C source](#integrate-c-source) | Runtime headers, selected runtime sources, and generated model headers | Firmware, RTOS, bare-metal, or an existing project build |
| [Static library](#integrate-a-static-library) | Runtime headers, `libaidget.a`, and generated model headers | Link-time integration into an executable or firmware image |
| [Shared library](#integrate-a-shared-library) | Runtime headers, a target shared library, and generated model headers | Systems with a dynamic loader, such as Linux or macOS |

`libaidget` contains the runtime operators and helpers, not a converted model. The examples below compile the generated host demo into the application. To distribute the model inside a library as well, see [model library interfaces](#model-library-interfaces). Shared libraries require target OS and loader support; bare-metal and typical MCU firmware use source or static-library integration.

### Integrate C source

Copy the following into your application or add them as source dependencies:

```text
runtime/include/                 Public headers
runtime/src/*.c                  Runtime utilities
runtime/src/common/*.c           Shared numerical helpers
runtime/src/operators/*.c        Portable operators
models/generated/my_model.h      Generated model implementation
models/generated/my_model_params.h  Generated parameters
```

Add `runtime/include/` and the generated-model directory to the include search path. Compile the selected `.c` files as C. Adapters in `runtime/src/backends/` are optional: add only the sources and dependencies for the selected backend.

For a complete host example after converting `my_model`:

```sh
mkdir -p build/source
cc -O3 -DAIDGET_OPT_SPEED=1 -DUSE_TENSORFLOW_ROUNDING -DUSE_FAST_EXP \
  -Iruntime/include -Imodels/generated \
  models/generated/my_model_demo.c \
  runtime/src/*.c runtime/src/common/*.c runtime/src/operators/*.c \
  -lm -o build/source/my_model_demo
./build/source/my_model_demo
```

In your application, replace `my_model_demo.c` with your own integration source. It provides a working reference for allocation, binding, input filling, execution, and cleanup. The flags above match the default portable speed configuration; keep converter/backend options consistent with the runtime. For size-sensitive builds, enable function/data sections and the target linker's unused-section removal as the Makefile does.

### Integrate a static library

Build the portable runtime archive; no Python or model file is needed for this step:

```sh
make BUILD_DIR=build/static
```

Link the generated demo against the archive:

```sh
cc -O3 -Iruntime/include -Imodels/generated \
  models/generated/my_model_demo.c build/static/libaidget.a \
  -lm -o build/static/my_model_demo
./build/static/my_model_demo
```

For deployment, link your own application objects first, then `libaidget.a`, then any required backend and system libraries. The archive must match the target architecture, ABI, compiler options, and runtime headers. Use `PROFILE=size` for the `-Os` runtime profile, or the default `PROFILE=speed` for `-O3`. Keep target builds in separate directories. If using CMSIS-NN or ESP-NN, follow the [backend link instructions](./BACKENDS.md).

### Integrate a shared library

The Makefile builds static archives. Use the following compiler commands for a shared runtime with the generated model in the application.

**Linux / ELF with GCC or Clang**

```sh
mkdir -p build/shared
cc -O3 -fPIC -shared \
  -DAIDGET_OPT_SPEED=1 -DUSE_TENSORFLOW_ROUNDING -DUSE_FAST_EXP \
  -Iruntime/include \
  runtime/src/*.c runtime/src/common/*.c runtime/src/operators/*.c \
  -Wl,-soname,libaidget.so -lm -o build/shared/libaidget.so
cc -O3 -Iruntime/include -Imodels/generated \
  models/generated/my_model_demo.c -Lbuild/shared -laidget \
  -Wl,-rpath,'$ORIGIN' -lm -o build/shared/my_model_demo
./build/shared/my_model_demo
```

**macOS with Clang**

```sh
mkdir -p build/shared
cc -O3 -fPIC -dynamiclib \
  -DAIDGET_OPT_SPEED=1 -DUSE_TENSORFLOW_ROUNDING -DUSE_FAST_EXP \
  -Iruntime/include \
  runtime/src/*.c runtime/src/common/*.c runtime/src/operators/*.c \
  -Wl,-install_name,@rpath/libaidget.dylib -lm -o build/shared/libaidget.dylib
cc -O3 -Iruntime/include -Imodels/generated \
  models/generated/my_model_demo.c -Lbuild/shared -laidget \
  -Wl,-rpath,@executable_path -lm -o build/shared/my_model_demo
./build/shared/my_model_demo
```

These examples place the executable and library in the same directory and record a relative runtime search path. Ship the matching library with the application; adjust the loader path if packaging changes. Any linked backend must also be compatible with the target shared-library build. A Windows DLL needs an appropriate target build, symbol exports, and loader configuration; the commands above do not provide a native MSVC/DLL recipe.

### Application execution and memory

The generated `<name>.h` contains **definitions**, including model state, address bindings, and a `static` runner. Include it in exactly one C translation unit. It already includes `<name>_params.h`; do not include the parameter definitions again from other files. Keep `*_demo.c` out of the runtime library because it defines `main()`.

Use the generated demo and `models/generated/analysis/my_model/resources.json` as the model-specific memory and input/output reference:

| Step | Interface or requirement |
| --- | --- |
| Reserve memory | `bytes.activation_arena` bytes for `tensor_memory_pool`; `bytes.scratch` bytes for `temp_buffer` when nonzero |
| Align storage | Use `AIDGET_MEMORY_ALIGN_DEFAULT` (64 bytes), as in the generated demo, for both regions; static arrays or target allocators are also suitable |
| Bind addresses | Call `my_model_address_initialize(memory_pool)` after assigning the regions |
| Fill inputs | Use `get_my_model_input(memory_pool, slot)` with each valid zero-based input slot and the model's actual data type and element count |
| Execute | Call `my_model_model_run()`; zero means success and a nonzero result indicates failure |
| Read outputs | Use `get_my_model_output(memory_pool, slot)` with the model's output type and shape; consume or copy results before storage is reused |
| Release | Keep storage valid through inference and output consumption; free it only when no longer bound for use |

`get_my_model_output_tensor_id(slot)` reads the original TFLite tensor ID from the selected output's metadata; it returns `-1` for an invalid slot. Output slots and tensor IDs are different indices.

Allocate once and reuse the same storage for repeated inference. Refill inputs before each call unless a deliberate compatible retention policy is used. Applications provide preprocessing, quantization, and explicit recurrent state. Input/output data accessors do not validate slot bounds. A generated model has one set of bindings: rebinding changes its pointers rather than creating another independent instance. Serialize access or provide separately isolated model state for concurrent use.

When scratch size is zero, leave `temp_buffer` as `NULL`; workspace is included in the activation arena. With `--external-scratch`, supply a separate region. Use the target allocator or linker script to place these regions in SRAM or external RAM.

### Model library interfaces

For a reusable model library, include the generated header in a small C adapter and expose declarations to the application. This also provides a C interface for a C++ caller. A minimal `model_api.h` is:

```c
#ifndef APP_MODEL_API_H
#define APP_MODEL_API_H
#include "aidget_types.h"
#ifdef __cplusplus
extern "C" {
#endif
void app_model_bind(aidget_memory_pool_t memory);
void *app_model_input(aidget_memory_pool_t memory, int slot);
int app_model_run(void);
void *app_model_output(aidget_memory_pool_t memory, int slot);
#ifdef __cplusplus
}
#endif
#endif
```

Its `model_api.c` implementation is:

```c
#include "model_api.h"
#include "my_model.h"

void app_model_bind(aidget_memory_pool_t memory) {
    my_model_address_initialize(memory);
}
void *app_model_input(aidget_memory_pool_t memory, int slot) {
    return get_my_model_input(memory, slot);
}
int app_model_run(void) {
    return my_model_model_run();
}
void *app_model_output(aidget_memory_pool_t memory, int slot) {
    return get_my_model_output(memory, slot);
}
```

Compile this adapter as C with the same include paths and relevant definitions as the generated demo. For static integration, archive the adapter object as `libmy_model.a` and link it before `libaidget.a`. For a combined model/runtime shared library, add `model_api.c` to the shared-runtime compiler command above and name the output and its soname/install name for that model. Do not add the generated demo. Export the adapter functions according to the target toolchain.

Consumers include `model_api.h` and the required runtime type declarations; they do not include the generated implementation or parameter headers. The adapter borrows application-owned memory, so the same sizing, alignment, slot, lifetime, and concurrency rules still apply. Distribute the model's input/output contract and required buffer sizes with the library. Rebuild the generated model and its adapter when conversion options, parameters, or runtime contracts change.

## Reference output validation

The generated demo uses all-ones inputs. Install a TensorFlow environment compatible with the host Python version, then run:

```sh
python -m pip install -r requirements/validation.txt
./build/aidget > result.txt
python -m pytest tools/check/tflite/consistency/consistency_check.py \
  --reference result.txt --input-mode ones
```

The checker uses a fixed synthetic input with tolerances of `1e-4` for floating-point outputs and 1 LSB for INT8/UINT8 outputs. Validate full-model accuracy separately with representative data and target hardware.

Pass a `.txt` or `.json` file with `--reference`. Model paths are relative to the command's working directory. See the [result format documentation](../tools/check/tflite/consistency/README.md).

## Cross-compilation and target integration

Convert the model on the host, then build with the target toolchain:

```sh
cp make.inc.example make.inc
# Edit make.inc: set CROSS_COMPILE, target flags, and required kernel paths.
make MODEL=my_model BUILD_DIR=build/target
```

Alternatively, set `CC` and `AR` explicitly on the command line. Use separate `BUILD_DIR` values for different toolchains. Copy the resulting executable to its intended target; a cross-compiled binary generally cannot run on the development host.

For bare-metal and RTOS projects, follow [source integration](#integrate-c-source) using the board's application build and memory services. Logging, timing, and diagnostic assertions are disabled by default; see [runtime diagnostics and platform hooks](../runtime/include/README.md#diagnostics-and-mcu-platform-hooks) to enable them. Board SDK setup and flashing use the target's own tools.

## Troubleshooting

| Symptom | Action |
| --- | --- |
| Model file not found | Provide an existing model path, or start with `make demo`; pretrained weights are not bundled. |
| `Missing Python dependency` | Run `python -m pip install -r requirements/converter.txt` with the same interpreter used for conversion. |
| Missing `<name>_demo.c` | Convert the model first; check that `MODEL` and `GENERATED_DIR` match the conversion output. |
| Output differs from the reference | Check inputs, data types, quantization parameters, and model version before inspecting individual operators. |
| `Unsupported operators` | Implement the missing support or export a supported graph; do not ignore the error. |
| Suspected stale output after changing options | Check `BUILD_DIR`; if necessary, rebuild after `make clean BUILD_DIR=...`. |
| Only the C runtime is needed | Run `make`; Python packages are not required. |

## Parameter storage and resource reports

Weights use writable storage by default. Select `const` explicitly to emit read-only weight arrays:

```sh
python tools/converter/converter.py model.tflite my_model --weight-storage writable
python tools/converter/converter.py model.tflite my_model --weight-storage const
```

Both modes preserve weight bytes, order, and alignment. The target linker determines Flash, PSRAM, or SRAM placement; measure memory use and access costs on the device.

Precomputed quantization arrays have a separate `--quantization-storage const|writable` policy, which defaults to `const`. See the [converter guide](../tools/converter/README.md#esp-nn-and-coefficient-placement) for details.

A resource report is written to:

```text
models/generated/analysis/my_model/resources.json
```

The report distinguishes total parameter bytes, including auxiliary quantization data, packing and alignment; read-only and writable parameters; zero-initialized parameters; activation capacity; and scratch. `ram_lower_bound` covers only these known components. It excludes configuration structures, tensor descriptors, stack, allocator overhead, and linker padding. Unmeasured quantities are `null`, not zero.

`memory_reuse` records the tensor pool size without reuse, the planned size with reuse, and the saved bytes and percentage. The allocation chart displays the same comparison. The baseline sums the planner's allocation sizes, including any pooled workspace and recorded padding; it excludes weights, external scratch, stack, and allocator/linker overhead. RESHAPE aliases are counted once. Savings are `(without - with) / without × 100%`; a zero baseline yields `null` for the percentage.

After linking the final firmware ELF, add section statistics with the development dependencies installed:

```sh
python tools/check/measure_elf_resources.py firmware.elf \
  --report models/generated/analysis/my_model/resources.json
```

The tool measures code, read-only data, initialized writable data, and BSS from a linked ELF. It excludes debug sections, image padding, the bootloader, and dynamic stack/heap peaks. Arenas reserved in BSS and parameters already appear in these section totals; do not count them twice. Use the linker map and device measurements for physical placement and stack peaks.
