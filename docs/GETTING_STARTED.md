<p><a href="../README.md"><img src="./assets/aidget-logo.png" alt="Aidget" width="160"></a></p>

# Getting started with a random LeNet-5 model

**English** · [简体中文](./GETTING_STARTED.zh-CN.md)

Follow this tutorial to convert a TFLite model, build a C application, check its outputs, and measure inference performance. No board or dataset is required.

**This model has random, untrained weights. It cannot recognize handwritten digits or perform any useful prediction task.** The example demonstrates deployment and numerical consistency, not MNIST accuracy.

## 1. Prepare the environment

Run all commands from the **Aidget repository root**, where the main `makefile` is located. Use an existing Python environment, Conda, or venv; [environment setup](./USAGE.md#python-environment) covers these choices.

You need Python 3.10 or later with compatible packages, GNU Make, a native GCC/Clang-compatible C toolchain with link-time optimization (LTO) support, and `ar`. These shell commands use a POSIX environment. On Windows, WSL provides that environment; native MSVC requires a separate build setup. See [platforms and toolchains](./USAGE.md#platforms-and-toolchains).

```sh
python --version
make --version
cc --version
python -m pip install -r examples/mnist/requirements.txt
```

The requirements include conversion tools and the [LiteRT interpreter](https://developers.google.com/edge/litert/migration) used to check TFLite outputs. TensorFlow is needed only if you regenerate the model in the next step. None of these Python packages run in the deployed C application.

## 2. Use or regenerate the model

The ready-to-use model is [lenet5_random.tflite](../examples/mnist/lenet5_random.tflite), approximately 244 KiB. You can use it directly and continue to step 3.

Its LeNet-5 structure is:

| Stage | Output shape, including batch |
| --- | --- |
| FP32 grayscale input | `1 × 32 × 32 × 1` |
| 5×5 Conv, 6 channels, Tanh | `1 × 28 × 28 × 6` |
| 2×2 average pooling | `1 × 14 × 14 × 6` |
| 5×5 Conv, 16 channels, Tanh | `1 × 10 × 10 × 16` |
| 2×2 average pooling | `1 × 5 × 5 × 16` |
| 5×5 Conv, 120 channels, Tanh | `1 × 1 × 1 × 120` |
| Flatten; Dense 84, Tanh | `1 × 84` |
| Dense 10, Softmax | `1 × 10` |

The input layout is NHWC: batch, height, width, channels. This example takes **32×32** inputs, not raw 28×28 MNIST images.

Open [Netron](https://netron.app), choose **Open Model…**, and select `examples/mnist/lenet5_random.tflite` to inspect the model graph. Click an operator to view its index, attributes, input/output shapes, and data types.

**Aidget preserves TFLite's zero-based operator indices.** The `identifier` in each generated operator configuration and the operator numbers in timing/debug logs correspond to the same operators in Netron. Use these indices to locate an operator when checking numerical differences or performance. Tensor indices, such as `tensor 20` in the demo output below, identify tensors separately.

<details>
<summary>View the bundled LeNet-5 model graph</summary>

![Netron graph of the bundled random LeNet-5 TFLite model](../examples/mnist/lenet5_random.tflite.png)

This image is a static overview; open the `.tflite` file in Netron for operator indices and full attributes.

</details>

To generate the model yourself:

```sh
python -m pip install tensorflow
python examples/mnist/generate_model.py
```

[generate_model.py](../examples/mnist/generate_model.py) defines the network, initializes it with seed `42`, and exports FP32 TFLite using the [TensorFlow converter](https://www.tensorflow.org/api_docs/python/tf/lite/TFLiteConverter). It does not train, download MNIST, or load pretrained weights. The bundled file was generated with TensorFlow 2.21.0; other versions may produce different files. After regenerating, repeat conversion, compilation, and consistency checks. Use `--output PATH` to save a separate copy or `--seed N` to change the random initialization.

## 3. Convert TFLite to C

```sh
python tools/converter/converter.py examples/mnist/lenet5_random.tflite mnist \
  --out-dir build/mnist/generated/speed --weight-storage writable --conv-pack4
```

`mnist` is the generated C symbol prefix. Keep this name: the example application calls those functions. This tutorial uses **Aidget(speed)** with portable FP32 kernels. `--conv-pack4` prepares convolution weights for the packed kernels enabled in the next step.

`--weight-storage writable` explicitly selects the converter's default storage policy. For this model, the resource report lists 246,448 bytes (about 241 KiB) of writable parameters, in addition to the tensor pool. To reduce parameter RAM, use `--weight-storage const` and repeat conversion and compilation. Storage policy is independent of the speed/size profile: `const` is not inherently slower, but Flash/cache behavior can affect latency. Actual placement and performance depend on the linker and target; measure both policies on your device.

The conversion writes:

| File under `build/mnist/generated/speed/` | Purpose |
| --- | --- |
| `mnist.h` | Tensor bindings and model execution function |
| `mnist_params.h` | Prepared model parameters |
| `mnist_demo.c` | Runnable example with an all-ones input |
| `analysis/mnist/resources.json` | Parameter, activation, and scratch sizes |
| `analysis/mnist/tensor_lifetime_offset.png` / `.svg` / `.csv` | Allocation chart, scalable vector chart, and underlying allocation data |

With the bundled model and default planner, the conversion reports:

```text
Tensor pool: 37632 bytes; scratch: 0 bytes
```

Scratch is already included in the tensor pool in this configuration. If you change the model or conversion options, use the newly generated report for buffer sizes.

### Memory reuse analysis

The allocation chart shows one overview with this comparison for the bundled model:

| Tensor pool | Bytes |
| --- | ---: |
| Without reuse | 66,960 |
| With reuse | 37,632 |
| Saved | 29,328 (**43.80%**) |

The baseline sums the planner's allocation sizes, including pooled workspace and recorded padding. It excludes weights, external scratch, stack, and allocator/linker overhead; RESHAPE aliases are counted once. Savings are `(without - with) / without × 100%`. The same values are saved under `memory_reuse` in `resources.json`.

IDs are shown only where they fit. Small blocks remain in the chart; use SVG zoom/tooltips or the CSV for their full details.

## 4. Build and run the C application

```sh
python examples/mnist/evaluate.py build --profile speed
./build/mnist/speed/aidget
```

The build helper invokes the repository Makefile to compile the runtime as `libaidget.a` and link the generated demo. It also compiles [run.c](../examples/mnist/run.c), the application used for validation and timing, with memory sizes read from `resources.json`. Both use the portable C backend. `--cc clang` or `--cc gcc` selects another native compiler.

The helper applies these settings to both applications:

| Setting | `speed` (default) | `size` (optional) |
| --- | --- | --- |
| Compiler optimization | `-O3`, `AIDGET_OPT_SPEED=1` | `-Os` |
| Link-time optimization | `LTO=1` (`-flto`) | `LTO=1` (`-flto`) |
| Packed convolution weights | `CONV_PACK4=1` | `CONV_PACK4=0` |
| FP32 GEMM / matrix multiplication | `GEMM_ROW2=1`, `MATMUL_BLOCK4=1` | Both disabled |

These are the portable FP32 settings used by Aidget(speed) in the [Raspberry Pi comparison](./benchmarks/raspberry-pi-zero-w.md). This host tutorial does not enable board-specific backends or reproduce target-device measurements. The helper reads `build/mnist/generated/<profile>/` and rejects a mismatched weight layout.

The demo output includes:

```text
Output 0 (tensor 20): [0.0555046014, 0.120418303, 0.0860635713, 0.104777932, 0.110618643, 0.115247361, 0.0640889481, 0.108116403, 0.126379192, 0.108785063]
```

Small numerical differences are normal across toolchains. These ten values are outputs of the random network, **not meaningful digit probabilities**. `Output 0` is the first model output; `tensor 20` is its TFLite tensor index.

The application allocates aligned storage, binds tensor addresses, fills the input, calls `mnist_model_run()`, and reads the output. It refills the input before **every** invocation because the planner may reuse its storage. Generated `mnist.h` contains definitions and belongs in exactly one C source file.

## 5. Check numerical consistency

```sh
python examples/mnist/evaluate.py check --profile speed
```

The checker feeds identical FP32 inputs to the compiled Aidget application and LiteRT's `BUILTIN_REF` kernels. It checks all ten outputs for 12 inputs: zeros, ones, a ramp, a checkerboard, and eight random inputs generated with seed `42`. Each Aidget case includes one warmup and three subsequent calls to exercise buffer reuse.

Success ends with:

```text
PASS: 12 synthetic inputs; all 10 outputs within 0.0001.
```

The comparison uses maximum absolute error with a tolerance of `1e-4`. Per-case outputs and errors are saved in `build/mnist/speed/consistency.json`. Failure returns a nonzero exit status; inspect the report before benchmarking. Passing establishes agreement on these synthetic inputs, not recognition accuracy.

## 6. Measure performance

```sh
python examples/mnist/evaluate.py benchmark --profile speed --warmup 20 --runs 200
```

The C application performs 20 warmups and times 200 subsequent calls with a monotonic clock. Each call uses the same all-ones input. Input restoration, allocation, file access, process startup, and printing are outside the measured interval; the two clock reads add a small overhead.

The command prints mean, median, and p95 latency, inference-only calls per second, and buffer sizes. `build/mnist/speed/benchmark.json` contains every timing sample, resource sizes, weight storage policy, build settings, compiler information, and the model/build identifiers.

| Result | Interpretation |
| --- | --- |
| Mean / median latency | Average / middle measured call duration |
| p95 latency | 95th percentile of the measured calls |
| Calls per second | `1000 / mean_ms`; excludes application preprocessing and transport |
| Activation arena / scratch | Required model buffers; excludes stack and application state |
| Runner file bytes | Host executable file size, including model and test program; not MCU Flash usage |

These are measurements on **your host**, not ESP32 or Raspberry Pi results. Close other demanding applications and run comparisons sequentially. Repeated calls in one process do not measure variability across independent runs.

To compare Aidget(size), convert the same TFLite model into a separate directory **without `--conv-pack4`**, then build and evaluate it:

```sh
python tools/converter/converter.py examples/mnist/lenet5_random.tflite mnist \
  --out-dir build/mnist/generated/size --weight-storage writable
python examples/mnist/evaluate.py build --profile size
python examples/mnist/evaluate.py check --profile size
python examples/mnist/evaluate.py benchmark --profile size --warmup 20 --runs 200
```

Compare `build/mnist/speed/benchmark.json` with `build/mnist/size/benchmark.json`. Keep the same weight storage policy in both conversions to compare the profiles. Which tradeoff is preferable depends on the processor and compiler.

## 7. Integrate into your application

Step 4 already demonstrates deployment through a static runtime library. For direct source integration, compile the same generated demo with the runtime sources:

```sh
cc -O3 -flto -DAIDGET_OPT_SPEED=1 \
  -DAIDGET_CONV_PACK4=1 -DAIDGET_GEMM_ROW2=1 -DAIDGET_MATMUL_BLOCK4=1 \
  -DUSE_TENSORFLOW_ROUNDING -DUSE_FAST_EXP \
  -Iruntime/include -Ibuild/mnist/generated/speed \
  build/mnist/generated/speed/mnist_demo.c \
  runtime/src/*.c runtime/src/common/*.c runtime/src/operators/*.c \
  -lm -o build/mnist/source_demo
./build/mnist/source_demo
```

For your own application, replace the demo with your entry point and follow the allocation, binding, and inference sequence in [run.c](../examples/mnist/run.c). Integrate `runtime/include/`, the required runtime sources or target-built library, and both generated headers. Keep converter options and runtime compiler settings consistent.

For an MCU or RTOS, compile with the board's toolchain and build system. Replace host file input with application data and use the board's allocator or aligned static storage. Supply a board timer if measuring performance. Python, LiteRT, and the `.tflite` file are not needed by the resulting C application. Run numerical validation again after porting, and measure latency, stack, and final firmware sections on the target.

See [usage and deployment](./USAGE.md#deployment-options) for static/shared model-library interfaces and [cross-compilation](./USAGE.md#cross-compilation-and-target-integration) for target builds.

## Troubleshooting

| Problem | Action |
| --- | --- |
| Missing Python module | Install the requirements with the same interpreter used to run the commands. TensorFlow is optional for model regeneration. |
| `make`, `cc`, or `ar` missing | Install the native C build tools; Python environment activation does not install them. |
| Missing `resources.json` or generated header | Complete step 3 before building. |
| Model/code mismatch or files changed since compilation | Repeat steps 3–5 in order after changing the model or conversion options. |
| Weight layout does not match the profile | Convert with `--conv-pack4` for speed, or without it for size. Keep the generated files in separate profile directories. |
| Build failure | Read `build/mnist/<profile>/build.log`. The helper builds for the host and overrides local cross-compilation settings. |
| Consistency failure | Check model/build matching and inspect per-case errors; do not raise the tolerance merely to obtain a pass. |
| Unexpected digit predictions | The model is untrained; no output is a valid recognition result. |
