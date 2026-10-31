# Aidget converter

Convert a fixed-shape, single-subgraph TFLite model into C:

```sh
python tools/converter/converter.py model.tflite net --out-dir models/generated
```

Install `requirements/converter.txt` first. For environment setup, generated files, and deployment, see the [usage guide](../../docs/USAGE.md). Run `--help` for the complete option list. Model and output paths are relative to the calling directory.

## Input requirements

Use a fixed-shape TFLite model with one subgraph and constant parameters. ONNX import, dynamic shapes, control-flow subgraphs, and variable tensors are unsupported. Preflight also rejects incomplete ARG_MAX integer-output/axis handling, NEON transpose convolution, UINT8 conversion, and other known unsupported type/operator combinations.

Validate generated outputs against the source model. Floating-point kernels, including the fast Softmax exponential, can differ within numerical tolerances; see [reference output validation](../../docs/USAGE.md#reference-output-validation).

`analysis/<name>/model_analysis.png` shows the reported compute distribution in execution order. Large graphs use fewer labels in the PNG, prioritizing the most expensive operators. Open `model_analysis.svg` in a browser to scroll through every operator at fixed row spacing and hover for full names and values; the CSV retains the underlying data.

## Memory planning

The default `minimalloc_py` planner assigns static offsets to tensors and operator workspace. Workspace is 16-byte aligned and shares the activation pool with tensors whose lifetimes do not overlap. In `analysis/<name>/resources.json`, `activation_arena` includes this workspace, `scratch` is zero, and `scratch_operators` lists individual requirements. Alternative planners are selected with `--alloc-method`.

`tensor_lifetime_offset.png` and `.svg` show one allocation overview. The header compares **Without reuse** (the sum of planned allocation sizes), **With reuse** (the arena capacity), and **Saved** (`(without - with) / without × 100%`). The same values are recorded in `resources.json` under `memory_reuse`.

The comparison includes any pooled workspace and padding recorded by the planner. It excludes weights, external scratch, stack, and allocator/linker overhead; RESHAPE aliases are not counted again. A zero baseline displays `N/A` for the percentage (`null` in JSON).

IDs appear only where they fit inside their blocks. Open the SVG in a browser to zoom and hover for every allocation's ID, lifetime, offset, and size; the CSV retains all values.

### Graph input lifetimes

All inputs are live from the start of inference; their storage can be reused after the last read. Outputs remain live until inference completes. Refill inputs before each invocation.

Use `--preserve-inputs` to retain inputs through the end of inference, for example when reusing a sample or maintaining a sliding window. It may increase pool capacity; the application still manages window updates. The resource report records `input_lifetime` as `last_use` or `inference`.

### External scratch

Use a separate workspace region when the target needs independent placement, such as fast SRAM:

```sh
python tools/converter/converter.py model.tflite net --external-scratch
```

Allocate `activation_arena` bytes for `memory_pool.tensor_memory_pool` and `scratch` bytes for `memory_pool.temp_buffer`. Keep the regions separate, aligned, and valid throughout inference; see [application memory requirements](../../docs/USAGE.md#application-execution-and-memory). In default pooled mode, set `temp_buffer` to `NULL`. Previously generated models with external scratch still require their separate buffer.

## Parameter storage

| Option | Default | Purpose |
| --- | --- | --- |
| `--weight-storage writable\|const` | `writable` | Choose writable or read-only weight declarations |
| `--quantization-storage const\|writable` | `const` | Place auxiliary quantization arrays independently of weights |
| `--integer-only` | Off | Omit unused floating-point bias scales from INT8 Conv/Depthwise metadata |

Actual memory placement depends on the target linker and allocator. Resource reports include packed parameters and auxiliary arrays, with read-only and writable totals. Combine them with [firmware section statistics](../../docs/USAGE.md#parameter-storage-and-resource-reports) to account for static data, alignment, and descriptors.

With `--integer-only`, compile both the generated model and runtime with `USE_TENSORFLOW_ROUNDING`; generated headers reject a missing macro. Hybrid operators retain the floating-point scales they need.

## Optional FP32 expansion of hybrid Conv2D

By default, hybrid Conv2D preserves TFLite's dynamic activation quantization. To dequantize constant INT8 weights offline and generate ordinary FP32 convolution:

```sh
python tools/converter/converter.py model.tflite net --hybrid-fp32
```

This applies to hybrid Conv2D with FLOAT32 inputs/outputs and constant INT8 weights, including per-tensor and per-output-channel quantization. It does not enable hybrid FullyConnected or LSTM. The resource report records `hybrid_conv_policy` as `preserve` or `fp32`.

**FP32 expansion changes the arithmetic and does not guarantee numerical equivalence to the original hybrid model.** Weights grow from one byte to four bytes per element, and workspace is replanned. Validate accuracy, memory use, and speed on the target; identify this route separately in comparisons.

## Optional interleaved convolution weights

`--conv-pack4` interleaves ordinary FP32 Conv2D weights in groups of four output channels. A partial final group keeps its standard layout without padding. The option can be combined with `--hybrid-fp32` and is mutually exclusive with `--neon`.

```sh
python tools/converter/converter.py model.tflite net --hybrid-fp32 --conv-pack4
make MODEL=net PROFILE=speed CONV_PACK4=1 GEMM_ROW2=1
```

Compile the generated model and runtime with matching `CONV_PACK4` settings. Headers reject a mismatch; changing build flags alone does not regenerate weights. The report records `conv_weight_layout` as `standard` or `pack4`. Check the final parameter total when operators share weights.

## Optional backends

Use `--cmsis-nn` with `CMSIS_NN=1`, or `--esp-nn` with `ESP_NN=1`. Backend sources, supported configurations, workspace requirements, and linking are documented in the [backend guide](../../docs/BACKENDS.md). `--neon` retains the legacy eight-channel packed weight layout, which the runtime executes in native C. It does not select an external assembly backend.

### ESP-NN and coefficient placement

Native ESP-NN conversion uses `ConversionOptions(esp_nn=True, esp_nn_native=True, workspace_overrides={operator_index: required_bytes}, ...)`. Obtain workspace sizes from the same backend revision and target SDK used for deployment, following the [ESP-NN setup](../../docs/BACKENDS.md#esp-nn).

`--quantization-storage writable --weight-storage const` places auxiliary coefficients in writable storage while keeping weights read-only. On ESP32-S3 this can reduce repeated Flash accesses at the cost of static SRAM. Native integer-only coefficients require TensorFlow rounding.

The Python `conv_direct` option requires `conv_pack4` and removes the compatible FP32 Conv im2col workspace. Hybrid workspace remains required. Runtime build flags must match conversion.

## Implementation

| Module | Responsibility |
| --- | --- |
| `converter.py`, `cli.py` | Entry point, arguments, and errors |
| `pipeline.py` | Conversion stages and output paths |
| `utils/tflite_model.py`, `utils/tensor_data.py` | FlatBuffer access and constant serialization |
| `utils/generate_op_config.py` | Operator dispatch and configuration generation |
| `utils/operator_codegen_support.py` | Shared quantization and parameter packing |
| `utils/save_model_to_header.py` | Model headers, address bindings, and execution calls |
| `utils/demo_generator.py` | Standalone demo generation |

Keep parameter layouts, tensor offsets, pool sizes, workspace, and execution order consistent with the runtime. Static RESHAPE outputs alias their inputs; configurations and calls are emitted only for `AIDGET_ENABLE_TIME_TEST` or `AIDGET_ENABLE_TENSOR_DUMP` builds.

Run converter structural tests with the development dependencies installed:

```sh
PYTHONPATH=tools python -m unittest discover -s tools/converter/tests -v
```

Generated-C and numerical tests live in `tests/runtime/`; see the [development guide](../../docs/DEVELOPMENT.md).
