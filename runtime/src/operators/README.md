# Operator implementation guide

Each `.c` file implements the corresponding operator. The `_q` suffix generally denotes INT8 paths, and `_q_u` denotes UINT8 paths. Public configurations are defined in `runtime/include/aidget_configs.h`; parameter packing is implemented in `tools/converter/utils/`. Review both the configuration and its packing rules when changing an operator.

| Category | Starting points |
| --- | --- |
| Convolution and matrix operations | `conv_2d.c`, `depthwise_conv_2d.c`, `fully_connected.c`, `batch_matmul.c` |
| Binary elementwise operations and broadcasting | `add.c`, `sub.c`, `mul.c`, `div.c` |
| Activations and mathematical functions | `relu.c`, `logistic.c`, `softmax.c`, `elu.c` |
| Pooling and reductions | `average_pool_2d.c`, `max_pool_2d.c`, `mean.c`, `sum.c` |
| Shape operations and data movement | `reshape.c`, `transpose.c`, `slice.c`, `pad.c` |
| Tensor composition | `concatenation.c`, `pack.c`, `unpack.c`, `split.c` |
| Quantization boundaries | `quantize.c`, `dequantize.c`, `requantize.c` |

## Implementation conventions

Organize implementations around configuration, dimensions, parameters, computation, activation, and diagnostics. Document layout assumptions and path constraints.

- Use four-space indentation, braces for control flow, and the `float *ptr` pointer style. Formatting is defined by the parent `.clang-format` file.
- Keep explicit loops for each data type. Do not introduce function-pointer dispatch or runtime type switching merely to reduce source length.
- Preserve quantization formulas and accumulation order. Replacing conditional comparisons with `fmaxf` can change rounding, saturation, NaN, or signed-zero behavior.
- Weight reordering, bias placement, and tail padding are contracts between the converter and runtime. Do not change only the kernel's interpretation.
- Use the caller-supplied `p_temp_buffer` for scratch. Structural cleanup should not add heap allocation, temporary arrays, configuration fields, or model parameters.
- Preserve Arm/NEON and DSP branches. Successful compilation alone does not establish validation on those architectures.

## Validate changes

Run `make runtime-format-check` and `make test` from the repository root. For formatting or structural changes, compare assembly against the previous commit with `tools/check/compare_operator_codegen.py`; commands are documented in the [development guide](../../../docs/DEVELOPMENT.md). Numerical changes also require independent reference checks and target measurements.

Known limitations: the existing `DYNAMIC_INPUT` quantized convolution branch references undeclared dimension variables and cannot be built as a supported deployment path. The NEON GEMM call in `transpose_conv.c` is also unimplemented. These paths are not validated capabilities.

## Numerical behavior

- QUANTIZE rounds the scaled value, adds the zero point, then saturates to INT8. Use TFLite built-in reference kernels for comparisons; other reference backends can use different tie-breaking behavior.
- LEAKY_RELU supports alpha=0.1 only; the converter rejects other values.
- FP32 Softmax uses a fast exponential approximation, so reference comparisons require a floating-point tolerance.

Reference and boundary checks are in `tests/runtime/test_unary_kernel_alignment.py` and `tests/runtime/test_tflite_alignment.py`.
