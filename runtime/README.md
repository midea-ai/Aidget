# C runtime

Build the portable runtime from the repository root:

```sh
make
```

This produces `build/libaidget.a`; Python and model files are needed only for conversion. See [usage and deployment](../docs/USAGE.md#deployment-options) for source, static-library, and shared-library integration, or the [C API guide](./include/README.md) for interfaces and platform hooks.

| Directory | Contents |
| --- | --- |
| `include/` | Public C headers |
| `src/operators/` | Portable operators and quantized variants |
| `src/common/` | Shared numerical helpers |
| `src/backends/` | Optional backend adapters |

## Build options

| Option | Effect |
| --- | --- |
| `PROFILE=speed` | Default `-O3` build with speed-oriented kernels |
| `PROFILE=size` | `-Os` build with compact kernels |
| `LTO=1` | Enable link-time optimization |
| `CONV_PACK4=1` | FP32 convolution with weights generated using `--conv-pack4` |
| `CONV_DIRECT=1` | Direct FP32 convolution; requires `CONV_PACK4=1` and matching conversion |
| `CONV_ROW2=1` | Process paired horizontal output positions; requires `CONV_DIRECT=1 CONV_PACK4=1` |

Keep model and runtime options consistent, and select optional kernels using target measurements. Use a separate `BUILD_DIR=build/<target>` for each toolchain. [CMSIS-NN, ESP-NN, and native Arm NEON setup](../docs/BACKENDS.md) describes backend dependencies and compiler requirements.

Application entry points and generated model definitions belong in application sources. The runtime library contains shared operators and helpers; it does not contain `main()` or a model.
