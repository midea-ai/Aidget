# Optional backends

The default `make` build uses the portable C operators included in this repository. It requires no backend download. The integrations below are optional; upstream sources and Aidget adapters are maintained separately.

## CMSIS-NN

The upstream project is [Arm CMSIS-NN](https://github.com/ARM-software/CMSIS-NN). The adapter was integrated against revision `71cbe3d5a686c875c88a4d112633b13fae94b5a2`. Prepare that source checkout, then run:

```sh
python tools/converter/converter.py model.tflite net --cmsis-nn
make MODEL=net CMSIS_NN=1 CMSIS_NN_PATH=/path/to/CMSIS-NN BUILD_DIR=build/cmsis
```

The default path is `third_party/CMSIS-NN`; `CMSIS_NN_PATH` overrides it. Make builds upstream sources as a separate `libcmsis-nn.a` archive alongside `libaidget.a`. For manual linking, place model objects first, then Aidget, then CMSIS-NN. Enable section garbage collection and avoid force-loading the entire archive.

The adapter covers supported scalar/DSP INT8 Conv2D, DepthwiseConv2D, FullyConnected, AveragePool, Add, Mul, and Softmax configurations. Unsupported variants retain native fallbacks where implemented. Workspace is planned in the activation pool by default; `--external-scratch` separates it. The current workspace contract does not support MVE.

For host adapter tests, prepare the trusted upstream checkout at the fixed path `third_party/CMSIS-NN`:

```sh
python -m pip install -r requirements/litert.txt
git clone https://github.com/ARM-software/CMSIS-NN.git third_party/CMSIS-NN
git -C third_party/CMSIS-NN checkout --detach 71cbe3d5a686c875c88a4d112633b13fae94b5a2
python -m pytest tests/runtime/test_cmsis_nn.py -q
```

If the checkout already exists, use the revision above without cloning again. The tests ignore the `CMSIS_NN_PATH` environment variable; the explicit Make build option remains available for deployment. The tests use locally generated models, a reference interpreter, and buffer guards. They do not require pretrained weights. Passing host tests does not establish validation on a target DSP.

## ESP-NN

The upstream project is [Espressif ESP-NN](https://github.com/espressif/esp-nn). The adapter was integrated against revision `f1bfc45cb0edfdbe8fd4871f3abc0adfc7fe1c47`.

Build the official library in a matching ESP-IDF/SDK target project, then integrate Aidget into the application. Make accepts `ESP_NN_PATH`, which defaults to `third_party/esp-nn`, and `ESP_NN_LIB`:

```sh
python tools/converter/converter.py model.tflite net --esp-nn
make MODEL=net ESP_NN=1 ESP_NN_PATH=/path/to/esp-nn \
  ESP_NN_LIB=/path/to/target/libesp-nn.a BUILD_DIR=build/esp32
```

Supply the compiler, architecture flags, and SDK includes through `make.inc` or the application build system. These commands do not install the SDK or configure a board. ESP-IDF applications can also link the official `idf::esp-nn` component.

The default adapter uses bounded temporary storage. `ESP_NN_NATIVE=1` additionally requires `ESP_NN=1`, `USE_TENSORFLOW_ROUNDING`, and workspace sizes queried from the same upstream backend version used for deployment. The Python API accepts `esp_nn=True`, `esp_nn_native=True`, and `workspace_overrides={operator_index: required_bytes}` in `ConversionOptions`. Query every INT8 convolution/depthwise operator in the target SDK. The repository does not bundle a device-side query application; host estimates must not replace target query results.

For host tests of the ANSI kernel adapter, prepare the trusted upstream checkout at the fixed path `third_party/esp-nn`:

```sh
git clone https://github.com/espressif/esp-nn.git third_party/esp-nn
git -C third_party/esp-nn checkout --detach f1bfc45cb0edfdbe8fd4871f3abc0adfc7fe1c47
python -m pytest tests/runtime/test_esp_nn.py -q
```

If the checkout already exists, use the revision above without cloning again. The tests ignore the `ESP_NN_PATH` environment variable; the explicit Make build option remains available for deployment.

## Native Arm NEON

The runtime includes optional Aidget C intrinsics for AArch64 matrix helpers. Enable them with `C_FLAGS_EXTRA=-DNEON_ENABLE=1` on a compatible toolchain and processor. They require no external kernel library; the original Raspberry Pi Zero does not support this path.

The converter's `--neon` option is retained for compatibility with the legacy eight-channel packed weight layout. Those weights are executed by Aidget's native C operators. This option alone does not enable vector instructions or guarantee a speed improvement. The repository does not bundle XNNPACK operators or assembly.

For the documented speed configuration, use `--conv-pack4` and the corresponding build options in the [usage guide](./USAGE.md). Validate performance, stack usage, and full-model accuracy on the target device.
