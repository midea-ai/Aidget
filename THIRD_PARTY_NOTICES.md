# Third-party components

Aidget retains upstream names, copyright headers and license notices. Integration
code does not imply authorship of the underlying third-party algorithms or kernels.

## MiniMalloc

- Upstream: [google/minimalloc](https://github.com/google/minimalloc).
- Included: `third_party/minimalloc/minimalloc.py`, a local Python port of the
  MiniMalloc algorithm, with Aidget's integration policy in
  `tools/converter/utils/minimalloc_planner.py`.
- License: [upstream Apache-2.0](./third_party/minimalloc/LICENSE.upstream).
- Provenance and differences: [MiniMalloc notes](./third_party/minimalloc/README.md).

The included Python port is not the official C++ implementation or its bindings.
Local behavior and policy changes are not attributed to the upstream authors.

## TensorFlow Lite schema

`tools/converter/utils/schema.py` contains FlatBuffers-generated bindings for the
TensorFlow Lite schema, copyright 2017 The TensorFlow Authors, under Apache-2.0.
The full license text is retained in [LICENSE](./LICENSE).

- Verified upstream: [TensorFlow v2.15.0](https://github.com/tensorflow/tensorflow/tree/v2.15.0).
- Commit: `6887368d6d46223f460358323c4b76d61d1558a8`.
- Source: [`tensorflow/lite/schema/schema.fbs`](https://github.com/tensorflow/tensorflow/blob/6887368d6d46223f460358323c4b76d61d1558a8/tensorflow/lite/schema/schema.fbs).
- Source SHA-256: `0dd6774bad6007256c6c5c27d1bb70b90cd30f3e9e08c8a7b5a7c20fb6f9b254`.
- Generator: [FlatBuffers v23.5.26](https://github.com/google/flatbuffers/releases/tag/v23.5.26).

To reproduce the binding, save the pinned source as `schema.fbs` and run:

```sh
flatc --python --gen-onefile schema.fbs
```

This produces `schema_generated.py`. Its complete Python AST matches the checked-in
`schema.py`; local differences are limited to formatting and attribution comments.

## Optional external libraries

CMSIS-NN and ESP-NN sources and binaries are not bundled. Applications obtain their
own upstream checkouts and retain those checkouts' licenses and notices:

- [Arm CMSIS-NN](https://github.com/ARM-software/CMSIS-NN), Apache-2.0;
  upstream revision used by the adapter: `71cbe3d5a686c875c88a4d112633b13fae94b5a2`.
- [Espressif ESP-NN](https://github.com/espressif/esp-nn), Apache-2.0;
  upstream revision used by the adapter: `f1bfc45cb0edfdbe8fd4871f3abc0adfc7fe1c47`.

`runtime/src/backends/` and the corresponding Aidget headers provide integration
code. Their `aidget_*` symbols wrap official APIs; they do not rename upstream
kernels. See [backend setup](./docs/BACKENDS.md). Python packages installed from
`requirements/` retain their own upstream licenses.
