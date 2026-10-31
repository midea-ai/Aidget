# Development guide

Run the following commands from the repository root using your chosen Python environment (existing installation, Conda, or venv):

```sh
python -m pip install -r requirements/dev.txt
make test PYTHON=python
```

Test discovery is restricted to `tests/` and `tools/converter/tests/`. Tests use locally generated models and require a native C compiler. See [test coverage](../tests/README.md).

[CI](../.github/workflows/ci.yml) runs formatting checks, native tests, and the demo on Linux and macOS, with a separate Linux job for LiteRT reference tests. Device backends require their own target validation. See [CONTRIBUTING.md](../CONTRIBUTING.md) for submitting changes.

## Optional reference tests

```sh
python -m pip install -r requirements/litert.txt
python -m pytest tests/runtime -q
```

LiteRT wheel availability depends on the Python version and operating system. Tests that require an unavailable reference interpreter, CMSIS-NN, or ESP-NN report a skip. Backend tests compile and execute third-party code, so use trusted checkouts at the fixed repository paths `third_party/CMSIS-NN` and `third_party/esp-nn`. Environment variables cannot override these test paths. See the [backend guide](./BACKENDS.md) for upstream revisions and setup commands.

## Implementation guidelines

- Follow the module boundaries in the [architecture guide](./ARCHITECTURE.md) and [converter guide](../tools/converter/README.md).
- Add configuration generation, runtime implementation, preflight validation, and independent numerical reference tests when introducing an operator.
- Fix the converter or runtime and regenerate the model. Do not patch generated code to conceal a source issue.
- Preserve agreement on configuration layouts, parameter bytes, quantization rounding, buffer offsets, and execution order.
- Keep training, export to TFLite, and application preprocessing in their respective upstream workflows.

## Formatting and assembly checks

```sh
make runtime-format-check
make runtime-format
python tools/check/compare_operator_codegen.py --baseline-ref BEFORE_REF
python tools/check/compare_operator_codegen.py --baseline-ref BEFORE_REF --optimization Os
```

Replace `BEFORE_REF` with a commit that contains the current `runtime/src/operators/` layout. The comparison tool compiles both versions and compares assembly. Matching output establishes code-generation equivalence only for the selected toolchain and options, not complete-model accuracy or target performance. See the [operator guide](../runtime/src/operators/README.md) for implementation conventions.

`make quality` and `make style` provide Python linting and formatting commands.
