# Tests

Run `make test` (or `python -m pytest`) from the repository root after installing
`requirements/dev.txt`. Test discovery is intentionally restricted to `tests/`
and `tools/converter/tests/`; vendored dependencies and local experiments are not
part of the project's default suite.

- `build_system/`: compile and execute small native C fixtures against the real Makefile.
  Checks model switching, header and flag invalidation, archive source removal,
  missing-model failures, library-only builds, and isolated build directories.
- `tools/converter/tests/`: converter configuration and serialization invariants.
- `build_system/test_demo.py`: the complete `make demo` workflow with a locally
  created TFLite fixture, plus failures for invalid input and unsupported operators.
- `runtime/`: standalone public headers, C++ linkage, deployment diagnostic removal,
  and scalar-reference checks for convolution and packed fully connected paths.
- `validation/`: shared log parsing, input dtype, multi-output selection and
  numerical comparison; reference interpreter behavior is tested with a fake,
  so TensorFlow is not a default test dependency.

Model-level reference checks are an explicit integration step and additionally
require model files, generated sources, and `requirements/validation.txt`:

```sh
python -m pytest tools/check/tflite/consistency/consistency_check.py --reference result.txt --input-mode ones
```

Passing unit/build tests does not establish numerical correctness on a complete
model dataset or on an embedded target.
