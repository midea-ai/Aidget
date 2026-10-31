# Contributing to Aidget

Thank you for contributing to Aidget. Use [GitHub issues](https://github.com/midea-ai/Aidget/issues) for reproducible bug reports and proposals. For substantial changes, describe the intended behavior and target platform before starting implementation.

For suspected security vulnerabilities, follow the private reporting instructions in [SECURITY.md](SECURITY.md).

## Development workflow

1. Follow the [development guide](docs/DEVELOPMENT.md) to prepare a Python environment and a native C compiler.
2. Keep changes focused. Include a regression test for a bug fix and independent numerical checks for operator changes.
3. Run `make quality`, `make runtime-format-check`, `make test PYTHON=python`, and `make demo PYTHON=python`.
4. Submit a pull request describing the problem, resulting behavior, and validation. State any tests skipped because a backend or target was unavailable.

Keep the English and Chinese README and tutorial synchronized when changing documented behavior. Generated models, build outputs, local datasets, and credentials do not belong in a pull request.

## Copyright and dependencies

Use an Apache-2.0 SPDX header in new source files and identify the actual copyright holder. Preserve existing third-party notices. Document any added dependency and its license in `THIRD_PARTY_NOTICES.md`. Submit only material you have the right to contribute under the project's Apache-2.0 license.

When modifying third-party files, preserve their upstream notices and add a prominent modification notice to each changed file, naming the modifier and briefly describing the changes. A repository-level change log or notice does not replace the notice in the modified file.
