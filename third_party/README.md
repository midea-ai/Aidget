# Third-party dependencies

`minimalloc/` contains the local Python port used by the default static memory planner, together with the upstream license. See its [README](./minimalloc/README.md) for provenance and local integration details.

CMSIS-NN and ESP-NN sources are not distributed with this repository. These optional backends can be placed in the Git-ignored `third_party/CMSIS-NN/` and `third_party/esp-nn/` directories, or referenced at another location through explicit path options. See the [backend guide](../docs/BACKENDS.md).

Component provenance and attribution are documented in [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md).
