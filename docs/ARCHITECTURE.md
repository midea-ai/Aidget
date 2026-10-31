# Architecture

Aidget moves model preparation to the host and executes the resulting C program on the target. Python dependencies are used during conversion and are not part of the deployed runtime.

![Host-side model preparation and on-device execution.](./figures/aidget-overview.png)

TensorFlow/PyTorch exporters and TinyNN are external tools. Aidget starts with a TFLite FlatBuffer; custom kernels require implementation and validation.

## Conversion pipeline

```text
Fixed-shape TFLite model
  -> Operator, type, and shape validation
  -> Kernel configuration and parameter preparation
  -> Tensor and workspace lifetime analysis
  -> Static memory planning
  -> C parameters, configurations, address bindings, and direct calls
  -> Application + libaidget.a
```

The generated execution function calls operators in a fixed order and propagates nonzero return codes. It does not traverse a runtime graph or look up operators in a registry. Tensor descriptors and operator configurations remain available to the kernels; static code generation does not eliminate all model metadata.

Prepared layouts, quantization constants, workspace sizes, and configuration fields form a contract between the converter and each kernel. Generated compile-time checks reject known backend and layout mismatches. Changing the backend or parameter layout can require regenerating the model.

## Memory planning

The planner assigns aligned offsets to physical buffers according to their lifetimes. Inputs occupy storage from the start of inference. Outputs remain live until inference completes. Eligible tensor views, such as static RESHAPE aliases, share storage whose lifetime covers all uses of the original tensor and its aliases.

Operator workspace is another planned buffer, live only while the operator executes. By default it shares the tensor pool and can reuse storage after its last use. Constants and persistent configuration objects remain outside that pool.

![Joint workspace planning, separate workspace, and input retention.](./figures/storage-contract.png)

The diagram uses one illustrative schedule with identical buffer sizes and scales. Its 64-, 80-, and 96-byte capacities show the effects of storage policy, not measured savings on a network. All offsets are 16-byte aligned.

The default `minimalloc_py` planner uses a local Python port of MiniMalloc. It probes tighter capacities within a budget and retains a validated layout when a probe is inconclusive. A result is known to be minimal when it reaches the live-byte lower bound. See [planner implementation and attribution](../third_party/minimalloc/README.md).

`--preserve-inputs` extends input lifetimes through the end of inference. `--external-scratch` moves workspace into a separate region. These choices change the static storage plan; they do not add a runtime allocator or automatically move tensors between memory banks.

## Initialization and repeated execution

The application supplies a pool base address and, when requested, a separate scratch region. Address initialization binds the planned offsets to these bases once. Both regions must satisfy the generated size and alignment requirements and remain valid throughout inference.

Each subsequent call fills the inputs, executes the generated model, and consumes the outputs before their storage is reused. Inputs must be refilled on every invocation unless the application deliberately uses a compatible retention policy. The generated model has one set of address bindings: binding another pool changes its pointers and does not create an independent instance. Concurrent use requires isolated model state or serialized execution.

The application and linker choose SRAM, external RAM, and parameter placement. Pool capacity alone excludes descriptors, stack, linker padding, SDK state, and application buffers; resource reports must be combined with final firmware accounting.

## Code boundaries

| Location | Responsibility |
| --- | --- |
| `tools/converter/cli.py` | User options and error reporting |
| `tools/converter/pipeline.py` | Conversion orchestration and output paths |
| `tools/converter/utils/` | Model parsing, validation, lifetimes, planning, parameter packing, and C generation |
| `runtime/include/` | Public C interfaces, tensor types, and configuration structures |
| `runtime/src/operators/` | Numerical operators |
| `runtime/src/common/` | Shared numerical helpers |
| `runtime/src/backends/` | Aidget adapters for optional upstream libraries |
| `tools/demo/`, `tools/check/` | Host examples and validation tools; not linked into the runtime |

See [usage and deployment](./USAGE.md) for build commands and [development](./DEVELOPMENT.md) for validation.
