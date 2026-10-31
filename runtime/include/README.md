# Runtime API guide

Include `aidget.h` and link `libaidget.a` to use the runtime. See the [usage guide](../../docs/USAGE.md) for model conversion and execution.

```c
#include <stdio.h>
#include "aidget.h"

int main(void) {
    printf("Aidget %s\n", aidget_get_version());
    return 0;
}
```

Save this example as `hello.c` and build it from the repository root:

```sh
make
cc -Iruntime/include hello.c build/libaidget.a -lm -o hello
./hello
```

`aidget_get_version()` returns the complete semantic version, currently `"1.0.0"`, as a static string. Do not free or modify it. `AIDGET_VERSION_MAJOR`, `AIDGET_VERSION_MINOR`, and `AIDGET_VERSION_PATCH` are available for compile-time checks.

Public runtime functions use the `aidget_` prefix; public macros and logging hooks use `AIDGET_`. When migrating older generated code, regenerate it with this converter. Update application calls such as `memory_calloc_align` to `aidget_memory_calloc_align`, and diagnostic build options such as `ENABLE_LOGGING` to `AIDGET_ENABLE_LOGGING`. Unprefixed compatibility aliases are not provided, so application symbols remain independent.

## Header responsibilities

| Header | Contents | Typical use |
| --- | --- | --- |
| `aidget.h` | Umbrella header for the public interfaces | Applications and generated models |
| `aidget_types.h` | Tensor, quantized tensor, memory pool, and matrix types | Data descriptions |
| `aidget_configs.h` | Operator configuration structures and fixed capacities | Operator configuration |
| `aidget_operators.h` | Operator declarations; includes configuration types | Operator invocation |
| `aidget_interface.h` | Version, aligned allocation, and quantization helpers | Basic runtime services |
| `aidget_utils.h` | Dimensions, tensor lengths, Im2Col, and matrix helpers | Operator implementations |
| `aidget_debug.h` | Logging, diagnostic assertions, timing, and tensor dumps | Debugging and measurement |

Each header can be included independently and supports C++ linkage. Configuration fields, order, and capacities form part of the model/runtime contract. Changing capacity macros can make model and library layouts incompatible.

## Default deployment configuration

Logging, diagnostic assertions, timing, and tensor dumps are disabled by default; their argument expressions are not evaluated. Operators may require math and memory-copy functions, while allocation helpers require a target allocator. Enable section garbage collection in the application linker to discard unused runtime code, as the Makefile does.

## Diagnostics and MCU platform hooks

Enable diagnostic options during development or measurement. Enabling any diagnostic option also allows ordinary log output:

```sh
make AIDGET_ENABLE_LOGGING=1
make AIDGET_ENABLE_ASSERTS=1
make AIDGET_ENABLE_TIME_TEST=1
make AIDGET_ENABLE_TENSOR_DUMP=1 CPPFLAGS='-DAIDGET_DUMP_MATCH_ID=55'
```

The default timer uses POSIX `gettimeofday`. On an MCU without this function, provide a platform clock returning microseconds as `uint64_t` and define the macro below. Make the platform header visible to every translation unit with timing enabled, for example with the compiler's `-include` option:

```c
#include <stdint.h>
uint64_t board_time_us(void); /* Implement with a monotonic board clock. */
#define AIDGET_TIME_US() board_time_us()
```

With diagnostics enabled, define `AIDGET_LOGI`, `AIDGET_LOGE`, and `AIDGET_LOGD` before including the headers to route output to a serial console or platform logger. `AIDGET_LOGD` also requires `AIDGET_ENABLE_DEBUG_PRINTF=1`. When invoking the compiler directly, pass definitions such as `-DAIDGET_ENABLE_LOGGING=1`; a value of `0` disables the option. Bandwidth is reported in MiB/s (1024 squared bytes per second), and compute rate in MFLOPS. Logging affects timing, so disable tensor dumps for performance measurements.

With `AIDGET_ENABLE_ASSERTS=1`, a failed `AIDGET_ASSERT` logs the failure and continues execution. It does not terminate the program and is not a substitute for error handling. Arguments to dimension macros must have no side effects. Rounding-up expressions require nonnegative sizes, a positive divisor, and no intermediate overflow.
