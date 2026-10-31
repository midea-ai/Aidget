# Board benchmark results

[Project README](../README.md) · [ESP32-S3](#esp32-s3) · [Raspberry Pi Zero W](./benchmarks/raspberry-pi-zero-w.md)

## ESP32-S3

[Measurement data](./benchmarks/esp32-s3.json)

Measurements from October 21–22, 2026 cover 37 configurations across eight model variants. Results apply to the recorded firmware and framework versions.

### Test conditions

| Item | Configuration |
| --- | --- |
| Board | ESP32-S3-DevKitC-1 v1.1 |
| CPU | Fixed 240 MHz; one inference thread on CPU0 |
| Working memory | Internal SRAM for every result shown |
| Workloads | MLPerf Tiny AD, KWS, IC, and VWW model variants |
| Arithmetic | Original INT8, FP32, or hybrid model; converted and recalibrated routes excluded |
| Configurations | Aidget speed and size profiles; TFLM, tuned TVM, ncnn, ExecuTorch, and uTensor where measured |
| Latency | Mean duration of GPIO-marked inference intervals |
| Energy | Power Profiler Kit II at 100 kSamples/s; assumed 5 V; same intervals as latency |
| Repetition | One capture per configuration, with 4, 16, or 320 measured SRAM calls as recorded in the data |

Input preparation, warmup, validation, printing, and inter-call waits are excluded; GPIO boundary overhead remains included. Each configuration has one capture, so repeated calls do not establish run-to-run variability or statistical significance.

AD is an autoencoder for acoustic anomaly detection; KWS is a 12-class keyword classifier; IC classifies CIFAR-10 images; VWW detects people in 96 × 96 images. KWS Hybrid uses floating-point inputs and outputs with INT8 convolution weights. Recorded output comparisons assess numerical agreement on stored inputs, not dataset accuracy or bitwise equivalence for every configuration.

### How to read the comparison

The [README figure](./figures/esp32-comparison.png) reports **absolute values** in the blue Aidget(speed) row. All other cells are `framework value / Aidget(speed) value` for the same model and metric. Lower ratios mean lower cost. Colors use a logarithmic scale; missing measurements are dashes, not zeros.

| Metric | Included | Excluded or interpretation |
| --- | --- | --- |
| Working memory | Reserved pool capacity, or tracked allocator peak including retained reusable blocks | Stacks, static data, and other state outside the measured pool; not total RAM |
| Executable code | Allocated executable ELF sections in Flash and IRAM, including SDK and measurement support | Weights and other non-code data; not total Flash or engine-only code |
| Latency | Mean GPIO-gated duration of the selected model invocation | Setup, input preparation, validation, and waits |
| Board energy | Integrated current × assumed 5 V, divided by invocation count | No idle subtraction or claim of independently calibrated board voltage |

Memory accounting differs by framework:

- **Aidget, TFLM, and TVM:** reserved arena capacity. TFLM includes prepared runtime state within its arena; Aidget stores generated configurations outside its pool.
- **ncnn:** tracked allocator peak for AD, including retained blocks; the actual reserved contiguous arena for IC.
- **ExecuTorch:** planned tensors plus reserved method metadata.
- **uTensor:** model object with embedded arenas plus input/output buffers.

Compare complete firmware RAM separately: configurations and other static data can sit outside these pools.

### Absolute results

Values are rounded to two decimal places; the [data snapshot](./benchmarks/esp32-s3.json) contains full precision and per-configuration metadata. KiB means 1,024 bytes.

#### AD INT8

| Framework | Latency (ms) | Working memory (KiB) | Executable code (KiB) | Board energy (mJ) |
| --- | ---: | ---: | ---: | ---: |
| Aidget(speed) | 17.50 | 0.75 | 160.42 | 5.23 |
| Aidget(size) | 26.10 | 0.75 | 158.35 | 7.49 |
| TFLM | 17.67 | 2.75 | 178.24 | 5.29 |
| TVM | 34.79 | 1.88 | 164.94 | 10.17 |

#### AD FP32

| Framework | Latency (ms) | Working memory (KiB) | Executable code (KiB) | Board energy (mJ) |
| --- | ---: | ---: | ---: | ---: |
| Aidget(speed) | 67.69 | 3.00 | 158.46 | 19.18 |
| Aidget(size) | 68.01 | 3.00 | 158.04 | 16.73 |
| TFLM | 68.40 | 4.55 | 178.25 | 19.80 |
| TVM | 68.21 | 5.00 | 165.62 | 19.90 |
| ncnn | 68.27 | 3.86 | 213.95 | 19.91 |
| ExecuTorch | 533.37 | 10.31 | 254.09 | 149.03 |
| uTensor | 643.87 | 6.43 | 176.42 | 165.62 |

#### KWS INT8

| Framework | Latency (ms) | Working memory (KiB) | Executable code (KiB) | Board energy (mJ) |
| --- | ---: | ---: | ---: | ---: |
| Aidget(speed) | 16.32 | 28.02 | 197.46 | 5.09 |
| Aidget(size) | 254.63 | 15.69 | 162.91 | 65.98 |
| TFLM | 16.96 | 34.67 | 237.59 | 5.27 |
| TVM | 69.05 | 46.88 | 195.36 | 21.00 |

#### KWS Hybrid

| Framework | Latency (ms) | Working memory (KiB) | Executable code (KiB) | Board energy (mJ) |
| --- | ---: | ---: | ---: | ---: |
| Aidget(speed) | 43.00 | 70.31 | 166.38 | 12.31 |
| Aidget(size) | 262.49 | 70.31 | 163.34 | 74.30 |

#### IC INT8

| Framework | Latency (ms) | Working memory (KiB) | Executable code (KiB) | Board energy (mJ) |
| --- | ---: | ---: | ---: | ---: |
| Aidget(speed) | 50.40 | 69.72 | 182.26 | 15.62 |
| Aidget(size) | 786.63 | 48.00 | 163.13 | 188.59 |
| TFLM | 51.01 | 80.47 | 235.23 | 15.78 |
| TVM | 438.92 | 116.88 | 192.29 | 137.93 |

#### IC FP32

| Framework | Latency (ms) | Working memory (KiB) | Executable code (KiB) | Board energy (mJ) |
| --- | ---: | ---: | ---: | ---: |
| Aidget(speed) | 144.18 | 192.00 | 165.65 | 35.49 |
| Aidget(size) | 262.94 | 192.00 | 163.38 | 81.00 |
| TFLM | 1264.25 | 197.06 | 232.01 | 371.03 |
| TVM | 491.48 | 201.00 | 178.82 | 150.10 |
| ncnn | 553.49 | 304.00 | 309.84 | 152.04 |
| ExecuTorch | 5981.63 | 206.61 | 374.63 | 1669.26 |
| uTensor | 13050.96 | 210.11 | 184.66 | 3587.85 |

#### VWW INT8

| Framework | Latency (ms) | Working memory (KiB) | Executable code (KiB) | Board energy (mJ) |
| --- | ---: | ---: | ---: | ---: |
| Aidget(speed) | 62.74 | 82.67 | 198.13 | 18.75 |
| Aidget(size) | 690.99 | 54.00 | 163.47 | 180.67 |
| TFLM | 64.55 | 118.09 | 240.87 | 19.29 |
| TVM | 319.01 | 147.03 | 281.15 | 96.55 |

#### VWW FP32

| Framework | Latency (ms) | Working memory (KiB) | Executable code (KiB) | Board energy (mJ) |
| --- | ---: | ---: | ---: | ---: |
| Aidget(speed) | 146.81 | 216.00 | 167.09 | 39.76 |
| Aidget(size) | 246.42 | 216.00 | 164.40 | 69.03 |
| TFLM | 1273.38 | 314.28 | 237.67 | 370.02 |
| TVM | 308.47 | 294.06 | 219.51 | 90.43 |
| ExecuTorch | 5299.65 | 321.25 | 374.63 | 1459.64 |

### Coverage and tradeoffs

Only measured configurations using SRAM and original model arithmetic are included. This excludes ncnn VWW measured in PSRAM, Hybrid-to-FP32 conversions, and recalibrated models. Missing entries indicate unavailable comparable measurements.

For KWS INT8, Aidget(size) uses 44.0% less working memory and 17.5% less executable code than Aidget(speed), while taking 15.61 times as long. Results compare complete implementations and settings; they do not isolate individual optimizations.

The repository includes measurement snapshots; raw captures, firmware, model files, and benchmark harnesses are not bundled.

## Raspberry Pi Zero W

The fixed-1-GHz, single-core campaign compares deployment code size and latency across four original-FP32 workloads and 27 measured configurations.

[Read Raspberry Pi Zero W results and methodology](./benchmarks/raspberry-pi-zero-w.md) · [Exact measurements](./benchmarks/raspberry-pi-zero-w.json)
