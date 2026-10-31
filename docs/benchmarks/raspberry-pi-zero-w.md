# Raspberry Pi Zero W benchmarks

[Project README](../../README.md) · [All benchmarks](../BENCHMARKS.md)

[Measurement data](./raspberry-pi-zero-w.json) · [Comparison figure](../figures/raspberry-pi-comparison.png)

Measurements from October 25, 2026 cover four original-FP32 workloads: AD, IC, VWW, and KWT3 (a keyword transformer). The 27 configurations include Aidget(speed), Aidget(size), TFLM, microTVM, ncnn, MNN, and LiteRT. Results apply to the recorded builds.

| Item | Configuration |
| --- | --- |
| Board | Raspberry Pi Zero W; single ARMv6/VFPv2 core, without NEON |
| CPU | Fixed 1 GHz, performance governor, CPU0 affinity, one inference thread |
| Repetition | Four fresh processes per configuration, counterbalanced execution order |
| Timing | Two warmups, then three timing groups per process; 12 group means per point |
| Calls per group | AD: 30; IC: 3; VWW: 3; KWT3: 1 |
| Displayed statistic | Median of the 12 group means; bars are their minimum and maximum, not confidence intervals |
| Code size | Linked deployment ELF `.text`, including statically linked runtime support; excludes weights/data and shared system libraries |

Both axes are logarithmic; lower-left indicates smaller code and lower latency. Each point pairs measurements from the same configuration. Timing excludes setup, input refill/layout transfers, output transport, and validation.

microTVM uses TVM v0.18.0 AOT/CRT with configurations selected through separate on-device pilots. MNN uses per-model operator pruning; LiteRT uses reference kernels. Pilot timings are excluded. TFLM has no KWT3 point because the tested version lacks GELU.

Results compare complete configurations. Stored-input checks assess numerical agreement on those inputs, not dataset accuracy. Code size uses a different definition from the ESP32-S3 executable-section totals and should not be compared directly across boards.

The repository includes measurement snapshots; binaries, model files, and benchmark harnesses are not bundled.
