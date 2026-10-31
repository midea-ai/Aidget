<div align="center">

<h1><img src="./docs/assets/aidget-logo.png" alt="Aidget" width="320"></h1>
<p><strong>以紧凑的 C 程序实现资源高效的边缘推理。</strong></p>
<p>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-1F94D2?style=flat" alt="License: Apache-2.0"></a>
  <a href="./runtime/README.md"><img src="https://img.shields.io/badge/Runtime-C-555555?style=flat&amp;logo=c&amp;logoColor=white" alt="Runtime: C"></a>
  <a href="./docs/USAGE.md#python-environment"><img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat&amp;logo=python&amp;logoColor=white" alt="Python: 3.10+"></a>
  <a href="./tools/converter/README.md"><img src="https://img.shields.io/badge/Input-TFLite-FF6F00?style=flat&amp;logo=tensorflow&amp;logoColor=white" alt="Input: TFLite"></a>
</p>
<p>
  <a href="./docs/GETTING_STARTED.zh-CN.md">开始使用</a> ·
  <a href="./docs/ARCHITECTURE.md">系统架构</a> ·
  <a href="./docs/BENCHMARKS.md">性能对比</a>
</p>
<p><a href="./README.md">English</a> · <strong>简体中文</strong></p>

</div>

Aidget（AI Edge Toolbox）是美的集团自主研发的推理引擎，面向算力与存储资源受限的边端芯片设计。Aidget 已应用于美的集团多个事业部的 AI 部署项目，支持空调、冰箱、扫地机器人等智能家电的量产。

本版本是 [midea-ai/Aidget](https://github.com/midea-ai/Aidget) 的版本更新，以源码形式提供推理引擎与模型转换工具链。

引擎将固定形状的 TFLite 模型转换为面向 CPU 和 MCU 的专用 C 程序。模型准备在主机端完成，设备通过直接 C 函数调用执行推理，内存由应用控制。支持的数值计算路径包括 FP32、INT8 和混合算子，可选 Arm NEON、CMSIS-NN 和 ESP-NN 加速。

| 静态执行 | 内存规划 | 灵活集成 |
| --- | --- | --- |
| 部署前准备算子配置与参数布局。 | 复用张量和工作区存储，并显式控制内存放置。 | 直接集成 C 源码，或通过静态库、动态库集成。 |

## ESP32-S3 性能

**240 MHz · CPU0 单推理线程 · SRAM 工作内存**

在保留模型原始数值计算方式的条件下，对比 Aidget、TFLM、调优后的 TVM、ncnn、ExecuTorch 和 uTensor。

![ESP32-S3 延迟、工作内存、可执行代码和整板能耗对比。](./docs/figures/esp32-comparison.png)

*蓝色为 Aidget(speed) 的绝对值；其余为相同模型下相对于该基准的比值，越低越好。横线表示没有可比较的测量结果。*

工作内存不含栈和池外状态；代码包含平台支持，不含权重与其他数据。[完整结果与测试方法 →](./docs/BENCHMARKS.md)

## Raspberry Pi Zero W 性能

**固定 1 GHz · ARMv6 单核 · 原始 FP32 模型**

![Raspberry Pi Zero W 上 AD、IC、VWW 和 KWT3 的部署代码体积与延迟对比。](./docs/figures/raspberry-pi-comparison.png)

*越靠左下越好，两个坐标轴均为对数刻度。散点为 12 个计时组均值的中位数，误差线表示观测范围。代码体积按部署程序的 `.text` 统计，不含数据和共享系统库。*

[配置、测量结果与测试方法 →](./docs/benchmarks/raspberry-pi-zero-w.md)

## 文档

入门教程提供中英文版本，其余技术文档以英文维护。

| 指南 | 内容 |
| --- | --- |
| **[新手入门教程](./docs/GETTING_STARTED.zh-CN.md)** | 附带随机模型，逐步完成转换、C 应用部署、一致性检验与性能测量 |
| **[使用与部署](./docs/USAGE.md)** | Python 环境、模型转换、源码集成、静态库与动态库集成 |
| [系统架构](./docs/ARCHITECTURE.md) · [转换器](./tools/converter/README.md) | 执行模型、内存规划与受支持的转换选项 |
| [C API](./runtime/include/README.md) · [后端](./docs/BACKENDS.md) | 应用接口、平台适配与可选加速 |
| [开发指南](./docs/DEVELOPMENT.md) · [测试说明](./tests/README.md) | 开发流程与回归测试覆盖范围 |

---

[Apache-2.0](./LICENSE) · [版权声明](./NOTICE) · [第三方声明](./THIRD_PARTY_NOTICES.md) · [贡献指南](./CONTRIBUTING.md) · [安全报告](./SECURITY.md)
