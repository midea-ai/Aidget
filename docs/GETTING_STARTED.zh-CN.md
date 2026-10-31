<p><a href="../README.zh-CN.md"><img src="./assets/aidget-logo.png" alt="Aidget" width="160"></a></p>

# 随机 LeNet-5 模型入门教程

[English](./GETTING_STARTED.md) · **简体中文**

跟随本教程完成 TFLite 模型转换、C 应用编译、输出一致性检验和推理性能测量。无需开发板或数据集。

**这是一个权重随机初始化、未经训练的模型，不能识别手写数字，也不能用于任何实际预测任务。** 本示例演示部署流程和数值一致性，不评估 MNIST 识别准确率。

## 1. 准备环境

所有命令都在 **Aidget 仓库根目录**执行，也就是主 `makefile` 所在的目录。可以使用现有 Python 环境、Conda 或 venv，具体设置见[环境配置](./USAGE.md#python-environment)。

需要 Python 3.10 或更高版本及兼容的依赖包、GNU Make、支持链接时优化（LTO）的本机 GCC/Clang 兼容 C 工具链和 `ar`。下面的命令使用 POSIX 环境；Windows 可以通过 WSL 使用这一环境，原生 MSVC 需要单独配置构建方式。详见[平台与工具链](./USAGE.md#platforms-and-toolchains)。

```sh
python --version
make --version
cc --version
python -m pip install -r examples/mnist/requirements.txt
```

依赖包含转换工具和用于检查 TFLite 输出的 [LiteRT 解释器](https://developers.google.com/edge/litert/migration)。只有下一步重新生成模型时才需要 TensorFlow。这些 Python 依赖都不会进入部署后的 C 应用。

## 2. 使用或重新生成模型

仓库已附带 [lenet5_random.tflite](../examples/mnist/lenet5_random.tflite)，大小约 244 KiB，可以直接使用并进入第 3 步。

模型采用以下 LeNet-5 结构：

| 阶段 | 输出形状，包含 batch |
| --- | --- |
| FP32 灰度输入 | `1 × 32 × 32 × 1` |
| 5×5 卷积，6 通道，Tanh | `1 × 28 × 28 × 6` |
| 2×2 平均池化 | `1 × 14 × 14 × 6` |
| 5×5 卷积，16 通道，Tanh | `1 × 10 × 10 × 16` |
| 2×2 平均池化 | `1 × 5 × 5 × 16` |
| 5×5 卷积，120 通道，Tanh | `1 × 1 × 1 × 120` |
| 展平；全连接 84，Tanh | `1 × 84` |
| 全连接 10，Softmax | `1 × 10` |

输入采用 NHWC 布局，即 batch、高、宽、通道。本示例输入为 **32×32**，不能直接传入原始的 28×28 MNIST 图片。

打开 [Netron](https://netron.app)，点击 **Open Model…**，选择 `examples/mnist/lenet5_random.tflite`，即可查看模型结构。点击算子节点，可以查看算子序号、属性、输入输出形状和数据类型等信息。

**Aidget 的算子序号与 TFLite 保持一致，从 0 开始。** 生成的算子配置中的 `identifier`，以及计时、调试日志中的算子序号，都对应 Netron 中的同一个算子，方便定位数值差异或分析性能。张量编号单独标识张量，例如后文 demo 输出中的 `tensor 20`，应与算子序号区分。

<details>
<summary>展开查看随附 LeNet-5 模型的结构图</summary>

![随附随机 LeNet-5 TFLite 模型的 Netron 结构图](../examples/mnist/lenet5_random.tflite.png)

图片用于概览模型结构；查看算子序号和完整属性时，请在 Netron 中打开 `.tflite` 文件。

</details>

如需自己生成模型，执行：

```sh
python -m pip install tensorflow
python examples/mnist/generate_model.py
```

[generate_model.py](../examples/mnist/generate_model.py) 定义网络，以随机种子 `42` 初始化，通过 [TensorFlow 转换器](https://www.tensorflow.org/api_docs/python/tf/lite/TFLiteConverter) 导出 FP32 TFLite。脚本不训练、不下载 MNIST，也不加载预训练权重。仓库中的文件由 TensorFlow 2.21.0 生成，其他版本可能生成不同的文件。重新生成后，应再次转换、编译并检验一致性。可以用 `--output PATH` 保存到其他位置，用 `--seed N` 更换随机种子。

## 3. 将 TFLite 转换为 C

```sh
python tools/converter/converter.py examples/mnist/lenet5_random.tflite mnist \
  --out-dir build/mnist/generated/speed --weight-storage writable --conv-pack4
```

`mnist` 是生成的 C 符号前缀，请保持这个名称，示例应用会调用对应的函数。本教程默认采用 **Aidget(speed)** 的可移植 FP32 配置。`--conv-pack4` 为下一步启用的打包卷积算子预先重排权重。

`--weight-storage writable` 显式选择转换器默认的参数存储策略。这个模型的资源报告包含 246,448 字节（约 241 KiB）的可写参数，此外还需要张量内存池。若要减少参数 RAM 占用，可以改用 `--weight-storage const`，然后重新转换和编译。存储策略与 speed/size 配置相互独立：`const` 本身不意味着更慢，但 Flash 与缓存的访问行为可能影响延迟。实际存放位置和性能由链接器及目标平台决定，应在设备上比较两种策略。

转换后得到：

| `build/mnist/generated/speed/` 下的文件 | 用途 |
| --- | --- |
| `mnist.h` | 张量地址绑定和模型执行函数 |
| `mnist_params.h` | 预处理后的模型参数 |
| `mnist_demo.c` | 使用全 1 输入的可运行示例 |
| `analysis/mnist/resources.json` | 参数、激活内存和临时工作区大小 |
| `analysis/mnist/tensor_lifetime_offset.png` / `.svg` / `.csv` | 内存分配图、可缩放矢量图和原始分配数据 |

使用仓库中的模型和默认内存规划器时，转换结果包括：

```text
Tensor pool: 37632 bytes; scratch: 0 bytes
```

此配置的临时工作区已经计入张量内存池。如果修改模型或转换选项，应以新生成的资源报告为准分配内存。

### 内存复用分析

内存分配图保留一张总览，图上列出仓库模型的对比结果：

| 张量内存池 | 字节数 |
| --- | ---: |
| 不做复用 | 66,960 |
| 复用后 | 37,632 |
| 节省 | 29,328（**43.80%**） |

不复用时按规划器各分配块的大小求和，包含池内临时工作区和已记录的对齐填充；不含权重、外置 scratch、栈及分配器／链接器额外开销，RESHAPE 别名不重复计算。节省比例为 `(不复用 − 复用后) ÷ 不复用 × 100%`。相同数据保存在 `resources.json` 的 `memory_reuse` 字段中。

编号只在空间足够时显示。小内存块仍保留在总览里，可通过 SVG 缩放、悬停或 CSV 查看完整信息。

## 4. 编译并运行 C 应用

```sh
python examples/mnist/evaluate.py build --profile speed
./build/mnist/speed/aidget
```

构建脚本调用仓库 Makefile，将运行时编译为 `libaidget.a` 并链接生成的 demo；同时从 `resources.json` 读取内存需求，编译用于检验和计时的应用 [run.c](../examples/mnist/run.c)。两者均使用可移植 C 后端。可以通过 `--cc clang` 或 `--cc gcc` 选择其他本机编译器。

脚本对两个应用统一应用以下配置：

| 设置 | `speed`（默认） | `size`（可选） |
| --- | --- | --- |
| 编译器优化 | `-O3`、`AIDGET_OPT_SPEED=1` | `-Os` |
| 链接时优化 | `LTO=1`（`-flto`） | `LTO=1`（`-flto`） |
| 卷积权重打包 | `CONV_PACK4=1` | `CONV_PACK4=0` |
| FP32 GEMM / 矩阵乘法 | `GEMM_ROW2=1`、`MATMUL_BLOCK4=1` | 均关闭 |

这些设置对应[树莓派对比](./benchmarks/raspberry-pi-zero-w.md)中 Aidget(speed) 使用的可移植 FP32 优化。本教程在主机上运行，不启用板端专用后端，也不复现目标设备的测量数据。脚本按配置读取 `build/mnist/generated/<profile>/`，并检查权重布局是否匹配。

demo 的输出包括：

```text
Output 0 (tensor 20): [0.0555046014, 0.120418303, 0.0860635713, 0.104777932, 0.110618643, 0.115247361, 0.0640889481, 0.108116403, 0.126379192, 0.108785063]
```

不同工具链可能产生微小的数值差异。这十个值只是随机网络的输出，**不代表有实际意义的数字识别概率**。`Output 0` 表示模型的第一个输出，`tensor 20` 是它在 TFLite 模型中的张量编号。

应用依次分配对齐的存储区域、绑定张量地址、填充输入、调用 `mnist_model_run()`，然后读取输出。由于内存规划器可能复用输入区域，**每次推理前都要重新填充输入**。生成的 `mnist.h` 包含定义，只能在一个 C 源文件中包含。

## 5. 检验数值一致性

```sh
python examples/mnist/evaluate.py check --profile speed
```

检查程序将相同的 FP32 输入分别交给编译后的 Aidget 应用和 LiteRT 的 `BUILTIN_REF` 参考算子，逐一比较十个输出。共测试 12 组输入：全 0、全 1、递增斜坡、棋盘格，以及随机种子 `42` 生成的八组随机数据。每组 Aidget 输入先预热一次，再连续执行三次，以检查内存复用下的运行结果。

通过时，末尾会显示：

```text
PASS: 12 synthetic inputs; all 10 outputs within 0.0001.
```

判定条件为最大绝对误差不超过 `1e-4`。每组输出和误差保存在 `build/mnist/speed/consistency.json`。检查失败会返回非零退出状态，应先查看报告再测量性能。通过检查只说明这些合成输入下的数值一致性，不代表识别准确率。

## 6. 测量性能

```sh
python examples/mnist/evaluate.py benchmark --profile speed --warmup 20 --runs 200
```

C 应用先预热 20 次，再使用单调时钟测量后续 200 次推理。每次都使用同一组全 1 输入。输入恢复、内存分配、文件访问、进程启动和打印不计入推理时间；两次时钟读取会带来少量计时开销。

命令输出平均、中位数和 p95 延迟、仅推理部分的每秒调用次数，以及内存需求。`build/mnist/speed/benchmark.json` 保存每次计时结果、资源大小、权重存储策略、构建设置、编译器信息和模型及构建标识。

| 指标 | 含义 |
| --- | --- |
| 平均 / 中位数延迟 | 测量结果的平均值 / 中间值 |
| p95 延迟 | 本次调用耗时的第 95 百分位数 |
| 每秒调用次数 | `1000 / mean_ms`，不包含应用预处理和数据传输 |
| 激活内存池 / 临时工作区 | 模型所需缓冲区，不含栈及应用状态 |
| Runner 文件字节数 | 包含模型和测试程序的主机可执行文件大小，不等于 MCU Flash 占用 |

这些数据测量的是**当前主机**，不是 ESP32 或树莓派。建议关闭其他高负载应用，并依次执行不同配置的测试。同一进程中的重复调用不能反映多次独立运行之间的波动。

若要比较 Aidget(size)，将同一个 TFLite 模型转换到独立目录，**不加 `--conv-pack4`**，再进行编译和评估：

```sh
python tools/converter/converter.py examples/mnist/lenet5_random.tflite mnist \
  --out-dir build/mnist/generated/size --weight-storage writable
python examples/mnist/evaluate.py build --profile size
python examples/mnist/evaluate.py check --profile size
python examples/mnist/evaluate.py benchmark --profile size --warmup 20 --runs 200
```

比较 `build/mnist/speed/benchmark.json` 和 `build/mnist/size/benchmark.json`。比较两种配置时，应在两次转换中使用相同的权重存储策略。如何取舍应根据实际处理器和编译器决定。

## 7. 集成到自己的应用

第 4 步已经完成了通过静态运行时库部署模型的流程。如果希望直接集成源码，可以将同一个生成的 demo 与运行时源码一起编译：

```sh
cc -O3 -flto -DAIDGET_OPT_SPEED=1 \
  -DAIDGET_CONV_PACK4=1 -DAIDGET_GEMM_ROW2=1 -DAIDGET_MATMUL_BLOCK4=1 \
  -DUSE_TENSORFLOW_ROUNDING -DUSE_FAST_EXP \
  -Iruntime/include -Ibuild/mnist/generated/speed \
  build/mnist/generated/speed/mnist_demo.c \
  runtime/src/*.c runtime/src/common/*.c runtime/src/operators/*.c \
  -lm -o build/mnist/source_demo
./build/mnist/source_demo
```

接入自己的应用时，用应用入口替换 demo，按照 [run.c](../examples/mnist/run.c) 中的顺序完成内存分配、地址绑定和推理。集成 `runtime/include/`、所需运行时源码或针对目标编译的库，以及两个生成的头文件。转换选项和运行时编译配置应保持一致。

对于 MCU 或 RTOS，使用开发板的工具链和构建系统编译；将主机文件输入替换为应用数据，并使用板端分配器或对齐的静态存储。测量性能时还需要板端计时器。最终的 C 应用不需要 Python、LiteRT 或 `.tflite` 文件。移植后应重新验证数值，并在目标设备上测量延迟、栈和最终固件各段大小。

静态库、动态库及模型库接口详见[使用与部署](./USAGE.md#deployment-options)；目标工具链的使用见[交叉编译](./USAGE.md#cross-compilation-and-target-integration)。

## 常见问题

| 问题 | 处理方式 |
| --- | --- |
| 缺少 Python 模块 | 使用运行脚本的同一个解释器安装依赖；只有重新生成模型时才需要 TensorFlow。 |
| 找不到 `make`、`cc` 或 `ar` | 安装本机 C 构建工具；激活 Python 环境不会安装这些工具。 |
| 缺少 `resources.json` 或生成的头文件 | 先完成第 3 步，再进行编译。 |
| 模型与代码不匹配，或提示编译后文件发生变化 | 修改模型或转换选项后，按顺序重新执行第 3–5 步。 |
| 权重布局与配置不匹配 | speed 转换时加 `--conv-pack4`，size 不加；两种配置的生成文件应分别保存到对应目录。 |
| 构建失败 | 查看 `build/mnist/<profile>/build.log`。此脚本面向当前主机构建，会覆盖本地交叉编译配置。 |
| 一致性检查失败 | 检查模型与构建产物是否对应，并查看各组误差；不要为了通过而直接放宽容差。 |
| 数字预测不正确 | 模型未经训练，任何输出都不能作为有效的识别结果。 |
