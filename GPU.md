# P4 · 并行训练九个稀疏字典 / Training nine sparse dictionaries in parallel

## 实验说明 / Experiment

主机用 NumPy 生成与参考程序一致的初值。设备把三个惩罚系数与三个种子放在首维，计算 500 步梯度、Adam 更新、解码行归一化及测试指标。批量控制每次累积的样本数，每次更新仍使用全部训练数据。惩罚为零且种子为 7 时，平均活跃单元数约为 9.979，覆盖数为 0。若复核失败，请先比较首步梯度，再追踪最早改变开关状态的 ReLU。

NumPy creates matching initial draws. The leading tensor dimension indexes three penalties crossed with three seeds. The device computes 500 steps of gradients, Adam updates, decoder normalization and test metrics. Batch size sets the gradient chunk length. Each update still uses all training rows. At zero penalty and seed 7, check mean active count near 9.979 and coverage 0. On a discrepancy, compare first-step gradients and locate the earliest ReLU switching change.

## 环境 / Environment

在项目目录中打开独立的 Python 3.12 环境。下面给出 Linux 或 Windows 上兼容 CUDA 12.8 的 NVIDIA 驱动对应的安装示例。已有可用的 CUDA 版 PyTorch 时，只需安装项目依赖。其他驱动或平台请查 [PyTorch 安装选择器](https://pytorch.org/get-started/locally/) 与 [官方版本表](https://pytorch.org/get-started/previous-versions/)。

Use an isolated Python 3.12 environment in this project directory. This example targets Linux or Windows with an NVIDIA driver compatible with CUDA 12.8. Skip the second line if your PyTorch build already supports your GPU. For another platform or driver see the [PyTorch selector](https://pytorch.org/get-started/locally/) and [version matrix](https://pytorch.org/get-started/previous-versions/).

```sh
python -m pip install -r requirements.txt
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

纯 CPU 环境可将第二行替换为以下命令。For a CPU environment, substitute the following second line.

```sh
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
```

## 运行与复核 / Run and check

先用自动选择模式。检查输出中 runtime.device 与 runtime.check.passed。只要 PyTorch 能看到 CUDA，auto 就选第一块可见卡。明确选择 CUDA 时，设备不可用会直接报错。cpu 强制使用 CPU。另一块可见卡可写成 cuda:1。

Start with automatic selection. Inspect runtime.device and runtime.check.passed. Auto uses the first visible GPU if PyTorch detects CUDA. Explicit CUDA requests fail when unavailable. Use cpu to force the host or cuda:1 to select a second visible card.

```sh
python gpu.py --device auto --batch-size 256 --check
python gpu.py --device cpu --batch-size 31 --check
```

在 CUDA 机器上另做两次检查。On a CUDA machine, run both explicit checks.

```sh
python gpu.py --device cuda --batch-size 256 --check
python gpu.py --device cuda:0 --batch-size 31 --check
```

所有浮点张量均为双精度。--check 在设备运行完成后，用同一批输入重新执行 solution.run 的 NumPy 实现，逐项核对所有字段。整数与类别要求完全相等，浮点使用 math.isclose，rtol=2e-06、atol=1e-08。字段缺失或误差超限时进程返回失败并报告字段路径。时间含数据上卡与结果取回，排除读取输入和额外的参考运行。peak_allocated_bytes 是 PyTorch 分配的峰值显存。小型教学数据中设备调用开销可能大于实际运算时间。

Floating-point tensors use double precision. After the tensor run, --check independently executes the NumPy implementation in solution.run on identical inputs. It checks every field. Integers and categories must match exactly. Floating comparisons use math.isclose with rtol=2e-06 and atol=1e-08. A missing field or mismatch returns a nonzero exit code and an offending path. Timing includes transfers and result retrieval, excluding input reads and the additional reference run. peak_allocated_bytes measures peak GPU memory allocated by PyTorch. Dispatch overhead may dominate these small examples.

本版验证使用 PyTorch 2.10.0 CPU。批量 256 时，最大浮点绝对差为 7.87e-16。另用 31 与 10000 复核了尾批和单批路径。尚无 CUDA 硬件实测结果。

This edition was checked with PyTorch 2.10.0 on CPU. The maximum absolute numerical difference at batch size 256 was 7.87e-16. Sizes 31 and 10000 also passed. CUDA hardware execution remains unverified.
