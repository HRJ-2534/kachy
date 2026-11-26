# Kachy

面向大模型推理的 KV Cache 分页内存管理课程项目。包含 Python 管理层、真实 PyTorch K/V 张量后端、Hugging Face 缓存适配，以及可选的 Rust 基础核心。

## 实现

- 固定大小块与序列页表，按需分配和回收。
- 引用计数、共享前缀与块级写时复制（COW）。
- LRU 页面换出、CPU 交换槽位与缺页恢复。
- 伙伴与位图分配策略。
- GPU–CPU 张量搬运、内容校验及失败恢复。
- 单请求输出一致性、共享与碎片、多序列交替生成及长文本容量实验。

HF 适配层导出连续缓存供模型原有注意力计算使用，没有实现直接读取分页块的 PagedAttention 内核。容量实验统计指定 KV 池预算；模型权重和注意力临时空间另计。

## 安装

Python 3.10 或以上。在仓库根目录运行：

```bash
python -m venv .venv
```

Linux 激活：`source .venv/bin/activate`；Windows PowerShell 激活：`.venv\Scripts\Activate.ps1`。

```bash
python -m pip install -r requirements-dev.txt
```

GPU 实验需安装与运行环境匹配的 CUDA 版 PyTorch。项目 GPU 验证环境为 RTX 4090 D、Python 3.12、PyTorch 2.3.0+cu121、Transformers 4.57.6，使用 Qwen2.5-0.5B FP16。模型权重不包含在仓库中。

## 测试

```bash
python -m pytest -q --ignore=scripts/tests/test_rust_block_allocator.py --ignore=scripts/tests/test_rust_page_table.py
```

无 GPU 时 CUDA 专用测试会跳过。测试所用小模型随机初始化，不下载模型权重。

可选 Rust 核心需要 Rust 工具链：

```bash
python -m pip install maturin
cd kachy_rs
maturin develop --release
cd ..
python -m pytest -q scripts/tests/test_rust_block_allocator.py scripts/tests/test_rust_page_table.py
```

## 运行示例

无需下载模型的 CPU 正确性检查：

```bash
python scripts/experiments/hf_ab_correctness.py --device cpu --dtype float32 --new-tokens 16
```

离线小模型机制实验（生成当前运行的 JSON 结果）：

```bash
python scripts/experiments/course_benefits.py --device cpu --output artifacts/course_cpu.json
```

真实模型 GPU 实验，将 `/path/to/Qwen2.5-0.5B` 替换为本地模型目录：

```bash
python scripts/experiments/hf_ab_correctness.py --model-id /path/to/Qwen2.5-0.5B --device cuda --dtype float16 --new-tokens 16
python scripts/experiments/tensor_cuda_smoke.py --dtype float16 --warmup 5 --iterations 50
python scripts/experiments/course_benefits.py --model /path/to/Qwen2.5-0.5B --device cuda --output artifacts/course_gpu.json
python scripts/experiments/multisequence_decode.py --model /path/to/Qwen2.5-0.5B --device cuda --output artifacts/multisequence.json
python scripts/experiments/longbench_kv.py --model /path/to/Qwen2.5-0.5B --device cuda --output artifacts/longbench.json
```

容量边界通过 `longbench_kv.py --pool-blocks 128 --input-limits 2048 4096 8192 --new-tokens 4` 配置；将块数改为 256、512 即可测试其他预算，每次指定不同的 `--output`。每块默认 16 token，Qwen2.5-0.5B FP16 对应 24、48、96 MiB KV 池。

模拟器分配策略与碎片实验：

```bash
cd scripts
python -m experiments.allocator_comparison
python -m experiments.fragmentation
python -m experiments.swap_experiment
```

以上结果由脚本现场生成；输出路径已存在时，部分脚本会要求使用新路径。源码目录保留 Git 版本信息供实验记录使用，建议通过 `git clone` 获取后运行。

## 目录

```text
scripts/kachy/        Python 核心、张量后端和 HF 适配
scripts/experiments/  可执行实验与正确性检查
scripts/tests/       单元测试、回归测试及 golden 用例
kachy_rs/            可选 Rust 基础分配器与页表
data/longbench/      八条 Qasper 样本及来源、许可和哈希
```

LongBench 样本用于固定预算下的缓存管理验证，不计算标准问答分数。数据来源与署名见 [data/longbench/README.md](data/longbench/README.md)。

需要完整换出和恢复语义时，使用 `SwappingPageTable` / `TensorSwappingPageTable`。基础 `BlockAllocator` 与 `PageTable` 是跨语言契约参考层，不能单独代替真实换页路径。
