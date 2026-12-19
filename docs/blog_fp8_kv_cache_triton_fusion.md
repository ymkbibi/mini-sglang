# 单卡 L4 极限压榨：为 mini-sglang 从零实现 FP8 KV Cache 与 Triton 全链路融合算子

> **环境与硬件**：1 × NVIDIA L4（Ada Lovelace `sm_89`，24 GB GDDR6，峰值带宽约 300 GB/s，原生支持 FP8 E4M3FN）｜PyTorch `2.9.1+cu128`｜FlashInfer `0.7.7`｜CUDA `13.0`
>
> **模型与分支**：`Qwen/Qwen3-4B`、`Qwen/Qwen3-8B`｜[`mini-sglang`](https://github.com/sgl-project/mini-sglang) 分支 `feat/fp8-kv-cache`

---

## 0. 引言与核心结论（TL;DR）

大多数大模型推理优化文章都跑在 H100 / H200（80–141 GB HBM3，带宽 3.35–4.8 TB/s）上，但在推理成本敏感的边缘与云端部署场景中，**NVIDIA L4** 这样的中端推理卡面临着截然不同的双重紧箍咒：

1. **极低的显存带宽（~300 GB/s，约为 H100 的 1/10）**：Decode 阶段的 Attention 极度受限于 KV Cache 访存带宽，带宽利用率动辄逼近 80%；
2. **局促的 24 GB 显存容量**：部署 `Qwen3-8B`（BF16 权重约 16 GB）后，留给 KV Cache 的显存仅剩 ~3.3 GiB，只能容纳 **24,001 个 token**——高并发或长上下文请求立刻撞上“容量墙”，被迫排队与换出。

幸运的是，L4 基于 Ada Lovelace（`sm_89`）架构，**原生支持 FP8（E4M3FN）**。与此同时，SGLang 官方推出的教学级精简推理框架 [`mini-sglang`](https://github.com/sgl-project/mini-sglang)（约 5,000 行 Python）架构极其清爽，但原生尚未支持 FP8 KV Cache，且 Attention 前置链路（`q_norm` → `k_norm` → `RoPE` → `store_kv`）以多个独立 kernel 串行执行。

本项目沿着 **“兼容性门槛 → 框架层 FP8 KV Cache → Triton 分步融合算子（V1→V2→V3）→ 系统级端到端与精度评测”** 的完整 AI Infra 工程闭环，在单张 L4 上落地了整套优化。

### 核心实测战果一览

| 维度 | 指标（1 × NVIDIA L4） | BF16 基线 | FP8 + Triton V3 | 提升 / 变化 |
|---|---|---:|---:|---:|
| **KV 容量** | `Qwen3-4B` (`memory_ratio=0.85`) | `73,975 tokens` | **`147,950 tokens`** | **精准 2.000×** |
| **KV 容量** | `Qwen3-8B` (`memory_ratio=0.88`) | `24,001 tokens` | **`48,003 tokens`** | **精准 2.000×** |
| **Decode Attention** | `nsys` 实测均值 (`bs=16, in=1024`) | `282.46 µs/层` | **`166.63 µs/层`** | **1.69× 提速 (-41.0%)** |
| **前置融合链路** | `nsys` 启动次数 / Decode 中位延迟 | `9,504 次` / `16.96 µs` *(FP8 Unfused)* | **`1,188 次` / `2.46 µs`** | **8× 减启动 / 6.9× 加速** |
| **算子微基准** | FP8 全链路 Decode (`N=1..64`) / Prefill (`N=8192`) | `19.5–33.5 µs` / `1833 µs` | **`5.5–10.7 µs` / `918 µs`** | **3.13×–3.56× / 205.7 GB/s (68.6% 峰值)** |
| **4B 纯执行吞吐** | 同 KV token 预算 (`70k pages`, `bs=32, in=1024`) | `410.17 tok/s` (`9.61 GiB`) | **`467.34 tok/s`** (`4.81 GiB`) | **`+13.94%`（显存减半）** |
| **4B 在线延迟** | `bs=32, in=1024, out=256` TPOT P50 / P99 | `65.57 / 77.63 ms` | **`55.83 / 67.32 ms`** | **`-14.85%` / `-13.29%`** |
| **8B 容量破墙** | 高并发 `bs=32, in=1024` / 长上下文 `bs=16, in=2048` | `169.47` / `88.35 tok/s` | **`275.37` / `145.96 tok/s`** | **`+62.49%` / `+65.21%`** |
| **精度与确定性** | `Qwen3-4B` WikiText-2 分块 PPL / GSM8K (200 题) | `15.3912` / `92.50%` | **`15.2113` / `92.00%`** | **PPL 无退化 / GSM8K 仅差 1 题 (-0.50%)** |

> **与社区现状的对比**：在调研上游 `sgl-project/mini-sglang` 时，我们确认社区已有 PR #132 尝试加入 FP8 KV Cache Pool，但在 Issue #203 中因缺少严格的 PPL / GSM8K 精度评测和系统性能基准而被暂缓合入。本项目在打通框架层与 CUDA Graph 的基础上，补齐了**低带宽卡定量 Roofline/Amdahl 分析**、**Triton V1/V2/V3 渐进式融合算子（兼顾 FP8 与 BF16）**以及**覆盖真实 Paged KV 读写路径的严格精度评估**。

---

## 1. 为什么在 L4 上做 FP8 KV Cache + 算子融合？先算一笔账

动手改代码之前，先用 Roofline 和显存账本把问题量化清楚。

### 1.1 容量账本：`Qwen3-8B` 的 24 GB 显存窘境

以 `Qwen3-8B` 为例（36 层、GQA 32 Q heads / 8 KV heads、`head_dim = 128`），在 BF16（2 Byte/elem）下，**每新增 1 个 token 的 KV Cache 占用**为：

$$\text{KV/token}_{\text{BF16}} = 36 \times 8 \times 128 \times 2\text{ (K\&V)} \times 2\text{ B} = 147{,}456\text{ B} = 144\text{ KiB}$$

L4 的物理显存为 `23,034 MiB`（`22.49 GiB`）。加载完约 `15.3 GiB` 的 BF16 模型权重，再扣除激活显存、FlashInfer workspace 与 CUDA Graph 显存缓冲后（`memory_ratio=0.88`），留给 KV Cache Pool 的物理显存只剩 **`3.30 GiB`**——换算下来只能存 **`24,001 tokens`**。

只要同时进来 32 条 `in=1024, out=256` 的请求（总需 `40,960 tokens`），或者 16 条 `in=2048, out=256` 的长上下文请求（总需 `36,864 tokens`），BF16 KV 池就会直接满载，调度器只能将超出的请求压回等待队列分批执行。

而把 KV Cache 压缩为 **FP8 E4M3FN**（1 Byte/elem）后，单 token 占用直接减半为 **72 KiB**，同样的 `3.30 GiB` 显存可以稳稳装下 **`48,003 tokens`**，上述两个高负载场景全部一次装入并发执行。

### 1.2 带宽账本：为什么 Decode Attention 吃满 L4 带宽？

Decode 阶段每步每个序列只生成 1 个新 token，却需要把该序列历史所有 token 的 K、V 从显存里完整读一遍。以 `Qwen3-4B`（36 层、8 KV heads、`head_dim=128`）、`bs=16`、上下文长度 `1024` 为例，单层 Decode Attention 仅读取 BF16 KV Cache 的最小数据量就是：

$$\text{Bytes/layer}_{\text{BF16}} = 16 \times 1024 \times 8 \times 128 \times 2\text{ (K\&V)} \times 2\text{ B} = 67.1\text{ MB}$$

在算术强度（Arithmetic Intensity）极低（GQA 组大小仅 4，每读 1 Byte KV 只做约 4 FLOPs）的情况下，算子完全落在 Roofline 的**访存受限（Memory-Bound）区**。BF16 → FP8 E4M3FN 直接将 HBM 读取量腰斩至 `33.6 MB/layer`，这是低带宽卡上立竿见影的加速来源。

### 1.3 为什么选择 E4M3FN 而不是 E5M2？

| 格式 | 符号位 / 指数位 / 尾数位 | 最大有限值 | 特点与适用场景 |
|---|---|---|---|
| **FP8 E4M3FN** | 1 / 4 / 3 | `448.0` | 精度更高（3 bit 尾数），无 `Inf`，仅 `0x7F`/`0xFF` 为 `NaN`；**最适合 KV Cache 与前向激活/权重** |
| **FP8 E5M2** | 1 / 5 / 2 | `57344.0` | 动态范围大但尾数仅 2 bit（量化噪声显著更大），常用于反向梯度 |

KV Cache 经过 RMSNorm / QK-Norm 后的激活值动态范围相对温和，对**相对精度（尾数位数）**远比对超大指数范围敏感，因此行业标准（FlashInfer、SGLang、vLLM）统一选用 **E4M3FN**。

---

## 2. 阶段 0：方法论先行——兼容性门槛与 BF16 基线画像

在修改一行框架代码之前，我们刻意先做了两件事：**验证底层算子兼容性**与**抓全 BF16 基线 Profile**。

### 2.1 5 项 FlashInfer FP8 独立兼容性门槛

盲目改完整个框架才发现底层 Attention 库在 `sm_89` + CUDA Graph 下不兼容或静默出错，是 GPU 开发最常见的返工。因此我们编写了独立测试 [`tests/test_fi_fp8_compat.py`](../tests/test_fi_fp8_compat.py)，脱离 `mini-sglang` 引擎直接构造与 Qwen3 相同几何形状（32 QO heads / 8 KV heads / `head_dim=128`）的 paged KV pool，逐项验收：

1. **BF16 Prefill + Decode 基线**：输出全部有限，无 NaN/Inf；
2. **FP8 Prefill**（`q=BF16, kv=FP8 E4M3FN, scale=1.0`）：与 BF16 对比余弦相似度 `cos = 0.999422`；
3. **同池 FP8 Decode**（Prefill 写入的同一 FP8 pool 直接切入 Decode）：`cos = 0.999293`；
4. **非单位 Scale 生效性验证**（`k_scale=0.5, v_scale=2.0`）：反量化后平均绝对误差 `0.00486`，远低于未传 scale 时的 `0.07112`，确认 FlashInfer 内部遵循 $x \approx s \cdot x_{\text{fp8}}$ 约定且 scale 参数真正生效；
5. **CUDA Graph 捕获与两次重放**：与 FP8 eager 对比 **`max_abs_err = 0.000000`**（逐位一致）。

5/5 绿灯通过，排除了底层依赖风险。

### 2.2 用 `nsys --cuda-graph-trace=node` 给 BF16 基线拍 X 光

跑 `Qwen3-4B`（`bs=16, in=1024, decode=32`），必须加上 `--cuda-graph-trace=node` 参数，否则 Nsight Systems 只会把整个 CUDA Graph 折叠成一个黑盒 `cudaGraphLaunch`！展开节点后，我们在 BF16 基线上看到了极具指导意义的真相：

- **Decode Attention（1,116 次调用）**：平均 **`282.46 µs/层`**（单步 36 层合计 `10.17 ms`），按 `67.1 MB / 282.46 µs` 换算有效带宽高达 **`237.5 GB/s`**，已经吃满 L4 理论峰值（300 GB/s）的 **79%**！这彻底坐实了优化 KV 带宽的价值。
- **BF16 GEMM 仍是全局大头**：CUTLASS / cuBLAS BF16 GEMM 合计占据约 **79%–83%** 的总 GPU 时间。这条数据非常关键——它提前告诉我们后续每一项优化的 **Amdahl 上限**在哪里。
- **Attention 前置链路已现碎片化**：每层在进入 Attention 前要依次调用 `QKRMSNorm`（Q、K 各一次）、`RoPE`、`store_kv_cache` 共 4 次 kernel（累计 4,752 次启动、`129.07 ms`）。

---

## 3. 阶段 1：框架层 FP8 E4M3FN KV Cache 设计与踩坑实录

阶段 1 的目标是用最干净的架构改动打通 `--kv-cache-dtype fp8_e4m3`，先用 PyTorch 端 `clamp + cast` 作为参考写入路径验证端到端正确性与带宽/容量收益，同时为阶段 2 的算子融合提供可精确对标的 Baseline。

### 3.1 端到端数据流架构

```mermaid
flowchart TD
    CLI["CLI / API<br/>--kv-cache-dtype fp8_e4m3<br/>--kv-cache-k/v-scale<br/>--kv-fusion-mode v3"] --> CFG["EngineConfig & _adjust_config()<br/>校验 dtype / backend=fi / page_size=1"]
    CFG --> POOL["Engine._determine_num_pages()<br/>按 kv_cache_dtype.itemsize 计算页数 (2.0x)"]
    POOL --> MHA["MHAKVCache (FP8 E4M3FN Buffer)<br/>uint8 视图清零 dummy page + 保存按层 k/v_scale"]
    CFG --> CTX["Global Context<br/>分离 model/query dtype 与 kv_fusion_mode"]
    CTX --> ATTN["AttentionLayer.forward()<br/>分派 unfused / v1 / v2 / v3 路径"]
    MHA --> FI["FlashInferBackend<br/>FIMetadata 拆分 q_dtype(BF16) & kv_dtype(FP8)<br/>plan() + run(k_scale, v_scale) + CUDA Graph"]
    ATTN --> FI
```

核心改动仅分布在 6 个模块中，保持了 `mini-sglang` 极简的代码风格：
- [`server/args.py`](../python/minisgl/server/args.py) & [`engine/config.py`](../python/minisgl/engine/config.py)：新增 `--kv-cache-dtype {auto, fp8_e4m3}`、`--kv-cache-k-scale`、`--kv-cache-v-scale`（支持标量或按层 tuple，预留离线校准接口）及合法性校验；
- [`core.py`](../python/minisgl/core.py) & [`engine/engine.py`](../python/minisgl/engine/engine.py)：将模型计算 `dtype` 存入 `Context`，`_determine_num_pages` 改用 `self.kv_cache_dtype.itemsize` 计算单页显存；当 `kv_cache_dtype=fp8_e4m3` 时自动校验 `attention_backend == "fi"` 与 `page_size == 1`，不兼容后端（`fa`/`trtllm`）显式报错；
- [`kvcache/mha_pool.py`](../python/minisgl/kvcache/mha_pool.py)：分配 `torch.float8_e4m3fn` KV Buffer、管理按层 `k_scale / v_scale` 与倒数 `inv_scale`；
- [`attention/fi.py`](../python/minisgl/attention/fi.py)：`FIMetadata` 显式拆分 `q_dtype` 与 `kv_dtype`，透传至 Prefill / Decode / `CUDAGraphBatchDecodeWithPagedKVCacheWrapper` 的 `plan()`，并在 `run()` 中按层传入 `k_scale` / `v_scale`。

### 3.2 两个容易踩坑的 FP8 E4M3FN 工程细节

#### 坑 1：E4M3FN 没有 `Inf`，溢出直接变 `NaN`
与 FP16/BF16 不同，FP8 E4M3FN 标准（FN = Finite, No Infinities）没有无穷大编码，任何绝对值大于 `448.0` 的数值在强转 `torch.float8_e4m3fn` 时可能直接变成 `NaN`（`0x7F` / `0xFF`），一旦进入 Softmax 就会污染整条序列。因此写入前必须做**饱和截断**：

```python
FP8_E4M3_MAX = float(torch.finfo(torch.float8_e4m3fn).max)  # 448.0

k_fp8 = (k.float() * k_inv).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
```

#### 坑 2：CUDA Graph Dummy Page 的未初始化字节污染
`mini-sglang` 在 `MHAKVCache` 末尾额外分配了 1 个 dummy page，用于吸收 CUDA Graph 补齐（padding）请求的写入与读取。`torch.empty(...)` 分配的显存残留着随机字节，对于 BF16 几乎不会撞上 NaN，但在 8-bit 的 FP8 E4M3FN 中，`0x7F` 和 `0xFF` 两个编码（2/256 ≈ **0.78% 概率**）都是 `NaN`！一个 dummy page 里随便就有几十个 NaN。

解决方法是在初始化时通过零拷贝 `uint8` 视图显式清零 dummy page（PyTorch 早期某些版本不直接支持 FP8 的 `.zero_()`，用 `uint8` 视图既安全又通用）：

```python
if num_pages > 0:
    self._kv_buffer.view(torch.uint8)[:, :, -1].zero_()
```

同样地，Stage 1 v1 写入路径也巧妙地利用了零拷贝 `.view(torch.uint8)`，直接复用了 `mini-sglang` 原有的 warp-copy `store_cache` CUDA kernel 完成 1-byte FP8 散射写入。

### 3.3 阶段 1 实测结果：喜忧参半，自然引出阶段 2

阶段 1 在 L4 上一跑通就交出了漂亮的答卷：
- **KV 容量精准翻倍**：`Qwen3-4B`（`memory_ratio=0.85`）从 `73,975` 翻倍至 **`147,950 tokens`**（**2.000×**，同样占用 `10.16 GiB`）；
- **Decode Attention 提速 1.69×**：`nsys` 实测从 `282.46 µs/层` 骤降至 **`166.78 µs/层`**（-41.0%）；
- **端到端吞吐**：`bs=32, in=1024` 提升 **`+13.53%`**（`405.24 → 460.06 tok/s`），`bs=8, in=4096` 提升 **`+12.01%`**；而超过 BF16 74k KV 容量墙的 `bs=64, in=1536` 直接从 `324.80` 暴涨至 **`475.28 tok/s`（`+46.33%`）**！
- **确定性验证**：`FP8 eager vs CUDA Graph` 4 步 decode logits **`max_abs_err = 0.00000`**，greedy 输出逐字一致；`BF16 vs FP8` 前 4 步 logits 余弦相似度 `0.9980–0.9986`，`top1_match` 4/4 全一致。

**但是，仔细看 `bs=1` 和 `nsys` 报告，我们发现了一个“反常”现象**：
- `bs=1, in=1024` 的离线吞吐竟然比 BF16 **微降了 `-0.37%`**（`29.42 → 29.31 tok/s`）！
- 翻开 `phase1_fp8_4b/profile/nsys_kern_sum_nodes.txt`，真相大白：PyTorch 侧对 K、V 分别做 `clamp` 和 `.to(float8_e4m3fn)`，每层凭空多出了 **4 个小 kernel**（2 次 `clamp` + 2 次 `float8_copy`）！整个 Attention 前置链路从 BF16 时的 4 个 kernel 膨胀到了 **8 个 kernel/层**，33 个前向步（prefill + 32 decode）累计产生 **9,504 次 kernel 启动**，总耗时从 `129.07 ms` 恶化至 **`145.39 ms`**（Decode 阶段单层中位耗时从 `8.20 µs` 翻倍到 `16.96 µs`）！

这正是阶段 2 **算子融合**最硬核、最自然的动机。

---

## 4. 阶段 2：从 8 个 Kernel 到 1 个——Triton 分步融合算子设计

### 4.1 访存与启动瓶颈分析

在阶段 1 的 Unfused 路径中，单个 token 的 Q、K、V 在进入 FlashInfer Attention 前，要经历多达 **8 次独立 kernel 启动**和反复的 HBM 读写：

```mermaid
flowchart LR
    subgraph Unfused["阶段 1 Unfused（每层 8 个 Kernel，反复读写 HBM）"]
        direction LR
        U0["packed QKV<br/>(HBM)"] --> U1["q_norm<br/>(读Q写Q)"]
        U1 --> U2["k_norm<br/>(读K写K)"]
        U2 --> U3["RoPE<br/>(读QK写QK)"]
        U3 --> U4["K/V clamp ×2<br/>(读KV写临时buf)"]
        U4 --> U5["K/V cast FP8 ×2<br/>(读临时buf写FP8)"]
        U5 --> U6["store_cache<br/>(读FP8散射写Pool)"]
    end

    subgraph FusedV3["阶段 2 Triton V3（每层 1 个 Kernel，单次读写）"]
        direction LR
        F0["packed QKV<br/>(非连续视图直读)"] --> F1["_fused_qkv_norm_rope_store_kernel<br/>Q CTA: Norm+RoPE → 原地写BF16<br/>K CTA: Norm+RoPE+Quant → 散射写K Pool<br/>V CTA: Quant → 散射写V Pool"]
    end
```

算一笔字节数：在 `Qwen3-4B`（32 QO / 8 KV / `D=128`）上，V3 全融合的理论最小算法访存量（读 `Q, K, V` BF16 + 写回 `Q` BF16 + 写入 `K, V` FP8 + 少量 `cos/sin/pos/out_loc`）仅为 **23.0 KB/token**，而 Unfused 路径因中间写回再读出，实际 HBM 流量膨胀了 **2× 以上**，且小 batch 下的 kernel launch 开销占主导。

### 4.2 渐进式融合演进：V1 → V2 → V3

为了可验证、可消融、可定位每一步的收益，我们在 [`python/minisgl/kernel/triton/fused_kv_cache.py`](../python/minisgl/kernel/triton/fused_kv_cache.py) 中实现了 3 个渐进式融合版本，并通过 `--kv-fusion-mode {unfused, v1, v2, v3}`（或环境变量 `MINISGL_KV_FUSION_MODE`）一键切换，**同时原生支持 FP8 E4M3FN 与 BF16 两种 KV Cache 模式**，也兼容无 QK-Norm 的模型（如 Llama/Mistral）：

| 模式 | 融合范围 | FP8 每层 Kernel 数 | BF16 每层 Kernel 数 |
|---|---|---:|---:|
| `unfused` | FlashInfer Q/K-Norm + RoPE + PyTorch clamp/cast + `store_cache` | 8 | 4 |
| `v1` | 融合 K/V 量化 + Paged Store (`fused_quant_store_kv_triton`) | 4 | 4 |
| `v2` | Q 分支 (Norm+RoPE) + KV 分支 (Norm+RoPE+Quant+Store) | 2 | 2 |
| **`v3`** | **单 Kernel 全链路 QKV 融合 (`fused_qkv_norm_rope_store_triton`)** | **1** | **1** |

### 4.3 V3 Kernel 的四个核心微架构设计

#### 设计 1：2D Warp-per-Head 网格与小 Batch 高占用率
```python
def _select_num_warps(head_dim: int) -> int:
    # head_dim <= 128 时每 token-head 仅用 1 个 warp (32 线程)
    return 1 if head_dim <= 128 else 2

grid = (num_tokens, num_qo_heads + 2 * num_kv_heads)
```
为什么坚持 1 warp 处理 1 个 token-head？
- 在 Decode `bs=1`（`num_tokens = 1`）的极端小 batch 下，Qwen3 依然能启动 `1 × (32 + 2×8) = 48` 个独立 CTA，立刻铺满 L4 全部 58 个 SM 中的 **83%**！如果按 token 划分 CTA（仅 1 个 block），SM 利用率将暴跌至 1.7%。
- 32 个线程处理 `head_dim = 128`，每个线程刚好持有 `4` 个元素（前半段 2 个 + 后半段 2 个），寄存器压力极低，便于高 occupancy 隐藏访存延迟。

#### 设计 2：零 Shared Memory 的纯 Warp-Shuffle RMSNorm + NeoX RoPE 寄存器直通
Qwen3 采用 NeoX 风格 RoPE（将 `head_dim=128` 对半拆为 `[0:64]` 和 `[64:128]` 配对旋转）。我们在加载时直接把 `x_lo`（`offs = 0..63`）与 `x_hi`（`offs + 64`）同时读入寄存器：
- `sum_sq = tl.sum(x_lo * x_lo + x_hi * x_hi, axis=0)`：由于 `num_warps = 1`，Triton 编译器直接将其降级为 **5 条硬件 `__shfl_xor_sync` warp-shuffle 指令**，**零共享内存占用、零 `__syncthreads()` 同步栅栏**！
- 紧接着在寄存器内无缝完成 `inv_rms` 缩放 → 乘 `norm_weight` → NeoX RoPE 旋转 → `inv_scale` 乘法 + `clamp(-448, 448)` + `.to(tl.float8e4nv)`，最后一次性散射写回 paged KV cache。

```python
# _fused_qkv_norm_rope_store_kernel 中 K 分支核心计算（全寄存器流水，无中间落盘）
x_lo = tl.load(base_k + offs).to(tl.float32)
x_hi = tl.load(base_k + HALF_DIM + offs).to(tl.float32)

if HAS_K_NORM:
    sum_sq = tl.sum(x_lo * x_lo + x_hi * x_hi, axis=0)
    inv_rms = tl.rsqrt(sum_sq / HEAD_DIM + k_eps)
    w_lo = tl.load(k_norm_w_ptr + offs).to(tl.float32)
    w_hi = tl.load(k_norm_w_ptr + HALF_DIM + offs).to(tl.float32)
    x_lo = x_lo * inv_rms * w_lo
    x_hi = x_hi * inv_rms * w_hi

cos = tl.load(base_cs + offs).to(tl.float32)
sin = tl.load(base_cs + HALF_DIM + offs).to(tl.float32)
y_lo = x_lo * cos - x_hi * sin
y_hi = x_hi * cos + x_lo * sin

if IS_FP8:
    out_lo = tl.clamp(y_lo * k_inv_scale, -448.0, 448.0).to(tl.float8e4nv)
    out_hi = tl.clamp(y_hi * k_inv_scale, -448.0, 448.0).to(tl.float8e4nv)
else:
    out_lo = y_lo.to(k_cache_ptr.dtype.element_ty)
    out_hi = y_hi.to(k_cache_ptr.dtype.element_ty)

dst_k = k_cache_ptr + slot * kc_stride_t + h * kc_stride_h
tl.store(dst_k + offs, out_lo)
tl.store(dst_k + HALF_DIM + offs, out_hi)
```

#### 设计 3：CTA 级三路分流，零 Warp Divergence
在 `grid` 的第二维 `pid_h` 上：
- `pid_h < NUM_QO_HEADS`：处理 **Q**（Norm + RoPE → 原地写回 BF16）
- `NUM_QO_HEADS <= pid_h < NUM_QO_HEADS + NUM_KV_HEADS`：处理 **K**（Norm + RoPE + FP8 Quant → 散射写 `k_cache[slot]`）
- 其余：处理 **V**（FP8 Quant → 散射写 `v_cache[slot]`）

因为分支条件仅依赖 `pid_h`（CTA 常量），同一个 warp 内所有 32 条线程永远走完全相同的分支，**零 Warp Divergence**。

#### 设计 4：零拷贝直读非连续 Packed QKV & CUDA Graph 友好
`mini-sglang` 的 QKV 投影输出是一个连续的 packed 矩阵 `qkv: [N, (32+8+8)*128]`，`q, k, v = qkv.split(...)` 得到的是**非连续视图（`stride(0) = 6144`）**。我们的 Triton kernel 显式接收 `q_stride_t / k_stride_t / v_stride_t` 与 `stride_h`，直接按 stride 寻址，省去 `.contiguous()` 的整张张量拷贝；同时函数体内零临时张量分配、零 CPU-GPU 同步，天然支持 CUDA Graph 捕获与重放。

### 4.4 微基准与 Roofline 带宽分析

使用 [`experiments/bench_fused_kv_cache.py`](../experiments/bench_fused_kv_cache.py) 在 NVIDIA L4 上对 `num_tokens = 1, 16, 64, 256, 1024, 4096, 8192` 进行全面测试（单元测试 [`tests/test_fused_kv_cache.py`](../tests/test_fused_kv_cache.py) 覆盖非单位 scale、随机散射 `out_loc`、槽位覆盖、超界/`±Inf` 防 NaN 全部通过）：

![Triton Pre-Attention Fusion Microbenchmark on NVIDIA L4](./assets/chart1_microbench_latency_bw.svg)

| 模式 | `N` | Unfused (µs) | V1 (µs) | V2 (µs) | **V3 (µs)** | **V3 加速比** | **V3 有效带宽** | 占 L4 峰值 (300 GB/s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **FP8** | 1 | 19.49 | 13.23 | 8.58 | **5.47** | **3.56×** | 4.31 GB/s | 1.4% |
| **FP8** | 16 | 25.70 | 16.39 | 11.45 | **7.32** | **3.51×** | 50.47 GB/s | 16.8% |
| **FP8** | 64 | 33.50 | 25.00 | 16.87 | **10.69** | **3.13×** | 137.99 GB/s | 46.0% |
| **FP8** | 256 | 61.41 | 51.91 | 41.03 | **39.41** | **1.56×** | 149.74 GB/s | 49.9% |
| **FP8** | 1024 | 163.43 | 146.34 | 140.94 | **138.34** | **1.18×** | 170.61 GB/s | 56.9% |
| **FP8** | 4096 | 660.90 | 607.64 | 477.63 | **479.37** | **1.38×** | 196.94 GB/s | 65.6% |
| **FP8** | 8192 | 1833.02 | 1657.93 | 917.88 | **918.00** | **2.00×** | **205.68 GB/s** | **68.6%** |
| **BF16** | 1 | 13.06 | 13.26 | 9.15 | **5.26** | **2.48×** | 4.87 GB/s | 1.6% |
| **BF16** | 16 | 16.39 | 16.86 | 11.52 | **7.31** | **2.24×** | 55.01 GB/s | 18.3% |
| **BF16** | 8192 | 1749.05 | 1736.70 | 984.66 | **984.54** | **1.78×** | **208.82 GB/s** | **69.6%** |

几点值得玩味的微基准观察：
1. **Decode 尺度（`N=1..64`）**：受限于 kernel launch 延迟与小数据量 HBM 往返，V1 → V2 → V3 呈阶梯式跃升，V3 拿到 **3.13×–3.56×** 加速（BF16 下也高达 **1.93×–2.48×**）；
2. **Prefill 尺度（`N=4096..8192`）**：数据量超过 L4 的 48 MB L2 Cache 后（`N=8192` 算法流量达 ~189 MB），Unfused 路径因中间缓冲反复打穿 L2 导致有效带宽掉到 `103 GB/s`，而 V3 单遍读写将有效带宽稳稳推至 **`205.68 GB/s`（68.6% 峰值，BF16 达 `208.82 GB/s` = 69.6% 峰值）**——对于带有非连续 stride 读取与随机页表散射写入的算子而言，这是一个相当扎实的工程水准。

### 4.5 `nsys` 实锤与 Amdahl 定律的诚实验证

再次用 `nsys --cuda-graph-trace=node` 抓 `Qwen3-4B (bs=16, in=1024, dec=32)` 的三阶段对比：

![Nsight Systems Kernel Breakdown across Phase 0, 1, 2](./assets/chart2_nsys_kernel_breakdown.svg)

| 阶段 | Decode Attention 均值 | 前置链 Kernel 家族 / 启动次数 | 前置链总耗时 | 前置链 Decode 中位/层 |
|---|---:|---:|---:|---:|
| Phase 0: BF16 Unfused | `282.46 µs/层` (`315.23 ms`) | 3 类 / `4,752 次` | `129.07 ms` | `8.20 µs` |
| Phase 1: FP8 Unfused | `166.78 µs/层` (`186.12 ms`) | 5 类 / `9,504 次` | `145.39 ms` | `16.96 µs` |
| **Phase 2: FP8 + Triton V3** | **`166.63 µs/层`** (`185.96 ms`) | **1 类 / `1,188 次`** | **`60.41 ms`** | **`2.46 µs`** |

看这组数据，有两个非常有说服力的结论：
1. **融合完全按预期生效**：5 类 kernel（`QKRMSNorm`、`RoPE`、`clamp`、`float8_copy`、`store_kv_cache`）共 `9,504` 次启动全部消失，收敛为唯一的 `_fused_qkv_norm_rope_store_kernel`（`1,188` 次，减少 **8×**），总耗时从 `145.39 ms` 压缩至 `60.41 ms`（**2.41×**），Decode 中位延迟从 `~16.96 µs/层` 压至 **`2.46 µs/层`（6.9×）**；
2. **为什么前置链提速 6.9×，端到端只再多涨 `+1.12%–+1.66%`？**
   用 Amdahl 定律算一笔透明账：整个 Profile 周期 GPU 总时间约 `3,760 ms`，其中 BF16 GEMM 占了 **~83%**，前置链路原本只占 `145.39 / 3760 ≈ 3.87%`。V3 省下了 `84.98 ms`，占总 GPU 时间的 **`2.26%`**，这就是该优化的理论天花板！我们在端到端 4 组消融中测得的 **`+1.12% ~ +1.66%`** 与 Amdahl 预测完全吻合，并且一举抹平了阶段 1 在 `bs=1` 下的 `-0.37%` 负优化，反超 BF16 `+1.13%`。

> 做性能优化最忌讳“把局部算子提速包装成端到端神话”，用 `nsys` + Amdahl 定律把每一毫秒的去向讲透，反而最能体现系统的工程判断力。

---

## 5. 阶段 3：系统级端到端评估——吞吐、延迟、8B 容量破墙与严格精度评测

### 5.1 `Qwen3-4B` 四组消融与在线延迟（TTFT / TPOT）

为了清晰拆解“框架层 FP8 压缩”与“Triton V3 融合算子”各自的独立贡献，我们在 `Qwen3-4B` 上完成了完整的 4 组消融（`memory_ratio=0.85, cuda_graph_max_bs=64`，每组 3 次重复）：

![Qwen3-4B Offline Ablation and Online TPOT Latency](./assets/chart3_qwen4b_4way_ablation.svg)

#### （1）离线吞吐 4 组消融（`output tokens/s`）

| 负载 | BF16 | BF16 + V3 | FP8 Unfused | **FP8 + V3** | V3 vs FP8 | **FP8+V3 vs BF16** |
|---|---:|---:|---:|---:|---:|---:|
| `bs=1, in=1024, out=256` | `29.42 ± 0.05` | — | `29.31 ± 0.03` (`-0.37%`) | **`29.75 ± 0.04`** | `+1.50%` | **`+1.13%`** |
| `bs=8, in=1024, out=256` | `182.58 ± 0.65` | — | `189.64 ± 0.35` (`+3.87%`) | **`192.79 ± 0.75`** | `+1.66%` | **`+5.59%`** |
| `bs=32, in=1024, out=256` | `405.24 ± 1.27` | `411.71 ± 0.93` (`+1.60%`) | `460.06 ± 0.57` (`+13.53%`) | **`465.21 ± 1.62`** | `+1.12%` | **`+14.80%`** |
| `bs=8, in=4096, out=256` | `107.11 ± 0.48` | `108.22 ± 0.34` (`+1.04%`) | `119.97 ± 0.44` (`+12.01%`) | **`121.78 ± 0.65`** | `+1.51%` | **`+13.69%`** |
| `bs=64, in=1536, out=256` *(越过 BF16 KV 池)* | `324.80 ± 0.03` | — | **`475.28 ± 1.61`** | — | — | **`+46.33%`** *(FP8 vs BF16)* |

可以看到：
- **BF16+V3 单独成立**：即使不开 FP8，仅打开 `--kv-fusion-mode v3`，BF16 在 `bs=32` 和 `in=4096` 上也稳定获得 `+1.04%–+1.60%` 的免费加速；
- **收益随 KV 访存占比单调扩大**：`bs=1` 时权重读取（8 GB/step）远大于 KV 读取（`bs=1, in=1024` 仅 72 MB），FP8 收益有限；当并发升至 `bs=32` 或上下文拉长至 `in=4096` 时，KV 读取量上升到数 GB 级，FP8+V3 的纯执行收益迅速攀升至 **`+13.7% ~ +14.8%`**。

#### （2）控制变量：同 KV Token 预算口径（`--num-pages 70000`）

为避免评审者质疑“吞吐变快是不是仅仅因为 KV 池大了？”，我们刻意固定 `--num-pages 70000` 做**同容量预算对比**（BF16 占 `9.61 GiB` KV 显存，FP8+V3 仅占 **`4.81 GiB`**）：

| 负载（均固定 `70,000` KV slots） | BF16 (`9.61 GiB` KV) | FP8 + V3 (`4.81 GiB` KV) | **纯执行效率提升** |
|---|---:|---:|---:|
| `bs=32, in=1024, out=256` | `410.17 ± 1.39 tok/s` | **`467.34 ± 2.29 tok/s`** | **`+13.94%`** |
| `bs=8, in=4096, out=256` | `107.97 ± 0.21 tok/s` | **`122.31 ± 0.43 tok/s`** | **`+13.28%`** |

显存省一半的同时，纯执行吞吐依然实打实快了 **13.3%–13.9%**。

#### （3）在线服务延迟：TTFT / TPOT（P50 & P99）

通过真实 HTTP OpenAI 兼容服务端并发压测（`in=1024, out=256`，3 次重复均值）：

| 并发 | BF16 TTFT P50 | FP8+V3 TTFT P50 | BF16 TPOT P50 / P99 | **FP8+V3 TPOT P50 / P99** | **TPOT P50 / P99 降幅** | 在线吞吐 |
|---:|---:|---:|---:|---:|---:|---:|
| `bs=1` | `182.2 ms` | `180.6 ms` | `33.46 / 33.46 ms` | **`33.05 / 33.05 ms`** | `-1.22%` / `-1.22%` | `29.35 → 29.72 tok/s` (`+1.24%`) |
| `bs=8` | `927.5 ms` | **`794.1 ms`** | `40.52 / 42.81 ms` | **`38.42 / 39.97 ms`** | `-5.19%` / `-6.64%` | `181.43 → 192.94 tok/s` (`+6.34%`) |
| **`bs=32`** | `3463.6 ms` | **`3291.4 ms`** | `65.57 / 77.63 ms` | **`55.83 / 67.32 ms`** | **`-14.85%` / `-13.29%`** | `403.95 → 465.36 tok/s` (**`+15.20%`**) |

在 32 并发在线服务下，用户体感最敏感的逐 token 生成延迟 **TPOT P50 降低 14.85%（`65.57 → 55.83 ms`），P99 尾延迟同步降低 13.29%（`77.63 → 67.32 ms`）**。

---

### 5.2 高光时刻：`Qwen3-8B` 单卡 L4 打破 24 GB 容量墙

回到开篇的显存账本：在单张 L4（24 GB，`memory_ratio=0.88`, `cuda_graph_max_bs=32`）上部署 `Qwen3-8B`，BF16 与 FP8+V3 展示出了截然不同的并发天花板：

![Qwen3-8B Capacity and Throughput Showcase on Single NVIDIA L4](./assets/chart4_qwen8b_capacity_throughput.svg)

- **KV 池容量**：BF16 **`24,001 tokens`**（`3.30 GiB`）→ FP8 E4M3FN **`48,003 tokens`**（`3.30 GiB`），精准 **2.000×**。

| 负载 | 所需总 KV Tokens | BF16 (`tok/s`) | **FP8 + V3 (`tok/s`)** | **吞吐提升** | 所处瓶颈区间 |
|---|---:|---:|---:|---:|---|
| `bs=8, in=1024, out=256` | `10,240` | `104.67 ± 0.13` | **`107.69 ± 0.18`** | `+2.88%` | 两者均放得下（纯带宽与融合收益） |
| **`bs=32, in=1024, out=256`** | `40,960` | `169.47 ± 0.04` | **`275.37 ± 1.51`** | **`+62.49%`** | 超出 BF16 24k 池引发排队；FP8 48k 池一次装满 |
| **`bs=16, in=2048, out=256`** | `36,864` | `88.35 ± 0.12` | **`145.96 ± 0.78`** | **`+65.21%`** | 超出 BF16 24k 池引发排队；FP8 48k 池一次装满 |

当负载落在 `24k ~ 48k tokens` 这个黄金甜蜜区间时，BF16 被迫把并发拆成两波串行跑，计算单元和显存带宽大量空转；而 FP8+V3 直接一举装满，**高并发吞吐暴涨 `+62.49%`，长上下文吞吐暴涨 `+65.21%`**！

---

### 5.3 严格精度与确定性评测：绝不拿“随便聊两句”糊弄

很多量化博客只贴两段生成文本就宣称“无损”，这在生产上是极不负责的。我们在 [`experiments/eval_accuracy.py`](../experiments/eval_accuracy.py) 中直接驱动 `mini-sglang` 真实推理引擎（独立子进程隔离 CUDA 上下文），对全部 4 组配置执行了三层递增严格度的验证：

1. **逐 Step Logits 与 CUDA Graph 确定性**（[`results/phase2_fused/e2e_verify_v3.json`](../results/phase2_fused/e2e_verify_v3.json)）：
   - `FP8 V3 eager vs CUDA Graph`：4 步 decode logits **`max_abs_err = 0.00000`**，`top1_match = 4/4`；
   - `BF16 vs FP8 V3`：decode 3 步 logits 余弦相似度 `0.9981–0.9989`，`top1_match = 4/4`；
   - `BF16 Unfused vs BF16 V3`：余弦相似度 `0.9997–0.9999`，验证 Triton 融合算子本身数学实现与 FlashInfer 高度一致。
2. **WikiText-2 分块困惑度（Chunked PPL）**：
   - 评测集：`wikitext-2-raw-v1` test split，64 个窗口 × 1024 tokens，**共评测 65,472 tokens**；
   - **关键设计**：采用 `chunk_size = 256` 分块预填充（`cached_len = 0, 256, 512, 768`），强制每一块都从 Paged FP8 KV Cache 中读回历史多块 KV 做跨块 Attention，避免“单次 prefill 掩盖 KV 读回误差”。
3. **GSM8K 200 题多步数学推理（Greedy Decoding）**：
   - 数学推理对长链 CoT 中的单 token 偏差极其敏感（一步算错全题归零），是检验量化精度的试金石。

| 配置 | KV Cache 容量 (`Qwen3-4B`) | WikiText-2 分块 PPL (65,472 tok) | Avg NLL | GSM8K 准确率 (200 题) | 相比 BF16 |
|---|---:|---:|---:|---:|---:|
| `bf16_unfused` | `74,174` | `15.3912` | `2.7338` | `185 / 200 (92.50%)` | baseline |
| `bf16_v3` | `74,174` | `15.3906` | `2.7338` | `187 / 200 (93.50%)` | `+1.00%` |
| `fp8_unfused` | `148,348` | `15.1849` | `2.7203` | `186 / 200 (93.00%)` | `+0.50%` |
| **`fp8_v3`** | **`148,348`** | **`15.2113`** | **`2.7220`** | **`184 / 200 (92.00%)`** | **PPL 无退化 / GSM8K `-0.50%`** |

结果令人放心：在默认 `scale = 1.0` 下，受益于 Qwen3 的 **QK-Norm** 将 Q/K 激活值幅度规范在了非常利于 FP8 E4M3FN 表示的区间内，**WikiText-2 分块 PPL 不仅没有退化反而略有波动下降（`15.39 → 15.21`），GSM8K 200 题准确率 `92.50% → 92.00%`（仅差 1 题，处于统计噪声区间内）**。

---

## 6. 工程复盘、边界与下一步方向

### 6.1 三条核心工程心得
1. **先立门槛，再动大手术**：阶段 0 的 5 项 FlashInfer 独立兼容验证只花了不到半天，却彻底规避了后续整合 CUDA Graph 和混合精度时的盲人摸象。
2. **Profile 驱动而非直觉驱动**：阶段 1 完成后，`nsys` 一眼指出 `bs=1` 微降的元凶是 4 个新增的 PyTorch 小 kernel；阶段 2 完成后，`nsys` + Amdahl 定律又解释了为何 6.9× 的局部加速对应 ~1.5% 的端到端增量——每一步都闭环可解释。
3. **双口径评估才站得住脚**：同显存占比口径（展示 8B 容量破墙 `+62.5% / +65.2%`）+ 同 KV token 预算口径（剥离容量因素，证明纯执行效率 `+13.3%–+13.9%`），再配严格 PPL + GSM8K，经得起任何技术评审和面试深挖。

### 6.2 当前边界与后续展望
- **当前支持范围**：单卡 `FlashInferBackend`（`--attn fi`, `page_size=1`, BF16/FP16 Query + FP8 E4M3FN KV），支持静态 per-tensor / per-layer `k_scale` & `v_scale`（`MHAKVCache` 内部已按层 tuple 存储，预留离线校准接口）。
- **下一步最有潜力的方向**：
  1. **打破 83% GEMM 瓶颈**：在 L4（`sm_89`）上，KV 压缩之后剩下的绝对大头是占 GPU 时间 ~83% 的 BF16 Linear GEMM。结合 **W8A8 FP8 GEMM** 或 **W4A16 权重量化**，才能把单卡 L4 的吞吐再推上一个台阶；
  2. **离线校准与 Per-Head Scale**：对于不带 QK-Norm、存在明显离群通道（outlier channels）的模型（如早期 Llama/Mistral 变体），配合校准集生成 per-layer / per-head static scale 可进一步守住精度底线；
  3. **多卡 TP 与 `page_size > 1` 扩展**：目前 `MHAKVCache` 与 Triton kernel 已考虑 TP 切分后的 `local_kv_heads`，后续可在多卡环境补齐分布式验证。

---

## 7. 复现指南与产物索引

### 快速启动命令

```bash
# 1. 在线服务（FP8 E4M3FN KV Cache + Triton V3 融合算子）
python -m minisgl \
  --model Qwen/Qwen3-4B \
  --attn fi \
  --kv-cache-dtype fp8_e4m3 \
  --kv-fusion-mode v3

# 2. 单元测试（阶段 0 兼容 / 阶段 1 框架 / 阶段 2 融合算子）
python tests/test_fi_fp8_compat.py
python tests/test_fp8_kv_cache.py --unit-only
python tests/test_fused_kv_cache.py

# 3. 算子微基准与精度评测
python experiments/bench_fused_kv_cache.py --out results/phase2_fused/microbench.json
python experiments/eval_accuracy.py --model Qwen/Qwen3-4B --tasks ppl gsm8k --out results/phase3_eval/accuracy_4b.json

# 4. 一键汇总全部实验数据并重新生成 CSV / JSON / SVG 图表
python3 experiments/summarize_results.py
```

### 核心代码与实验产物导航

| 类别 | 路径 | 说明 |
|---|---|---|
| **Triton 融合算子** | [`python/minisgl/kernel/triton/fused_kv_cache.py`](../python/minisgl/kernel/triton/fused_kv_cache.py) | V1 / V2 / V3 Triton kernels（支持 FP8 & BF16、有无 QK-Norm） |
| **KV Cache Pool** | [`python/minisgl/kvcache/mha_pool.py`](../python/minisgl/kvcache/mha_pool.py) | FP8 E4M3FN Buffer、dummy page 清零、按层 scale 与融合入口 |
| **FlashInfer 后端** | [`python/minisgl/attention/fi.py`](../python/minisgl/attention/fi.py) | Q/KV dtype 解耦、scale 透传与 CUDA Graph 适配 |
| **Attention 层** | [`python/minisgl/layers/attention.py`](../python/minisgl/layers/attention.py) | `unfused / v1 / v2 / v3` 融合模式调度 |
| **技术手册** | [`docs/fp8_kv_cache.md`](./fp8_kv_cache.md) | 精简版设计文档、CLI 用法与指标速查 |
| **实验产物总索引** | [`results/README.md`](../results/README.md) | 全阶段原始产物、汇总 CSV/JSON (`results/summary/`) 与矢量图表导航 |
