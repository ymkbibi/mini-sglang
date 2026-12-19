# 实验产物总索引（Phase 0 – Phase 3）

本目录保存 `mini-sglang` FP8 E4M3FN KV Cache + Triton 融合算子项目在 **1 × NVIDIA L4（`sm_89`，24 GB GDDR6，~300 GB/s）** 上的全部实测原始产物与汇总表。

> 所有汇总 JSON、CSV 与矢量图表均由 [`experiments/summarize_results.py`](../experiments/summarize_results.py) 从原始产物自动聚合生成，确保零手工抄写误差。

---

## 1. 目录结构总览

```text
mini-sglang/results/
├── README.md                                  # 本文件：实验产物总索引
├── summary/                                   # 自动化聚合后的汇总表与图表（推荐先看）
│   ├── all_metrics.json                       # 全阶段结构化总表（机器可读）
│   ├── microbench_full_chain.csv              # 阶段 2：Triton V1/V2/V3 微基准与带宽利用率
│   ├── nsys_kernel_comparison.csv             # 阶段 0/1/2：nsys kernel 耗时与启动次数对比
│   ├── offline_4b_ablation.csv                # 阶段 0/1/2：Qwen3-4B 4 组离线吞吐消融
│   ├── same_budget_4b.csv                     # 阶段 3：Qwen3-4B 同 KV token 预算（70k pages）对比
│   ├── online_4b_latency.csv                  # 阶段 0/3：Qwen3-4B 在线 TTFT/TPOT (P50 & P99)
│   ├── qwen8b_showcase.csv                    # 阶段 3：Qwen3-8B 单卡 L4 容量与高并发/长上下文展示
│   ├── accuracy_4b.csv                        # 阶段 3：WikiText-2 分块 PPL + GSM8K 200 题精度
│   └── charts/                                # 4 张矢量 SVG 对比图表（同步副本位于 docs/assets/）
│       ├── chart1_microbench_latency_bw.svg
│       ├── chart2_nsys_kernel_breakdown.svg
│       ├── chart3_qwen4b_4way_ablation.svg
│       └── chart4_qwen8b_capacity_throughput.svg
├── phase0-compat/                             # 阶段 0：环境指纹 & FlashInfer FP8 5/5 兼容性门槛
├── phase0_bf16_4b/                            # 阶段 0：Qwen3-4B BF16 离线/在线基线 + nsys
├── phase1_fp8_4b/                             # 阶段 1：Qwen3-4B FP8 框架接入验证、吞吐与 nsys
├── phase2_fused/                              # 阶段 2：Triton V1/V2/V3 微基准、端到端验证、消融与 nsys
└── phase3_eval/                               # 阶段 3：精度评测、同预算对比、在线延迟与 Qwen3-8B 展示
```

> **关于上级目录 `../transfer/`**：保存 WSL2 ↔ Colab 同步期间的源码归档（`mini-sglang-*.tar.gz`、`SOURCE_COMMIT`、`source.sha256`）及阶段 1/2/3 结果回传压缩包（`phase1_fp8_4b.tar.gz`、`phase2_fused.tar.gz`、`phase3_eval.tar.gz`）。这些压缩包的全部内容均已解压归档至本目录对应子文件夹中，`transfer/` 仅作历史传输备份。

---

## 2. 分阶段产物清单

### 阶段 0：环境指纹、兼容性门槛与 BF16 基线
| 路径 | 内容 | 核心结论 |
|---|---|---|
| `phase0-compat/env_fingerprint.txt` | L4 驱动 `580.82.07`、CUDA `13.0` (`nvcc 13.0.88`)、Nsight Systems `2025.3.1` | 环境版本锁定 |
| `phase0-compat/fi_fp8_compat.json` | FlashInfer 0.7.7 5 项独立兼容测试 | 5/5 全通，CUDA Graph 重放 `max_abs_err = 0.0` |
| `phase0_bf16_4b/off_bs*_in*_out256/` | `Qwen3-4B` BF16 离线基线（`bs=1/8/32, in=1024`; `bs=8, in=4096`，3 次重复） | `29.42 / 182.58 / 405.24 / 107.11 tok/s` |
| `phase0_bf16_4b/on_bs*_in1024_out256/` | `Qwen3-4B` BF16 在线基线（`bs=1/8/32`，含 P50/P90/P99） | `bs=32` TPOT P50 `65.57 ms` / P99 `77.63 ms` |
| `phase0_bf16_4b/profile/decode_bf16_bs16_nodes.nsys-rep` & `nsys_kern_sum_nodes.txt` | `nsys --cuda-graph-trace=node` (`bs=16, in=1024, dec=32`) | Decode Attention `282.46 µs/层`（有效带宽 ~237.5 GB/s = 79% L4 峰值） |

### 阶段 1：框架层 FP8 E4M3FN KV Cache（PyTorch Cast v1）
| 路径 | 内容 | 核心结论 |
|---|---|---|
| `phase1_fp8_4b/stage1_verify_4b.json` | KV 容量翻倍 + 4 步 logits 一致性 + Eager/Graph 对比 | KV 容量 `73,975 → 147,950`（**2.000×**）；Eager vs Graph `max_err = 0.0` |
| `phase1_fp8_4b/off_bs*_in*_out256/` | `Qwen3-4B` FP8 Unfused 离线吞吐（含 `bs=64, in=1536` 越界对比） | `bs=32` `+13.53%`；`bs=64` `+46.33%`；`bs=1` `-0.37%`（暴露小 kernel 开销） |
| `phase1_fp8_4b/profile/decode_fp8_bs16_nodes.nsys-rep` & `nsys_kern_sum_nodes.txt` | `nsys` 逐节点分析 | Decode Attention 降至 `166.78 µs/层`（**1.69×**）；前置链膨胀为 8 kernels/层（9,504 次，`145.39 ms`） |

### 阶段 2：Triton 分步融合算子（V1 / V2 / V3）
| 路径 | 内容 | 核心结论 |
|---|---|---|
| `phase2_fused/microbench.json` | FP8 & BF16 全链路及纯 Store 微基准（`N = 1..8192`） | V3 全面占优：FP8 Decode 加速 **3.13×–3.56×**；`N=8192` 达 **`205.68 GB/s`**（L4 峰值 **68.6%**） |
| `phase2_fused/e2e_verify_v3.json` | 4 步 logits 交叉对比（BF16/FP8 × Unfused/V3 × Eager/Graph） | FP8 V3 Eager vs Graph `max_err = 0.0`；`top1_match` 4/4 全一致 |
| `phase2_fused/fp8_v3_bs*` & `bf16_v3_bs*` | `Qwen3-4B` 4 组完整离线消融 | V3 稳定提速 `+1.12%–+1.66%`（`FP8+V3` vs BF16 `bs=32` 达 **`+14.80%`**） |
| `phase2_fused/profile/decode_fp8_v3_bs16_nodes.nsys-rep` & `nsys_kern_sum_nodes.txt` | `nsys` 验证融合收敛效果 | 5 类 9,504 次 → 单 kernel 1,188 次（`145.39 → 60.41 ms`，Decode 中位 `16.96 → 2.46 µs/层` = **6.9×**） |

### 阶段 3：系统评估、精度评测与 Qwen3-8B 展示
| 路径 | 内容 | 核心结论 |
|---|---|---|
| `phase3_eval/accuracy_4b.json` | 4 组配置 WikiText-2 分块 PPL（65,472 tok）+ GSM8K 200 题（含逐题明细） | PPL `15.3912 → 15.2113`（无退化）；GSM8K `92.50% → 92.00%`（-0.50%） |
| `phase3_eval/same_tok_*` | `Qwen3-4B` 同 KV token 预算（`--num-pages 70000`）对比 | KV 显存减半（`9.61 → 4.81 GiB`），纯执行吞吐 **`+13.28% ~ +13.94%`** |
| `phase3_eval/on_fp8v3_bs*` & `online_fp8_v3_server.log` | `Qwen3-4B` 在线服务 TTFT / TPOT（`bs=1/8/32`） | `bs=32` TPOT P50 **`-14.85%`**、P99 **`-13.29%`**，在线吞吐 **`+15.20%`** |
| `phase3_eval/qwen8b_*` | `Qwen3-8B` 单卡 L4 展示（`memory_ratio=0.88`，2 次重复） | KV 池 **`24,001 → 48,003`**（**2.000×**）；`bs=32/in=1024` **`+62.49%`**、`bs=16/in=2048` **`+65.21%`** |

---

## 3. 重新生成汇总与图表

若后续补充了新的实验数据，只需执行：

```bash
python3 experiments/summarize_results.py
```

即可自动重新生成 `results/summary/` 下的全部 CSV / JSON / SVG，并同步图表至 `docs/assets/`。

---

## 4. 关联文档

- **完整技术博客**：[`docs/blog_fp8_kv_cache_triton_fusion.md`](../docs/blog_fp8_kv_cache_triton_fusion.md)
- **项目技术手册**：[`docs/fp8_kv_cache.md`](../docs/fp8_kv_cache.md)
- **仓库首页说明**：[`README.md`](../README.md)
