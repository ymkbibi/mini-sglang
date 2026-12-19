# FP8 E4M3FN KV Cache & Fused Triton QK-Norm / RoPE / Quant / Paged-Store

> Target Hardware: 1 × NVIDIA L4 (Ada Lovelace `sm_89`, 24 GB GDDR6, ~300 GB/s peak bandwidth, native FP8 E4M3FN support)
>
> Branch: `feat/fp8-kv-cache`

---

## 1. Motivation

On memory-bandwidth-constrained GPUs such as NVIDIA L4 (~300 GB/s, roughly 1/10 of H100) with 24 GB VRAM:

1. **KV Cache Bandwidth & Capacity Bottleneck**: Decode attention is heavily memory-bound, and VRAM limits maximum concurrent sequences. Compressing KV cache storage from BF16 (2 B/elem) to FP8 E4M3FN (1 B/elem) halves KV memory traffic and doubles KV token capacity.
2. **Pre-Attention Kernel Fragmentation**: A naive PyTorch FP8 write path (`clamp` + `.to(float8_e4m3fn)` + `store_kv_cache`) adds 4 extra small CUDA kernels per layer on top of `q_norm`, `k_norm`, and `RoPE` (8 kernels/layer total), repeatedly reading/writing `Q/K/V` to HBM. Fusing `QK-Norm + RoPE + FP8 Quant + Paged KV Store` into a single Triton kernel eliminates intermediate HBM round-trips and 7 kernel launches per layer.

---

## 2. Design Overview

### 2.1 Stage 1: Framework-Level FP8 E4M3FN KV Cache
- **Decoupled Query & KV dtypes**:
  - Added `--kv-cache-dtype {auto, fp8_e4m3}` and static per-tensor dequantization scales `--kv-cache-k-scale` / `--kv-cache-v-scale` (default `1.0`, convention $x \approx s \cdot x_{\text{fp8}}$) in `server/args.py` and `engine/config.py`.
  - Stored model/query dtype on `Context.dtype` and split `FIMetadata` into explicit `q_dtype` and `kv_dtype`.
- **KV Pool & Capacity Doubling**:
  - `Engine._determine_num_pages` computes `cache_per_page` using `self.kv_cache_dtype.itemsize`, converting saved VRAM directly into 2× KV token slots.
  - `MHAKVCache` allocates `torch.float8_e4m3fn` buffers, zeros the dummy (last) page via `uint8` view (preventing uninitialized `0x7F`/`0xFF` FP8 NaN bytes during CUDA Graph capture), and clamps values to `[-448.0, 448.0]` prior to cast to avoid E4M3FN overflow-to-NaN.
- **FlashInfer & CUDA Graph Integration**:
  - `FlashInferBackend` passes `q_data_type=metadata.q_dtype` (BF16) and `kv_data_type=metadata.kv_dtype` (FP8 E4M3FN) to prefill, decode, and `CUDAGraphBatchDecodeWithPagedKVCacheWrapper` `plan()` calls, and forwards per-layer `k_scale` / `v_scale` to `wrapper.run()`.

### 2.2 Stage 2: Stepped Triton Fusion (`unfused` / `v1` / `v2` / `v3`)
Implemented in [`python/minisgl/kernel/triton/fused_kv_cache.py`](../python/minisgl/kernel/triton/fused_kv_cache.py), supporting **both FP8 E4M3FN and BF16** KV cache modes as well as models with or without QK-Norm:

| Mode | Scope | Kernels / Layer (FP8) |
|---|---|---:|
| `unfused` | FlashInfer Q/K-Norm + RoPE + PyTorch clamp/cast + `store_cache` | 8 |
| `v1` | Triton `fused_quant_store_kv_triton` (quant + paged store) | 4 |
| `v2` | Triton Q-Norm+RoPE + Triton K-Norm+K-RoPE+K/V quant & store | 2 |
| `v3` | Single Triton `fused_qkv_norm_rope_store_triton` (full QKV fusion) | **1** |

- **Warp-per-Head 2D Grid** (`grid = (num_tokens, num_qo_heads + 2 * num_kv_heads)`, `num_warps = 1` for `head_dim <= 128`):
  - Pure warp-shuffle RMSNorm reduction (zero shared memory, zero `__syncthreads()`).
  - Separate CTAs handle Q, K, and V heads with zero warp divergence and low register pressure; saturates 48/58 L4 SMs even at `num_tokens = 1`.
  - Reads non-contiguous packed `qkv.split(...)` views directly via explicit strides; updates Q in-place (BF16) and scatters K/V directly to `k_cache[out_loc]` / `v_cache[out_loc]`.
  - Fully CUDA Graph capture/replay safe (zero dynamic allocations, zero CPU-GPU sync).

---

## 3. Usage

```bash
# Online serving with FP8 E4M3FN KV cache + Triton V3 fusion
python -m minisgl \
  --model Qwen/Qwen3-4B \
  --attn fi \
  --kv-cache-dtype fp8_e4m3 \
  --kv-fusion-mode v3

# Environment variable override (CLI flag takes precedence)
MINISGL_KV_FUSION_MODE=v3 python -m minisgl --model Qwen/Qwen3-4B --kv-cache-dtype fp8_e4m3
```

```python
# Offline Python API
from minisgl.llm import LLM

llm = LLM(
    "Qwen/Qwen3-4B",
    attention_backend="fi",
    page_size=1,
    kv_cache_dtype="fp8_e4m3",
    kv_fusion_mode="v3",
)
```

---

## 4. Measured Results on NVIDIA L4 (`sm_89`)

### 4.1 KV Cache Capacity (`Qwen3-4B`, `memory_ratio=0.85`)
- **BF16**: `73,975 tokens` (`10.16 GiB`)
- **FP8 E4M3FN**: **`147,950 tokens`** (`10.16 GiB`) — exact **2.000×** capacity.

### 4.2 Microbenchmark: Pre-Attention Chain (`num_qo_heads=32, num_kv_heads=8, head_dim=128`)

| Mode | `N` | Unfused (µs) | V1 (µs) | V2 (µs) | V3 (µs) | V3 Speedup | V3 Effective BW | % L4 Peak (300 GB/s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FP8 | 1 | 19.49 | 13.23 | 8.58 | **5.47** | **3.56×** | 4.31 GB/s | 1.4% |
| FP8 | 16 | 25.70 | 16.39 | 11.45 | **7.32** | **3.51×** | 50.47 GB/s | 16.8% |
| FP8 | 64 | 33.50 | 25.00 | 16.87 | **10.69** | **3.13×** | 137.99 GB/s | 46.0% |
| FP8 | 256 | 61.41 | 51.91 | 41.03 | **39.41** | **1.56×** | 149.74 GB/s | 49.9% |
| FP8 | 1024 | 163.43 | 146.34 | 140.94 | **138.34** | **1.18×** | 170.61 GB/s | 56.9% |
| FP8 | 4096 | 660.90 | 607.64 | 477.63 | **479.37** | **1.38×** | 196.94 GB/s | 65.6% |
| FP8 | 8192 | 1833.02 | 1657.93 | 917.88 | **918.00** | **2.00×** | **205.68 GB/s** | **68.6%** |
| BF16 | 1 | 13.06 | 13.26 | 9.15 | **5.26** | **2.48×** | 4.87 GB/s | 1.6% |
| BF16 | 16 | 16.39 | 16.86 | 11.52 | **7.31** | **2.24×** | 55.01 GB/s | 18.3% |
| BF16 | 8192 | 1749.05 | 1736.70 | 984.66 | **984.54** | **1.78×** | **208.82 GB/s** | **69.6%** |

### 4.3 `Qwen3-4B` Offline 4-Way Ablation (`memory_ratio=0.85, cuda_graph_max_bs=64`, 3 repeats)

| Workload | BF16 (`tok/s`) | BF16 + V3 (`tok/s`) | FP8 Unfused (`tok/s`) | FP8 + V3 (`tok/s`) | V3 vs FP8 | FP8+V3 vs BF16 |
|---|---:|---:|---:|---:|---:|---:|
| `bs=1, in=1024, out=256` | `29.42 ± 0.05` | — | `29.31 ± 0.03` | **`29.75 ± 0.04`** | `+1.50%` | `+1.13%` |
| `bs=8, in=1024, out=256` | `182.58 ± 0.65` | — | `189.64 ± 0.35` | **`192.79 ± 0.75`** | `+1.66%` | `+5.59%` |
| `bs=32, in=1024, out=256` | `405.24 ± 1.27` | `411.71 ± 0.93` (`+1.60%`) | `460.06 ± 0.57` | **`465.21 ± 1.62`** | `+1.12%` | **`+14.80%`** |
| `bs=8, in=4096, out=256` | `107.11 ± 0.48` | `108.22 ± 0.34` (`+1.04%`) | `119.97 ± 0.44` | **`121.78 ± 0.65`** | `+1.51%` | **`+13.69%`** |
| `bs=64, in=1536, out=256` (KV capacity bound) | `324.80` | — | **`475.28`** | — | — | **`+46.3%`** (FP8 vs BF16) |

### 4.4 `Qwen3-4B` Fixed KV Token Budget (`--num-pages 70000`, Isolating Execution Efficiency)

| Workload | BF16 (`9.61 GiB` KV) | FP8 + V3 (`4.81 GiB` KV) | Pure Execution Speedup |
|---|---:|---:|---:|
| `bs=32, in=1024, out=256` | `410.17 tok/s` | **`467.34 tok/s`** | **`+13.94%`** |
| `bs=8, in=4096, out=256` | `107.97 tok/s` | **`122.31 tok/s`** | **`+13.28%`** |

### 4.5 `Qwen3-4B` Online Serving TTFT / TPOT (`memory_ratio=0.85, in=1024, out=256`, 3 repeats)

| Concurrency | BF16 TTFT P50 | FP8+V3 TTFT P50 | BF16 TPOT P50 | FP8+V3 TPOT P50 | TPOT Delta | Online Throughput |
|---|---:|---:|---:|---:|---:|---:|
| `bs=1` | `182.2 ms` | `180.6 ms` | `33.46 ms` | **`33.05 ms`** | `-1.2%` | `29.35 → 29.72 tok/s` (`+1.2%`) |
| `bs=8` | `927.5 ms` | `794.1 ms` | `40.52 ms` | **`38.42 ms`** | `-5.2%` | `181.43 → 192.94 tok/s` (`+6.3%`) |
| `bs=32` | `3463.6 ms` | `3291.4 ms` | `65.57 ms` | **`55.83 ms`** | **`-14.9%`** | `403.95 → 465.36 tok/s` (**`+15.2%`**) |

### 4.6 `Qwen3-8B` Showcase on Single L4 (24 GB, `memory_ratio=0.88, cuda_graph_max_bs=32`, 2 repeats)
- **KV Pool Capacity**: BF16 **`24,001 tokens`** (`3.30 GiB`) → FP8 E4M3FN **`48,003 tokens`** (`3.30 GiB`) — exact **2.000×**.

| Workload | Required KV Tokens | BF16 (`tok/s`) | FP8 + V3 (`tok/s`) | Speedup | Bottleneck Regime |
|---|---:|---:|---:|---:|---|
| `bs=8, in=1024, out=256` | 10,240 | `104.67` | **`107.69`** | `+2.88%` | Fits in both (execution efficiency) |
| `bs=32, in=1024, out=256` | 40,960 | `169.47` | **`275.37`** | **`+62.49%`** | Exceeds BF16 24k pool; fits in FP8 48k pool |
| `bs=16, in=2048, out=256` | 36,864 | `88.35` | **`145.96`** | **`+65.21%`** | Exceeds BF16 24k pool; fits in FP8 48k pool |

### 4.7 Accuracy Evaluation (`Qwen3-4B`, WikiText-2 65,472 tokens chunked-256 PPL + GSM8K 200 questions)

| Config | WikiText-2 PPL | GSM8K Accuracy (200 Qs) | Delta vs BF16 |
|---|---:|---:|---:|
| `bf16_unfused` | `15.3912` | `185/200 (92.50%)` | baseline |
| `bf16_v3` | `15.3906` | `187/200 (93.50%)` | `+1.00%` |
| `fp8_unfused` | `15.1849` | `186/200 (93.00%)` | `+0.50%` |
| **`fp8_v3`** | **`15.2113`** | **`184/200 (92.00%)`** | **`-0.50%`** (PPL no degradation) |

### 4.8 `nsys --cuda-graph-trace=node` Breakdown (`bs=16, in=1024, dec=32`)
- **Decode Attention (1,116 calls)**: `282.5 µs/layer` (BF16) → **`166.8 µs/layer`** (FP8) (**1.69× speedup**, -41.0% latency).
- **Pre-Attention Fused Chain**:
  - FP8 Unfused: **9,504 kernel launches** across 5 kernel families (`QKRMSNorm`, `RoPE`, `clamp`, `float8_copy`, `store_kv_cache`), total **`145.39 ms`** (3.9% of total GPU time; decode median `~17.0 µs/layer`).
  - FP8 + V3: **1,188 kernel launches** of `_fused_qkv_norm_rope_store_kernel` (8× fewer launches), total **`60.41 ms`** (1.6% of total GPU time; **2.41× faster total**, decode median **`2.46 µs/layer` = 6.9× faster**).
- **Amdahl Consistency**: Saving `85.0 ms` out of `~3,760 ms` (~2.26%) matches the measured `+1.12%–+1.66%` end-to-end throughput gain, because BF16 GEMMs (~83% of GPU time) dominate total runtime.

---

## 5. Current Scope & Limitations
- FP8 KV cache currently targets single-GPU `FlashInferBackend` (`--attn fi`, `page_size=1`, BF16/FP16 query, FP8 E4M3FN KV). `fa` and `trtllm` backends raise an explicit error if combined with `fp8_e4m3`.
- Static per-tensor / per-layer dequantization scales (`k_scale`, `v_scale`) are supported; offline calibration tooling and per-head dynamic scales are left for future work.
- All performance measurements are scoped to single-GPU NVIDIA L4 (`sm_89`) with `Qwen3-4B` and `Qwen3-8B`.
