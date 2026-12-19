"""Stage 2 Microbenchmark: Unfused vs Triton Fused (V1 / V2 / V3) on L4 (300 GB/s peak).

Measures latency (us), effective memory bandwidth (GB/s and % of L4 300 GB/s peak),
and speedup over unfused across num_tokens in [1, 16, 64, 256, 1024, 4096, 8192]
for both FP8 E4M3FN and BF16 KV cache modes (Qwen3-4B/8B head geometry by default).

Usage:
  python experiments/bench_fused_kv_cache.py --out /content/runs/phase2_fused/microbench.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import torch
import triton.testing

L4_PEAK_BW_GBPS = 300.0
DEFAULT_TOKEN_SIZES = [1, 16, 64, 256, 1024, 4096, 8192]


def _algo_bytes_full_chain(
    num_tokens: int,
    num_qo_heads: int,
    num_kv_heads: int,
    head_dim: int,
    kv_elem_bytes: int,
) -> int:
    """Algorithmic minimum HBM bytes for the full QK-Norm + RoPE + Quant/Store chain:
    Read Q/K/V (BF16) + Write Q (BF16) + Write K/V cache (kv_elem_bytes) +
    Read positions/out_loc (int32) + Read cos_sin (fp32) + Read Q/K norm weights (BF16).
    """
    qo_dim = num_qo_heads * head_dim
    kv_dim = num_kv_heads * head_dim
    read_qkv = num_tokens * (qo_dim + 2 * kv_dim) * 2
    write_q = num_tokens * qo_dim * 2
    write_kv_cache = num_tokens * (2 * kv_dim) * kv_elem_bytes
    meta_bytes = num_tokens * (4 + 4) + num_tokens * head_dim * 4 + 2 * head_dim * 2
    return read_qkv + write_q + write_kv_cache + meta_bytes


def _algo_bytes_store_only(
    num_tokens: int, num_kv_heads: int, head_dim: int, kv_elem_bytes: int
) -> int:
    """Algorithmic minimum HBM bytes for K/V quant + paged store only."""
    kv_dim = num_kv_heads * head_dim
    return num_tokens * (2 * kv_dim * 2 + 2 * kv_dim * kv_elem_bytes + 4)


def run_microbenchmark(args: argparse.Namespace) -> Dict[str, Any]:
    from flashinfer import apply_rope_with_cos_sin_cache_inplace, rmsnorm
    from minisgl.kernel import (
        fused_kv_norm_rope_store_triton,
        fused_q_norm_rope_triton,
        fused_qkv_norm_rope_store_triton,
        fused_quant_store_kv_triton,
        store_cache,
    )
    from minisgl.kvcache.mha_pool import FP8_E4M3_MAX
    from minisgl.layers.rotary import RotaryEmbedding

    device = torch.device("cuda:0")
    num_qo_heads = args.num_qo_heads
    num_kv_heads = args.num_kv_heads
    head_dim = args.head_dim
    qo_dim = num_qo_heads * head_dim
    kv_dim = num_kv_heads * head_dim
    eps = 1e-6

    max_tokens = max(args.num_tokens)
    num_slots = max(16384, max_tokens * 2)
    max_pos = max(8192, max_tokens)

    with torch.device(device):
        rope = RotaryEmbedding(head_dim, head_dim, max_pos, base=1000000.0)
    cos_sin_cache = rope._cos_sin_cache

    torch.manual_seed(42)
    q_norm_w = (torch.randn(head_dim, device=device, dtype=torch.bfloat16) * 0.2 + 1.0).contiguous()
    k_norm_w = (torch.randn(head_dim, device=device, dtype=torch.bfloat16) * 0.2 + 1.0).contiguous()

    all_records: Dict[str, Any] = {
        "device": torch.cuda.get_device_name(0),
        "peak_bw_gbps_ref": L4_PEAK_BW_GBPS,
        "geometry": {
            "num_qo_heads": num_qo_heads,
            "num_kv_heads": num_kv_heads,
            "head_dim": head_dim,
        },
        "full_chain": {},
        "store_only": {},
    }

    for mode_name, kv_dtype in (("fp8_e4m3", torch.float8_e4m3fn), ("bf16", torch.bfloat16)):
        kv_elem_bytes = 1 if kv_dtype == torch.float8_e4m3fn else 2
        k_cache = torch.zeros((num_slots, num_kv_heads, head_dim), device=device, dtype=kv_dtype)
        v_cache = torch.zeros_like(k_cache)

        print(f"\n================ Full Pre-Attention Chain ({mode_name.upper()}) ================")
        print(
            f"{'N':>6} | {'Unfused(us)':>11} | {'V1(us)':>9} | {'V2(us)':>9} | {'V3(us)':>9} | "
            f"{'V3/Unf':>7} | {'V3 BW(GB/s)':>11} | {'%L4 Peak':>8}"
        )
        print("-" * 92)

        full_rows: List[Dict[str, Any]] = []
        store_rows: List[Dict[str, Any]] = []

        for n in args.num_tokens:
            qkv = torch.randn(n, qo_dim + 2 * kv_dim, device=device, dtype=torch.bfloat16)
            q, k, v = qkv.split([qo_dim, kv_dim, kv_dim], dim=-1)
            positions = torch.randint(0, max_pos, (n,), device=device, dtype=torch.int32)
            out_loc = torch.randperm(num_slots, device=device, dtype=torch.int32)[:n]

            def fn_unfused_store():
                if kv_dtype == torch.float8_e4m3fn:
                    k_fp8 = k.clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
                    v_fp8 = v.clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
                    store_cache(
                        k_cache.view(torch.uint8),
                        v_cache.view(torch.uint8),
                        out_loc,
                        k_fp8.view(n, kv_dim).view(torch.uint8),
                        v_fp8.view(n, kv_dim).view(torch.uint8),
                    )
                else:
                    store_cache(k_cache, v_cache, out_loc, k, v)

            def fn_v1_store():
                fused_quant_store_kv_triton(k, v, k_cache, v_cache, out_loc, k_scale=1.0, v_scale=1.0)

            def fn_unfused_full():
                rmsnorm(q.view(-1, num_qo_heads, head_dim), q_norm_w, eps, out=q.view(-1, num_qo_heads, head_dim))
                rmsnorm(k.view(-1, num_kv_heads, head_dim), k_norm_w, eps, out=k.view(-1, num_kv_heads, head_dim))
                apply_rope_with_cos_sin_cache_inplace(positions, q, k, head_dim, cos_sin_cache)
                fn_unfused_store()

            def fn_v1_full():
                rmsnorm(q.view(-1, num_qo_heads, head_dim), q_norm_w, eps, out=q.view(-1, num_qo_heads, head_dim))
                rmsnorm(k.view(-1, num_kv_heads, head_dim), k_norm_w, eps, out=k.view(-1, num_kv_heads, head_dim))
                apply_rope_with_cos_sin_cache_inplace(positions, q, k, head_dim, cos_sin_cache)
                fn_v1_store()

            def fn_v2_full():
                fused_q_norm_rope_triton(
                    q, positions, cos_sin_cache, num_qo_heads, head_dim, q_norm_weight=q_norm_w, q_eps=eps
                )
                fused_kv_norm_rope_store_triton(
                    k,
                    v,
                    k_cache,
                    v_cache,
                    out_loc,
                    positions,
                    cos_sin_cache,
                    k_norm_weight=k_norm_w,
                    k_eps=eps,
                    k_scale=1.0,
                    v_scale=1.0,
                )

            def fn_v3_full():
                fused_qkv_norm_rope_store_triton(
                    q,
                    k,
                    v,
                    k_cache,
                    v_cache,
                    out_loc,
                    positions,
                    cos_sin_cache,
                    num_qo_heads=num_qo_heads,
                    q_norm_weight=q_norm_w,
                    k_norm_weight=k_norm_w,
                    q_eps=eps,
                    k_eps=eps,
                    k_scale=1.0,
                    v_scale=1.0,
                )

            # Benchmark full chain (ms -> us)
            t_unf_us = float(triton.testing.do_bench(fn_unfused_full, warmup=args.warmup, rep=args.rep)) * 1000.0
            t_v1_us = float(triton.testing.do_bench(fn_v1_full, warmup=args.warmup, rep=args.rep)) * 1000.0
            t_v2_us = float(triton.testing.do_bench(fn_v2_full, warmup=args.warmup, rep=args.rep)) * 1000.0
            t_v3_us = float(triton.testing.do_bench(fn_v3_full, warmup=args.warmup, rep=args.rep)) * 1000.0

            algo_bytes = _algo_bytes_full_chain(n, num_qo_heads, num_kv_heads, head_dim, kv_elem_bytes)
            bw_unf = algo_bytes / (t_unf_us * 1e-6) / 1e9
            bw_v1 = algo_bytes / (t_v1_us * 1e-6) / 1e9
            bw_v2 = algo_bytes / (t_v2_us * 1e-6) / 1e9
            bw_v3 = algo_bytes / (t_v3_us * 1e-6) / 1e9
            pct_v3 = bw_v3 / L4_PEAK_BW_GBPS * 100.0
            speedup_v3 = t_unf_us / t_v3_us

            print(
                f"{n:6d} | {t_unf_us:11.2f} | {t_v1_us:9.2f} | {t_v2_us:9.2f} | {t_v3_us:9.2f} | "
                f"{speedup_v3:6.2f}x | {bw_v3:11.2f} | {pct_v3:7.1f}%"
            )

            full_rows.append(
                {
                    "num_tokens": n,
                    "algo_bytes": algo_bytes,
                    "unfused_us": t_unf_us,
                    "v1_us": t_v1_us,
                    "v2_us": t_v2_us,
                    "v3_us": t_v3_us,
                    "unfused_bw_gbps": bw_unf,
                    "v1_bw_gbps": bw_v1,
                    "v2_bw_gbps": bw_v2,
                    "v3_bw_gbps": bw_v3,
                    "v1_speedup": t_unf_us / t_v1_us,
                    "v2_speedup": t_unf_us / t_v2_us,
                    "v3_speedup": speedup_v3,
                    "v3_pct_l4_peak": pct_v3,
                }
            )

            # Also measure isolated store-only (Unfused store vs V1)
            t_st_unf_us = float(triton.testing.do_bench(fn_unfused_store, warmup=args.warmup, rep=args.rep)) * 1000.0
            t_st_v1_us = float(triton.testing.do_bench(fn_v1_store, warmup=args.warmup, rep=args.rep)) * 1000.0
            st_bytes = _algo_bytes_store_only(n, num_kv_heads, head_dim, kv_elem_bytes)
            bw_st_v1 = st_bytes / (t_st_v1_us * 1e-6) / 1e9
            store_rows.append(
                {
                    "num_tokens": n,
                    "algo_bytes": st_bytes,
                    "unfused_store_us": t_st_unf_us,
                    "v1_store_us": t_st_v1_us,
                    "v1_store_speedup": t_st_unf_us / t_st_v1_us,
                    "v1_store_bw_gbps": bw_st_v1,
                    "v1_store_pct_l4_peak": bw_st_v1 / L4_PEAK_BW_GBPS * 100.0,
                }
            )

        all_records["full_chain"][mode_name] = full_rows
        all_records["store_only"][mode_name] = store_rows

        print(f"\n--- Store-Only Comparison ({mode_name.upper()}) ---")
        print(f"{'N':>6} | {'Unfused(us)':>11} | {'V1(us)':>9} | {'Speedup':>7} | {'V1 BW(GB/s)':>11} | {'%L4 Peak':>8}")
        for r in store_rows:
            print(
                f"{r['num_tokens']:6d} | {r['unfused_store_us']:11.2f} | {r['v1_store_us']:9.2f} | "
                f"{r['v1_store_speedup']:6.2f}x | {r['v1_store_bw_gbps']:11.2f} | {r['v1_store_pct_l4_peak']:7.1f}%"
            )

    return all_records


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2 Triton Fused KV Cache microbenchmark")
    parser.add_argument("--num-qo-heads", type=int, default=32)
    parser.add_argument("--num-kv-heads", type=int, default=8)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--num-tokens", type=int, nargs="+", default=DEFAULT_TOKEN_SIZES)
    parser.add_argument("--warmup", type=int, default=25)
    parser.add_argument("--rep", type=int, default=100)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    results = run_microbenchmark(args)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\n[INFO] Saved microbenchmark report to {out_path}")


if __name__ == "__main__":
    main()
