"""Phase 0 Gate: Verify FlashInfer BF16-Q + FP8-E4M3FN-KV compatibility on sm_89 (L4).

Mirrors mini-sglang's exact FlashInferBackend configuration:
  - kv_layout="NHD", backend="fa2", page_size=1
  - Qwen3-4B/8B head geometry: num_qo_heads=32, num_kv_heads=8, head_dim=128 (GQA=4)
  - use_tensor_cores=True

Checks performed:
  1. BF16 baseline (prefill + decode)
  2. FP8 E4M3FN prefill (scale=1.0) vs BF16 reference
  3. FP8 E4M3FN decode reusing the SAME KV pool after appending tokens
  4. Non-unit static K/V scales (k_scale=0.5, v_scale=2.0) quantization/dequantization convention
  5. CUDA Graph capture + multi-step replay with CUDAGraphBatchDecodeWithPagedKVCacheWrapper

Usage:
  uv run --active --no-project python tests/test_fi_fp8_compat.py
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from dataclasses import asdict, dataclass
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F

FP8_DTYPE = torch.float8_e4m3fn
FP8_MAX = float(torch.finfo(FP8_DTYPE).max)  # 448.0


@dataclass
class CheckResult:
    name: str
    passed: bool
    detail: str
    max_abs_err: float | None = None
    mean_abs_err: float | None = None
    cos_sim: float | None = None


def quantize_fp8(x: torch.Tensor, scale: float) -> torch.Tensor:
    """Quantize tensor to FP8 E4M3FN with dequant scale `scale`: x ~= scale * x_fp8."""
    return torch.clamp(x.float() / scale, -FP8_MAX, FP8_MAX).to(FP8_DTYPE)


def compare_outputs(ref: torch.Tensor, test: torch.Tensor) -> Tuple[float, float, float]:
    assert torch.isfinite(test).all(), "Output contains NaN or Inf!"
    ref_f = ref.float()
    test_f = test.float()
    diff = (ref_f - test_f).abs()
    max_abs = float(diff.max().item())
    mean_abs = float(diff.mean().item())
    cos = float(F.cosine_similarity(ref_f.reshape(-1), test_f.reshape(-1), dim=0).item())
    return max_abs, mean_abs, cos


def build_paged_inputs(
    seq_lens: List[int],
    num_kv_heads: int,
    head_dim: int,
    total_pages: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build ragged indptr / random scattered page indices / last_page_len for page_size=1."""
    bs = len(seq_lens)
    total_tokens = sum(seq_lens)
    assert total_tokens <= total_pages

    perm = torch.randperm(total_pages, device=device, dtype=torch.int32)
    indices_gpu = perm[:total_tokens].contiguous()

    seq_lens_cpu = torch.tensor(seq_lens, dtype=torch.int32, device="cpu", pin_memory=True)
    cu_seqlens_cpu = torch.tensor(
        [0] + seq_lens, dtype=torch.int32, device="cpu", pin_memory=True
    ).cumsum_(dim=0)
    last_page_len_cpu = torch.ones(bs, dtype=torch.int32, device="cpu", pin_memory=True)
    return cu_seqlens_cpu, indices_gpu, last_page_len_cpu, seq_lens_cpu, perm


def run_prefill(
    wrapper,
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    qo_indptr_cpu: torch.Tensor,
    kv_indptr_cpu: torch.Tensor,
    indices_gpu: torch.Tensor,
    last_page_len_cpu: torch.Tensor,
    seq_lens_cpu: torch.Tensor,
    num_qo_heads: int,
    num_kv_heads: int,
    head_dim: int,
    kv_dtype: torch.dtype,
    k_scale: float | None = None,
    v_scale: float | None = None,
) -> torch.Tensor:
    wrapper.plan(
        qo_indptr=qo_indptr_cpu,
        paged_kv_indptr=kv_indptr_cpu,
        paged_kv_indices=indices_gpu,
        paged_kv_last_page_len=last_page_len_cpu,
        num_qo_heads=num_qo_heads,
        num_kv_heads=num_kv_heads,
        head_dim_qk=head_dim,
        page_size=1,
        pos_encoding_mode="NONE",
        seq_lens=seq_lens_cpu,
        q_data_type=torch.bfloat16,
        kv_data_type=kv_dtype,
        non_blocking=True,
        causal=True,
    )
    run_kwargs = {}
    if k_scale is not None:
        run_kwargs["k_scale"] = k_scale
    if v_scale is not None:
        run_kwargs["v_scale"] = v_scale
    return wrapper.run(q=q, paged_kv_cache=(k_cache, v_cache), **run_kwargs)


def run_decode(
    wrapper,
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    kv_indptr_cpu: torch.Tensor,
    indices_gpu: torch.Tensor,
    last_page_len_cpu: torch.Tensor,
    seq_lens_cpu: torch.Tensor,
    num_qo_heads: int,
    num_kv_heads: int,
    head_dim: int,
    kv_dtype: torch.dtype,
    k_scale: float | None = None,
    v_scale: float | None = None,
) -> torch.Tensor:
    wrapper.plan(
        indptr=kv_indptr_cpu,
        indices=indices_gpu,
        last_page_len=last_page_len_cpu,
        num_qo_heads=num_qo_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        page_size=1,
        pos_encoding_mode="NONE",
        seq_lens=seq_lens_cpu,
        q_data_type=torch.bfloat16,
        kv_data_type=kv_dtype,
        non_blocking=True,
    )
    run_kwargs = {}
    if k_scale is not None:
        run_kwargs["k_scale"] = k_scale
    if v_scale is not None:
        run_kwargs["v_scale"] = v_scale
    return wrapper.run(q=q, paged_kv_cache=(k_cache, v_cache), **run_kwargs)


def main() -> int:
    parser = argparse.ArgumentParser(description="FlashInfer FP8 KV compatibility gate")
    parser.add_argument("--num-qo-heads", type=int, default=32)
    parser.add_argument("--num-kv-heads", type=int, default=8)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--use-tensor-cores", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default=None, help="Optional JSON output path")
    args = parser.parse_args()

    from flashinfer import (
        BatchDecodeWithPagedKVCacheWrapper,
        BatchPrefillWithPagedKVCacheWrapper,
        CUDAGraphBatchDecodeWithPagedKVCacheWrapper,
    )

    torch.manual_seed(args.seed)
    device = torch.device("cuda:0")
    print(f"Device: {torch.cuda.get_device_name(device)} | CC: {torch.cuda.get_device_capability(device)}")
    print(
        f"Config: qo_heads={args.num_qo_heads}, kv_heads={args.num_kv_heads}, "
        f"head_dim={args.head_dim}, use_tensor_cores={args.use_tensor_cores}, backend=fa2, page_size=1"
    )

    workspace = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=device)
    prefill_wrapper = BatchPrefillWithPagedKVCacheWrapper(
        workspace, kv_layout="NHD", backend="fa2"
    )
    decode_wrapper = BatchDecodeWithPagedKVCacheWrapper(
        workspace,
        use_tensor_cores=args.use_tensor_cores,
        kv_layout="NHD",
        backend="fa2",
    )
    decode_wrapper._int_workspace_buffer = prefill_wrapper._int_workspace_buffer

    seq_lens = [37, 128, 64, 255]
    bs = len(seq_lens)
    total_prefill_tokens = sum(seq_lens)
    total_pages = 2048

    cu_seqlens_cpu, prefill_indices_gpu, last_page_len_cpu, seq_lens_cpu, perm = build_paged_inputs(
        seq_lens, args.num_kv_heads, args.head_dim, total_pages, device
    )

    # Generate random Q/K/V with realistic norm-like magnitude
    q_prefill = torch.randn(
        total_prefill_tokens, args.num_qo_heads, args.head_dim, device=device, dtype=torch.bfloat16
    )
    k_prefill = torch.randn(
        total_prefill_tokens, args.num_kv_heads, args.head_dim, device=device, dtype=torch.bfloat16
    )
    v_prefill = torch.randn(
        total_prefill_tokens, args.num_kv_heads, args.head_dim, device=device, dtype=torch.bfloat16
    )

    # Decode step +1 token per sequence
    q_decode = torch.randn(bs, args.num_qo_heads, args.head_dim, device=device, dtype=torch.bfloat16)
    k_decode = torch.randn(bs, args.num_kv_heads, args.head_dim, device=device, dtype=torch.bfloat16)
    v_decode = torch.randn(bs, args.num_kv_heads, args.head_dim, device=device, dtype=torch.bfloat16)

    new_slots = perm[total_prefill_tokens : total_prefill_tokens + bs]
    dec_seq_lens = [s + 1 for s in seq_lens]
    dec_seq_lens_cpu = torch.tensor(dec_seq_lens, dtype=torch.int32, device="cpu", pin_memory=True)
    dec_cu_seqlens_cpu = torch.tensor(
        [0] + dec_seq_lens, dtype=torch.int32, device="cpu", pin_memory=True
    ).cumsum_(dim=0)

    # Build updated ragged indices with appended slot per request
    idx_chunks = []
    offset = 0
    for i, slen in enumerate(seq_lens):
        idx_chunks.append(prefill_indices_gpu[offset : offset + slen])
        idx_chunks.append(new_slots[i : i + 1])
        offset += slen
    dec_indices_gpu = torch.cat(idx_chunks).contiguous()

    results: List[CheckResult] = []
    out_bf16_prefill = None
    out_bf16_decode = None

    # ------------------------------------------------------------------
    # Check 1: BF16 baseline (prefill + decode)
    # ------------------------------------------------------------------
    try:
        k_pool_bf16 = torch.zeros(
            total_pages, 1, args.num_kv_heads, args.head_dim, device=device, dtype=torch.bfloat16
        )
        v_pool_bf16 = torch.zeros_like(k_pool_bf16)
        k_pool_bf16[prefill_indices_gpu, 0] = k_prefill
        v_pool_bf16[prefill_indices_gpu, 0] = v_prefill

        out_bf16_prefill = run_prefill(
            prefill_wrapper,
            q_prefill,
            k_pool_bf16,
            v_pool_bf16,
            cu_seqlens_cpu,
            cu_seqlens_cpu,
            prefill_indices_gpu,
            last_page_len_cpu,
            seq_lens_cpu,
            args.num_qo_heads,
            args.num_kv_heads,
            args.head_dim,
            torch.bfloat16,
        )
        k_pool_bf16[new_slots, 0] = k_decode
        v_pool_bf16[new_slots, 0] = v_decode
        out_bf16_decode = run_decode(
            decode_wrapper,
            q_decode,
            k_pool_bf16,
            v_pool_bf16,
            dec_cu_seqlens_cpu,
            dec_indices_gpu,
            last_page_len_cpu,
            dec_seq_lens_cpu,
            args.num_qo_heads,
            args.num_kv_heads,
            args.head_dim,
            torch.bfloat16,
        )
        torch.cuda.synchronize()
        assert torch.isfinite(out_bf16_prefill).all() and torch.isfinite(out_bf16_decode).all()
        results.append(CheckResult("1_bf16_baseline", True, "BF16 prefill + decode finite OK"))
    except Exception as e:
        traceback.print_exc()
        results.append(CheckResult("1_bf16_baseline", False, f"{type(e).__name__}: {e}"))

    # ------------------------------------------------------------------
    # Check 2 & 3: FP8 E4M3FN prefill + decode on the SAME pool (scale=1.0)
    # ------------------------------------------------------------------
    k_pool_fp8 = torch.zeros(
        total_pages, 1, args.num_kv_heads, args.head_dim, device=device, dtype=FP8_DTYPE
    )
    v_pool_fp8 = torch.zeros_like(k_pool_fp8)

    try:
        k_pool_fp8[prefill_indices_gpu, 0] = quantize_fp8(k_prefill, 1.0)
        v_pool_fp8[prefill_indices_gpu, 0] = quantize_fp8(v_prefill, 1.0)
        out_fp8_prefill = run_prefill(
            prefill_wrapper,
            q_prefill,
            k_pool_fp8,
            v_pool_fp8,
            cu_seqlens_cpu,
            cu_seqlens_cpu,
            prefill_indices_gpu,
            last_page_len_cpu,
            seq_lens_cpu,
            args.num_qo_heads,
            args.num_kv_heads,
            args.head_dim,
            FP8_DTYPE,
            k_scale=1.0,
            v_scale=1.0,
        )
        torch.cuda.synchronize()
        max_e, mean_e, cos = compare_outputs(out_bf16_prefill, out_fp8_prefill)
        passed = cos > 0.99
        results.append(
            CheckResult(
                "2_fp8_prefill",
                passed,
                f"scale=1.0 vs BF16 (cos={cos:.6f})",
                max_e,
                mean_e,
                cos,
            )
        )
    except Exception as e:
        traceback.print_exc()
        results.append(CheckResult("2_fp8_prefill", False, f"{type(e).__name__}: {e}"))

    out_fp8_decode = None
    try:
        k_pool_fp8[new_slots, 0] = quantize_fp8(k_decode, 1.0)
        v_pool_fp8[new_slots, 0] = quantize_fp8(v_decode, 1.0)
        out_fp8_decode = run_decode(
            decode_wrapper,
            q_decode,
            k_pool_fp8,
            v_pool_fp8,
            dec_cu_seqlens_cpu,
            dec_indices_gpu,
            last_page_len_cpu,
            dec_seq_lens_cpu,
            args.num_qo_heads,
            args.num_kv_heads,
            args.head_dim,
            FP8_DTYPE,
            k_scale=1.0,
            v_scale=1.0,
        )
        torch.cuda.synchronize()
        max_e, mean_e, cos = compare_outputs(out_bf16_decode, out_fp8_decode)
        passed = cos > 0.99
        results.append(
            CheckResult(
                "3_fp8_decode_same_pool",
                passed,
                f"scale=1.0 same pool vs BF16 (cos={cos:.6f})",
                max_e,
                mean_e,
                cos,
            )
        )
    except Exception as e:
        traceback.print_exc()
        results.append(CheckResult("3_fp8_decode_same_pool", False, f"{type(e).__name__}: {e}"))

    # ------------------------------------------------------------------
    # Check 4: Non-unit K/V scales (k_scale=0.5, v_scale=2.0)
    # ------------------------------------------------------------------
    try:
        k_scale, v_scale = 0.5, 2.0
        k_pool_scaled = torch.zeros_like(k_pool_fp8)
        v_pool_scaled = torch.zeros_like(v_pool_fp8)
        k_pool_scaled[prefill_indices_gpu, 0] = quantize_fp8(k_prefill, k_scale)
        v_pool_scaled[prefill_indices_gpu, 0] = quantize_fp8(v_prefill, v_scale)
        k_pool_scaled[new_slots, 0] = quantize_fp8(k_decode, k_scale)
        v_pool_scaled[new_slots, 0] = quantize_fp8(v_decode, v_scale)

        out_scaled_decode = run_decode(
            decode_wrapper,
            q_decode,
            k_pool_scaled,
            v_pool_scaled,
            dec_cu_seqlens_cpu,
            dec_indices_gpu,
            last_page_len_cpu,
            dec_seq_lens_cpu,
            args.num_qo_heads,
            args.num_kv_heads,
            args.head_dim,
            FP8_DTYPE,
            k_scale=k_scale,
            v_scale=v_scale,
        )
        torch.cuda.synchronize()
        max_e, mean_e, cos = compare_outputs(out_bf16_decode, out_scaled_decode)
        # Also verify that omitting scale produces a noticeably larger error (proving scale is active)
        out_wrong_scale = run_decode(
            decode_wrapper,
            q_decode,
            k_pool_scaled,
            v_pool_scaled,
            dec_cu_seqlens_cpu,
            dec_indices_gpu,
            last_page_len_cpu,
            dec_seq_lens_cpu,
            args.num_qo_heads,
            args.num_kv_heads,
            args.head_dim,
            FP8_DTYPE,
            k_scale=1.0,
            v_scale=1.0,
        )
        torch.cuda.synchronize()
        _, wrong_mean_e, _ = compare_outputs(out_bf16_decode, out_wrong_scale)
        passed = cos > 0.99 and mean_e < wrong_mean_e * 0.5
        results.append(
            CheckResult(
                "4_fp8_non_unit_scale",
                passed,
                f"k_scale={k_scale}, v_scale={v_scale} mean_err={mean_e:.5f} vs unscaled_err={wrong_mean_e:.5f}",
                max_e,
                mean_e,
                cos,
            )
        )
    except Exception as e:
        traceback.print_exc()
        results.append(CheckResult("4_fp8_non_unit_scale", False, f"{type(e).__name__}: {e}"))

    # ------------------------------------------------------------------
    # Check 5: CUDA Graph capture + multi-round replay (mirrors fi.py)
    # ------------------------------------------------------------------
    try:
        max_seq_len = 512
        indptr_buf = torch.zeros(bs + 1, dtype=torch.int32, device=device)
        indices_buf = torch.zeros(bs * max_seq_len, dtype=torch.int32, device=device)
        last_page_buf = torch.ones(bs, dtype=torch.int32, device=device)
        q_buf = torch.zeros_like(q_decode)

        graph_wrapper = CUDAGraphBatchDecodeWithPagedKVCacheWrapper(
            workspace,
            kv_layout="NHD",
            use_tensor_cores=args.use_tensor_cores,
            indptr_buffer=indptr_buf,
            indices_buffer=indices_buf,
            last_page_len_buffer=last_page_buf,
        )
        graph_wrapper._backend = "fa2"
        graph_wrapper._int_workspace_buffer = prefill_wrapper._int_workspace_buffer

        # Initial plan before capture
        graph_wrapper.plan(
            indptr=dec_cu_seqlens_cpu,
            indices=dec_indices_gpu,
            last_page_len=last_page_len_cpu,
            num_qo_heads=args.num_qo_heads,
            num_kv_heads=args.num_kv_heads,
            head_dim=args.head_dim,
            page_size=1,
            pos_encoding_mode="NONE",
            seq_lens=dec_seq_lens_cpu,
            q_data_type=torch.bfloat16,
            kv_data_type=FP8_DTYPE,
            non_blocking=True,
        )
        q_buf.copy_(q_decode)

        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            # Warmup before capture
            _ = graph_wrapper.run(q=q_buf, paged_kv_cache=(k_pool_fp8, v_pool_fp8), k_scale=1.0, v_scale=1.0)
            stream.synchronize()

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=stream):
                out_graph_buf = graph_wrapper.run(
                    q=q_buf, paged_kv_cache=(k_pool_fp8, v_pool_fp8), k_scale=1.0, v_scale=1.0
                )

            # Replay round 1 (same inputs as Check 3)
            g.replay()
            stream.synchronize()
            out_r1 = out_graph_buf.clone()

            # Replay round 2 (new random Q, re-plan with same pool)
            q_decode_2 = torch.randn_like(q_decode)
            q_buf.copy_(q_decode_2)
            graph_wrapper.plan(
                indptr=dec_cu_seqlens_cpu,
                indices=dec_indices_gpu,
                last_page_len=last_page_len_cpu,
                num_qo_heads=args.num_qo_heads,
                num_kv_heads=args.num_kv_heads,
                head_dim=args.head_dim,
                page_size=1,
                pos_encoding_mode="NONE",
                seq_lens=dec_seq_lens_cpu,
                q_data_type=torch.bfloat16,
                kv_data_type=FP8_DTYPE,
                non_blocking=True,
            )
            g.replay()
            stream.synchronize()
            out_r2 = out_graph_buf.clone()

        out_eager_r2 = run_decode(
            decode_wrapper,
            q_decode_2,
            k_pool_fp8,
            v_pool_fp8,
            dec_cu_seqlens_cpu,
            dec_indices_gpu,
            last_page_len_cpu,
            dec_seq_lens_cpu,
            args.num_qo_heads,
            args.num_kv_heads,
            args.head_dim,
            FP8_DTYPE,
            k_scale=1.0,
            v_scale=1.0,
        )
        torch.cuda.synchronize()
        max_e1, mean_e1, cos1 = compare_outputs(out_fp8_decode, out_r1)
        max_e2, mean_e2, cos2 = compare_outputs(out_eager_r2, out_r2)
        passed = max_e1 < 1e-3 and max_e2 < 1e-3
        results.append(
            CheckResult(
                "5_fp8_cuda_graph",
                passed,
                f"replay1 max_err={max_e1:.6f}, replay2 max_err={max_e2:.6f}",
                max(max_e1, max_e2),
                max(mean_e1, mean_e2),
                min(cos1, cos2),
            )
        )
    except Exception as e:
        traceback.print_exc()
        results.append(CheckResult("5_fp8_cuda_graph", False, f"{type(e).__name__}: {e}"))

    # ------------------------------------------------------------------
    # Summary Table
    # ------------------------------------------------------------------
    print("\n================ FlashInfer FP8 Compatibility Summary ================")
    for r in results:
        status = "PASS" if r.passed else "FAIL"
        err_str = ""
        if r.max_abs_err is not None:
            err_str = f" | max_err={r.max_abs_err:.5f}, mean_err={r.mean_abs_err:.5f}, cos={r.cos_sim:.6f}"
        print(f"[{status}] {r.name:<24} : {r.detail}{err_str}")

    if args.out:
        payload: Dict[str, object] = {
            "device": torch.cuda.get_device_name(device),
            "compute_capability": list(torch.cuda.get_device_capability(device)),
            "config": vars(args),
            "results": [asdict(r) for r in results],
        }
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"\nSaved JSON report to {args.out}")

    all_passed = all(r.passed for r in results)
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
