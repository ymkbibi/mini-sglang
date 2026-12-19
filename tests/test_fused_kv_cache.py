"""Stage 2 Verification Suite: Triton Fused QK-Norm + RoPE + FP8 Quant + Paged KV Store.

Covers:
  1. Unit tests comparing V1 / V2 / V3 Triton fused kernels against unfused FlashInfer + PyTorch
     reference in BOTH FP8 E4M3FN and BF16 modes, across:
       - non-contiguous packed QKV splits
       - random scattered out_loc & slot overwrite/reuse
       - unit (1.0) and non-unit (0.5, 2.0) k_scale / v_scale
       - extreme overflow & +/-Inf clamping (must saturate to +/-448.0, no NaN/Inf)
       - varied position indices (0..4095) and non-power-of-2 batch sizes (1, 7, 16, 65, 513)
       - models with QK-Norm (Qwen3) and without QK-Norm (Llama/Qwen2)
       - CLI/env config switch validation (--kv-fusion-mode / MINISGL_KV_FUSION_MODE)
  2. Optional E2E verification (--model) on Qwen3-4B comparing:
       - FP8 unfused vs FP8 fused (eager + CUDA Graph)
       - BF16 unfused vs BF16 fused (CUDA Graph)
     measuring logits deviation, top-1 agreement, CUDA Graph exactness, and greedy text outputs.

Examples:
  # Fast unit tests
  python tests/test_fused_kv_cache.py

  # Full E2E verification with Qwen3-4B
  python tests/test_fused_kv_cache.py --model Qwen/Qwen3-4B --fusion-mode v3 \
      --out /content/runs/phase2_fused/e2e_verify_v3.json
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.nn.functional as F


def _unfused_reference(
    qkv_in: torch.Tensor,
    positions: torch.Tensor,
    out_loc: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    num_qo_heads: int,
    num_kv_heads: int,
    head_dim: int,
    kv_dtype: torch.dtype,
    num_slots: int,
    q_norm_w: torch.Tensor | None,
    k_norm_w: torch.Tensor | None,
    eps: float,
    k_scale: float,
    v_scale: float,
):
    from flashinfer import apply_rope_with_cos_sin_cache_inplace, rmsnorm
    from minisgl.kvcache.mha_pool import quantize_fp8_e4m3

    qo_dim = num_qo_heads * head_dim
    kv_dim = num_kv_heads * head_dim
    qkv = qkv_in.clone()
    q, k, v = qkv.split([qo_dim, kv_dim, kv_dim], dim=-1)

    if q_norm_w is not None:
        rmsnorm(q.view(-1, num_qo_heads, head_dim), q_norm_w, eps, out=q.view(-1, num_qo_heads, head_dim))
    if k_norm_w is not None:
        rmsnorm(k.view(-1, num_kv_heads, head_dim), k_norm_w, eps, out=k.view(-1, num_kv_heads, head_dim))

    apply_rope_with_cos_sin_cache_inplace(
        positions=positions,
        query=q,
        key=k,
        head_size=head_dim,
        cos_sin_cache=cos_sin_cache,
    )

    k_cache = torch.zeros((num_slots, num_kv_heads, head_dim), device=qkv.device, dtype=kv_dtype)
    v_cache = torch.zeros((num_slots, num_kv_heads, head_dim), device=qkv.device, dtype=kv_dtype)
    if kv_dtype == torch.float8_e4m3fn:
        k_cache[out_loc] = quantize_fp8_e4m3(k, k_scale).view(-1, num_kv_heads, head_dim)
        v_cache[out_loc] = quantize_fp8_e4m3(v, v_scale).view(-1, num_kv_heads, head_dim)
    else:
        k_cache[out_loc] = k.view(-1, num_kv_heads, head_dim).to(kv_dtype)
        v_cache[out_loc] = v.view(-1, num_kv_heads, head_dim).to(kv_dtype)

    return q.view(-1, num_qo_heads, head_dim).contiguous(), k_cache, v_cache


def test_fusion_config_switches() -> None:
    from types import SimpleNamespace
    from unittest.mock import patch

    from minisgl.distributed import DistributedInfo, set_tp_info
    from minisgl.engine.config import EngineConfig
    from minisgl.engine.engine import _adjust_config
    from minisgl.server.args import parse_args

    try:
        set_tp_info(rank=0, size=1)
    except (AssertionError, RuntimeError):
        pass

    sa_def, _ = parse_args(["--model-path", "dummy", "--dtype", "bfloat16"])
    assert sa_def.kv_fusion_mode is None

    for mode in ("unfused", "v1", "v2", "v3"):
        sa, _ = parse_args(
            ["--model-path", "dummy", "--dtype", "bfloat16", "--kv-fusion-mode", mode]
        )
        assert sa.kv_fusion_mode == mode

    fake_model_cfg = SimpleNamespace(is_moe=False)
    with patch.object(EngineConfig, "model_config", new=fake_model_cfg):
        cfg = EngineConfig(
            model_path="dummy",
            tp_info=DistributedInfo(0, 1),
            dtype=torch.bfloat16,
            kv_cache_dtype="fp8_e4m3",
            kv_fusion_mode="v3",
        )
        _adjust_config(cfg)
        assert cfg.kv_fusion_mode == "v3"
        assert cfg.kv_cache_dtype == torch.float8_e4m3fn

        cfg_bad = EngineConfig(
            model_path="dummy",
            tp_info=DistributedInfo(0, 1),
            dtype=torch.bfloat16,
            kv_fusion_mode="v99",
        )
        try:
            _adjust_config(cfg_bad)
            raise AssertionError("Expected ValueError for invalid kv_fusion_mode")
        except ValueError:
            pass

    print("[PASS] test_fusion_config_switches")


def test_fused_kernels_accuracy() -> None:
    from flashinfer import apply_rope_with_cos_sin_cache_inplace, rmsnorm
    from minisgl.kernel import (
        fused_kv_norm_rope_store_triton,
        fused_q_norm_rope_triton,
        fused_qkv_norm_rope_store_triton,
        fused_quant_store_kv_triton,
    )
    from minisgl.layers.rotary import RotaryEmbedding

    device = torch.device("cuda:0")
    num_qo_heads = 32
    num_kv_heads = 8
    head_dim = 128
    qo_dim = num_qo_heads * head_dim
    kv_dim = num_kv_heads * head_dim
    max_pos = 4096
    eps = 1e-6

    with torch.device(device):
        rope = RotaryEmbedding(head_dim, head_dim, max_pos, base=1000000.0)
    cos_sin_cache = rope._cos_sin_cache

    torch.manual_seed(2026)
    q_norm_w = (torch.randn(head_dim, device=device, dtype=torch.bfloat16) * 0.2 + 1.0).contiguous()
    k_norm_w = (torch.randn(head_dim, device=device, dtype=torch.bfloat16) * 0.2 + 1.0).contiguous()

    for kv_dtype in (torch.float8_e4m3fn, torch.bfloat16):
        scales_list = [(1.0, 1.0), (0.5, 2.0)] if kv_dtype == torch.float8_e4m3fn else [(1.0, 1.0)]
        for k_scale, v_scale in scales_list:
            for has_qk_norm in (True, False):
                qw = q_norm_w if has_qk_norm else None
                kw = k_norm_w if has_qk_norm else None
                for num_tokens in (1, 7, 16, 65, 513):
                    num_slots = max(2048, num_tokens * 3)
                    qkv_orig = torch.randn(
                        num_tokens, qo_dim + 2 * kv_dim, device=device, dtype=torch.bfloat16
                    )
                    positions = torch.randint(0, max_pos, (num_tokens,), device=device, dtype=torch.int32)
                    out_loc = torch.randperm(num_slots, device=device, dtype=torch.int32)[:num_tokens]

                    q_ref, k_cache_ref, v_cache_ref = _unfused_reference(
                        qkv_orig,
                        positions,
                        out_loc,
                        cos_sin_cache,
                        num_qo_heads,
                        num_kv_heads,
                        head_dim,
                        kv_dtype,
                        num_slots,
                        qw,
                        kw,
                        eps,
                        k_scale,
                        v_scale,
                    )

                    # ---- Test V1 (after unfused QK-Norm + RoPE) ----
                    qkv_v1 = qkv_orig.clone()
                    q1, k1, v1 = qkv_v1.split([qo_dim, kv_dim, kv_dim], dim=-1)
                    if qw is not None:
                        rmsnorm(q1.view(-1, num_qo_heads, head_dim), qw, eps, out=q1.view(-1, num_qo_heads, head_dim))
                    if kw is not None:
                        rmsnorm(k1.view(-1, num_kv_heads, head_dim), kw, eps, out=k1.view(-1, num_kv_heads, head_dim))
                    apply_rope_with_cos_sin_cache_inplace(positions, q1, k1, head_dim, cos_sin_cache)
                    kc_v1 = torch.zeros_like(k_cache_ref)
                    vc_v1 = torch.zeros_like(v_cache_ref)
                    fused_quant_store_kv_triton(
                        k1, v1, kc_v1, vc_v1, out_loc, k_scale=k_scale, v_scale=v_scale
                    )

                    # ---- Test V2 (Triton Q norm+rope + Triton KV norm+rope+quant+store) ----
                    qkv_v2 = qkv_orig.clone()
                    q2, k2, v2 = qkv_v2.split([qo_dim, kv_dim, kv_dim], dim=-1)
                    kc_v2 = torch.zeros_like(k_cache_ref)
                    vc_v2 = torch.zeros_like(v_cache_ref)
                    fused_q_norm_rope_triton(
                        q2, positions, cos_sin_cache, num_qo_heads, head_dim, q_norm_weight=qw, q_eps=eps
                    )
                    fused_kv_norm_rope_store_triton(
                        k2,
                        v2,
                        kc_v2,
                        vc_v2,
                        out_loc,
                        positions,
                        cos_sin_cache,
                        k_norm_weight=kw,
                        k_eps=eps,
                        k_scale=k_scale,
                        v_scale=v_scale,
                    )

                    # ---- Test V3 (single Triton kernel for Q + K + V) ----
                    qkv_v3 = qkv_orig.clone()
                    q3, k3, v3 = qkv_v3.split([qo_dim, kv_dim, kv_dim], dim=-1)
                    kc_v3 = torch.zeros_like(k_cache_ref)
                    vc_v3 = torch.zeros_like(v_cache_ref)
                    fused_qkv_norm_rope_store_triton(
                        q3,
                        k3,
                        v3,
                        kc_v3,
                        vc_v3,
                        out_loc,
                        positions,
                        cos_sin_cache,
                        num_qo_heads=num_qo_heads,
                        q_norm_weight=qw,
                        k_norm_weight=kw,
                        q_eps=eps,
                        k_eps=eps,
                        k_scale=k_scale,
                        v_scale=v_scale,
                    )
                    torch.cuda.synchronize()

                    # Verify V1 exact / near-exact match
                    assert torch.equal(kc_v1[out_loc].view(torch.uint8), k_cache_ref[out_loc].view(torch.uint8)), (
                        f"V1 K mismatch ({kv_dtype}, ks={k_scale}, N={num_tokens})"
                    )
                    assert torch.equal(vc_v1[out_loc].view(torch.uint8), v_cache_ref[out_loc].view(torch.uint8)), (
                        f"V1 V mismatch ({kv_dtype}, vs={v_scale}, N={num_tokens})"
                    )

                    # Verify V2 and V3 match each other bit-for-bit
                    assert torch.equal(q2, q3), f"V2 vs V3 Q mismatch ({kv_dtype}, N={num_tokens})"
                    assert torch.equal(kc_v2.view(torch.uint8), kc_v3.view(torch.uint8)), "V2 vs V3 K mismatch"
                    assert torch.equal(vc_v2.view(torch.uint8), vc_v3.view(torch.uint8)), "V2 vs V3 V mismatch"

                    # Verify V3 vs unfused reference (note: fused stays in FP32 between norm and RoPE,
                    # whereas unfused rounds to BF16 between norm and RoPE; expect cos > 0.99999)
                    q3_v = q3.view(-1, num_qo_heads, head_dim)
                    q_cos = float(F.cosine_similarity(q_ref.float().reshape(-1), q3_v.float().reshape(-1), dim=0))
                    q_max = float((q_ref.float() - q3_v.float()).abs().max().item())
                    assert q_cos > 0.99995 and q_max < 0.06, (
                        f"V3 Q vs ref failed: cos={q_cos}, max={q_max} (N={num_tokens}, norm={has_qk_norm})"
                    )

                    # V is identical (no intermediate BF16 rounding)
                    assert torch.equal(vc_v3[out_loc].view(torch.uint8), v_cache_ref[out_loc].view(torch.uint8)), (
                        f"V3 V vs ref mismatch ({kv_dtype}, vs={v_scale}, N={num_tokens})"
                    )

                    # K comparison (dequantized if FP8)
                    k_ref_f = k_cache_ref[out_loc].float() * (k_scale if kv_dtype == torch.float8_e4m3fn else 1.0)
                    k_v3_f = kc_v3[out_loc].float() * (k_scale if kv_dtype == torch.float8_e4m3fn else 1.0)
                    assert torch.isfinite(k_v3_f).all() and torch.isfinite(vc_v3[out_loc].float()).all()
                    k_cos = float(F.cosine_similarity(k_ref_f.reshape(-1), k_v3_f.reshape(-1), dim=0))
                    assert k_cos > 0.9998, (
                        f"V3 K vs ref failed: cos={k_cos} ({kv_dtype}, ks={k_scale}, N={num_tokens}, norm={has_qk_norm})"
                    )

                    # Untouched slots must remain zero
                    mask_untouched = torch.ones(num_slots, dtype=torch.bool, device=device)
                    mask_untouched[out_loc] = False
                    assert (kc_v3[mask_untouched].view(torch.uint8) == 0).all()
                    assert (vc_v3[mask_untouched].view(torch.uint8) == 0).all()

    print("[PASS] test_fused_kernels_accuracy (V1/V2/V3 x FP8/BF16 x scales x norm/no-norm x sizes)")


def test_fp8_clamping_and_slot_reuse() -> None:
    from minisgl.kernel import (
        fused_kv_norm_rope_store_triton,
        fused_qkv_norm_rope_store_triton,
        fused_quant_store_kv_triton,
    )
    from minisgl.kvcache.mha_pool import FP8_E4M3_MAX
    from minisgl.layers.rotary import RotaryEmbedding

    device = torch.device("cuda:0")
    num_qo_heads, num_kv_heads, head_dim = 32, 8, 128
    qo_dim, kv_dim = num_qo_heads * head_dim, num_kv_heads * head_dim
    num_slots = 64

    with torch.device(device):
        rope = RotaryEmbedding(head_dim, head_dim, 128, base=1000000.0)
    cos_sin_cache = rope._cos_sin_cache

    qkv = torch.randn(4, qo_dim + 2 * kv_dim, device=device, dtype=torch.bfloat16)
    q, k, v = qkv.split([qo_dim, kv_dim, kv_dim], dim=-1)
    # Inject overflow and +/-Inf into K (no k_norm so values reach quantizer) and V
    k[0, 0] = 2000.0
    k[0, 1] = -2000.0
    v[0, 0] = 1500.0
    v[0, 1] = -1500.0
    v[0, 2] = float("inf")
    v[0, 3] = float("-inf")

    positions = torch.tensor([0, 1, 2, 3], dtype=torch.int32, device=device)
    out_loc = torch.tensor([10, 3, 55, 22], dtype=torch.int32, device=device)

    for tag in ("v1", "v2", "v3"):
        kc = torch.zeros((num_slots, num_kv_heads, head_dim), device=device, dtype=torch.float8_e4m3fn)
        vc = torch.zeros_like(kc)
        q_c, k_c, v_c = qkv.clone().split([qo_dim, kv_dim, kv_dim], dim=-1)
        if tag == "v1":
            fused_quant_store_kv_triton(k_c, v_c, kc, vc, out_loc, k_scale=0.5, v_scale=1.0)
        elif tag == "v2":
            fused_kv_norm_rope_store_triton(
                k_c, v_c, kc, vc, out_loc, positions, cos_sin_cache, k_norm_weight=None, k_scale=0.5, v_scale=1.0
            )
        else:
            fused_qkv_norm_rope_store_triton(
                q_c,
                k_c,
                v_c,
                kc,
                vc,
                out_loc,
                positions,
                cos_sin_cache,
                num_qo_heads=num_qo_heads,
                q_norm_weight=None,
                k_norm_weight=None,
                k_scale=0.5,
                v_scale=1.0,
            )
        torch.cuda.synchronize()
        assert torch.isfinite(kc[out_loc].float()).all(), f"{tag}: NaN/Inf in K cache!"
        assert torch.isfinite(vc[out_loc].float()).all(), f"{tag}: NaN/Inf in V cache!"
        assert float(vc[10, 0, 0].float().item()) == FP8_E4M3_MAX
        assert float(vc[10, 0, 1].float().item()) == -FP8_E4M3_MAX
        assert float(vc[10, 0, 2].float().item()) == FP8_E4M3_MAX
        assert float(vc[10, 0, 3].float().item()) == -FP8_E4M3_MAX
        assert float(kc[10, 0, 0].float().item()) == FP8_E4M3_MAX
        assert float(kc[10, 0, 1].float().item()) == -FP8_E4M3_MAX

        # Slot reuse overwrite test
        qkv2 = torch.randn_like(qkv)
        q2, k2, v2 = qkv2.split([qo_dim, kv_dim, kv_dim], dim=-1)
        if tag == "v1":
            fused_quant_store_kv_triton(k2, v2, kc, vc, out_loc, k_scale=1.0, v_scale=1.0)
        elif tag == "v2":
            fused_kv_norm_rope_store_triton(
                k2, v2, kc, vc, out_loc, positions, cos_sin_cache, k_norm_weight=None, k_scale=1.0, v_scale=1.0
            )
        else:
            fused_qkv_norm_rope_store_triton(
                q2,
                k2,
                v2,
                kc,
                vc,
                out_loc,
                positions,
                cos_sin_cache,
                num_qo_heads=num_qo_heads,
                q_norm_weight=None,
                k_norm_weight=None,
                k_scale=1.0,
                v_scale=1.0,
            )
        torch.cuda.synchronize()
        assert torch.isfinite(kc[out_loc].float()).all() and torch.isfinite(vc[out_loc].float()).all()
        assert abs(float(vc[10, 0, 2].float().item())) < FP8_E4M3_MAX

    print("[PASS] test_fp8_clamping_and_slot_reuse")


# ==============================================================================
# Part 2: E2E Model Verification Worker (--model)
# ==============================================================================

DEFAULT_PROMPTS = [
    "Explain in two concise sentences why KV cache memory bandwidth limits LLM decode speed.",
    "What is 17 * 24? Show the arithmetic briefly and give the final number.",
    "Write a Python function to compute the nth Fibonacci number iteratively.",
]


def _run_e2e_worker(args: argparse.Namespace) -> None:
    from minisgl.core import SamplingParams
    from minisgl.llm import LLM

    llm = LLM(
        args.model,
        dtype=torch.bfloat16,
        attention_backend="fi",
        page_size=1,
        memory_ratio=args.memory_ratio,
        max_running_req=max(16, len(DEFAULT_PROMPTS)),
        max_seq_len_override=args.max_seq_len_override,
        cuda_graph_max_bs=args.cuda_graph_max_bs,
        cache_type="naive",
        kv_cache_dtype=args.kv_cache_dtype,
        kv_fusion_mode=args.kv_fusion_mode,
    )

    orig_sample = llm.engine.sampler.sample
    captured_logits: List[torch.Tensor] = []

    def _recording_sample(logits: torch.Tensor, sample_args):
        if len(captured_logits) < 4:
            captured_logits.append(logits.detach().float().cpu())
        return orig_sample(logits, sample_args)

    llm.engine.sampler.sample = _recording_sample  # type: ignore[method-assign]
    sp_single = SamplingParams(temperature=0.0, ignore_eos=False, max_tokens=args.max_tokens)
    single_out = llm.generate([DEFAULT_PROMPTS[0]], [sp_single])[0]

    llm.engine.sampler.sample = orig_sample  # type: ignore[method-assign]
    sp_batch = [
        SamplingParams(temperature=0.0, ignore_eos=False, max_tokens=args.max_tokens)
        for _ in DEFAULT_PROMPTS
    ]
    batch_outs = llm.generate(DEFAULT_PROMPTS, sp_batch)
    llm.shutdown()

    payload = {
        "kv_cache_dtype": str(llm.engine.kv_cache.dtype),
        "kv_fusion_mode": llm.engine.kv_fusion_mode,
        "cuda_graph_max_bs": args.cuda_graph_max_bs,
        "kv_tokens": int(llm.engine.num_pages),
        "single_out": single_out,
        "batch_outs": batch_outs,
    }
    Path(args.worker_out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    torch.save(captured_logits, args.worker_logits_out)


def run_e2e_comparison(args: argparse.Namespace) -> Dict[str, Any]:
    fmode = args.fusion_mode
    with tempfile.TemporaryDirectory(prefix="minisgl_phase2_verify_") as tmpdir:
        tmp = Path(tmpdir)
        configs = [
            ("fp8_unfused_graph", "fp8_e4m3", "unfused", args.cuda_graph_max_bs),
            (f"fp8_{fmode}_eager", "fp8_e4m3", fmode, 0),
            (f"fp8_{fmode}_graph", "fp8_e4m3", fmode, args.cuda_graph_max_bs),
            ("bf16_unfused_graph", "auto", "unfused", args.cuda_graph_max_bs),
            (f"bf16_{fmode}_graph", "auto", fmode, args.cuda_graph_max_bs),
        ]
        results: Dict[str, Dict[str, Any]] = {}
        logits_map: Dict[str, List[torch.Tensor]] = {}

        for tag, kv_dtype, mode, graph_bs in configs:
            out_json = tmp / f"{tag}.json"
            out_pt = tmp / f"{tag}_logits.pt"
            cmd = [
                sys.executable,
                __file__,
                "--_worker",
                "--model",
                args.model,
                "--kv-cache-dtype",
                kv_dtype,
                "--kv-fusion-mode",
                mode,
                "--cuda-graph-max-bs",
                str(graph_bs),
                "--memory-ratio",
                str(args.memory_ratio),
                "--max-seq-len-override",
                str(args.max_seq_len_override),
                "--max-tokens",
                str(args.max_tokens),
                "--worker-out",
                str(out_json),
                "--worker-logits-out",
                str(out_pt),
            ]
            print(f"\n[E2E] Running {tag} (kv_dtype={kv_dtype}, fusion={mode}, graph_bs={graph_bs})...")
            subprocess.run(cmd, check=True)
            results[tag] = json.loads(out_json.read_text(encoding="utf-8"))
            logits_map[tag] = torch.load(out_pt, map_location="cpu", weights_only=True)

        def _compare_pair(tag_a: str, tag_b: str) -> List[Dict[str, Any]]:
            metrics = []
            n_steps = min(len(logits_map[tag_a]), len(logits_map[tag_b]))
            for s in range(n_steps):
                la, lb = logits_map[tag_a][s], logits_map[tag_b][s]
                assert torch.isfinite(la).all() and torch.isfinite(lb).all()
                diff = (la - lb).abs()
                cos = float(F.cosine_similarity(la.reshape(-1), lb.reshape(-1), dim=0))
                top1 = bool(la.argmax(dim=-1).equal(lb.argmax(dim=-1)))
                m = {
                    "step": s,
                    "max_abs_err": float(diff.max().item()),
                    "mean_abs_err": float(diff.mean().item()),
                    "cos_sim": cos,
                    "top1_match": top1,
                }
                metrics.append(m)
                print(
                    f"  [{tag_a} vs {tag_b} | step={s}] max_err={m['max_abs_err']:.5f}, "
                    f"mean_err={m['mean_abs_err']:.6f}, cos={cos:.6f}, top1_match={top1}"
                )
            return metrics

        print("\n=== BF16 Unfused vs FP8 Unfused (Stage 1 Reference) ===")
        bf16_vs_fp8_unfused = _compare_pair("bf16_unfused_graph", "fp8_unfused_graph")
        print("\n=== BF16 Unfused vs FP8 Fused (Stage 2 V3) ===")
        bf16_vs_fp8_fused = _compare_pair("bf16_unfused_graph", f"fp8_{fmode}_graph")
        print("\n=== FP8 Unfused vs FP8 Fused (CUDA Graph) ===")
        fp8_unfused_vs_fused = _compare_pair("fp8_unfused_graph", f"fp8_{fmode}_graph")
        print("\n=== FP8 Fused Eager vs FP8 Fused CUDA Graph ===")
        fp8_eager_vs_graph = _compare_pair(f"fp8_{fmode}_eager", f"fp8_{fmode}_graph")
        print("\n=== BF16 Unfused vs BF16 Fused (CUDA Graph) ===")
        bf16_unfused_vs_fused = _compare_pair("bf16_unfused_graph", f"bf16_{fmode}_graph")

        summary = {
            "model": args.model,
            "fusion_mode": fmode,
            "bf16_vs_fp8_unfused": bf16_vs_fp8_unfused,
            "bf16_vs_fp8_fused": bf16_vs_fp8_fused,
            "fp8_unfused_vs_fused": fp8_unfused_vs_fused,
            "fp8_eager_vs_graph": fp8_eager_vs_graph,
            "bf16_unfused_vs_fused": bf16_unfused_vs_fused,
            "outputs": {tag: results[tag]["batch_outs"] for tag in results},
        }
        if args.out:
            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"\n[INFO] Saved Stage 2 verification report to {out_path}")

        for m in fp8_eager_vs_graph:
            assert m["max_abs_err"] < 1e-3 and m["top1_match"], f"Eager vs Graph mismatch: {m}"
        for m in bf16_unfused_vs_fused:
            assert m["cos_sim"] > 0.999 and m["top1_match"], f"BF16 unfused vs fused mismatch: {m}"
        for m in bf16_vs_fp8_fused:
            assert m["cos_sim"] > 0.995 and m["top1_match"], f"BF16 vs FP8 fused mismatch: {m}"
        for m in fp8_unfused_vs_fused:
            assert m["cos_sim"] > 0.995 and m["top1_match"], f"FP8 unfused vs fused mismatch: {m}"

        return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 2 Triton Fused KV Cache verification suite")
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--fusion-mode", choices=["v1", "v2", "v3"], default="v3")
    parser.add_argument("--cuda-graph-max-bs", type=int, default=16)
    parser.add_argument("--memory-ratio", type=float, default=0.85)
    parser.add_argument("--max-seq-len-override", type=int, default=4096)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--skip-unit", action="store_true")
    parser.add_argument("--out", type=str, default=None)
    # Internal worker flags
    parser.add_argument("--_worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--kv-cache-dtype", choices=["auto", "fp8_e4m3"], default="fp8_e4m3", help=argparse.SUPPRESS)
    parser.add_argument("--kv-fusion-mode", choices=["unfused", "v1", "v2", "v3"], default="unfused", help=argparse.SUPPRESS)
    parser.add_argument("--worker-out", type=str, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--worker-logits-out", type=str, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args._worker:
        _run_e2e_worker(args)
        return 0

    if not args.skip_unit:
        test_fusion_config_switches()
        test_fused_kernels_accuracy()
        test_fp8_clamping_and_slot_reuse()

    summary: Dict[str, Any] = {"unit_passed": not args.skip_unit}
    if args.model:
        summary["e2e"] = run_e2e_comparison(args)

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n[INFO] Saved Stage 2 verification report to {out_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
