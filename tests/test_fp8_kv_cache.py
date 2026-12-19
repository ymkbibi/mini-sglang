"""Stage 1 Verification Suite: Framework-level FP8 E4M3FN KV Cache in mini-sglang.

Covers both fast unit/integration checks (no model download needed) and optional
end-to-end model verification comparing BF16 vs FP8 E4M3FN (capacity, logits error,
eager vs CUDA Graph consistency, greedy text output).

Examples:
  # Fast unit + FlashInferBackend integration tests (runs in seconds on L4)
  uv run --active --no-project python tests/test_fp8_kv_cache.py

  # Full end-to-end verification with Qwen3-4B (or Qwen3-0.6B)
  uv run --active --no-project python tests/test_fp8_kv_cache.py \
      --model /content/models/Qwen3-4B --out /content/runs/stage1_verify.json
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


# ==============================================================================
# Part 1: Fast Unit & FlashInferBackend Integration Tests
# ==============================================================================


def test_parse_args_and_config() -> None:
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

    # Default --kv-cache-dtype auto resolves to model dtype
    sa_auto, _ = parse_args(["--model-path", "dummy", "--dtype", "bfloat16"])
    assert sa_auto.dtype == torch.bfloat16
    assert sa_auto.kv_cache_dtype == torch.bfloat16
    assert sa_auto.kv_cache_k_scale == 1.0
    assert sa_auto.kv_cache_v_scale == 1.0

    # Explicit --kv-cache-dtype fp8_e4m3 + custom scales
    sa_fp8, _ = parse_args(
        [
            "--model-path",
            "dummy",
            "--dtype",
            "bfloat16",
            "--kv-cache-dtype",
            "fp8_e4m3",
            "--kv-cache-k-scale",
            "0.5",
            "--kv-cache-v-scale",
            "2.0",
        ]
    )
    assert sa_fp8.dtype == torch.bfloat16
    assert sa_fp8.kv_cache_dtype == torch.float8_e4m3fn
    assert sa_fp8.kv_cache_k_scale == 0.5
    assert sa_fp8.kv_cache_v_scale == 2.0

    # Invalid scale must fail fast
    for bad_scale in ("0.0", "-1.0", "nan", "inf"):
        try:
            parse_args(
                [
                    "--model-path",
                    "dummy",
                    "--dtype",
                    "bfloat16",
                    "--kv-cache-k-scale",
                    bad_scale,
                ]
            )
            raise AssertionError(f"Expected ValueError for bad scale {bad_scale}")
        except ValueError:
            pass

    # _adjust_config resolves string "fp8_e4m3" and auto-selects "fi"
    fake_model_cfg = SimpleNamespace(is_moe=False)
    with patch.object(EngineConfig, "model_config", new=fake_model_cfg):
        cfg_fp8 = EngineConfig(
            model_path="dummy",
            tp_info=DistributedInfo(0, 1),
            dtype=torch.bfloat16,
            kv_cache_dtype="fp8_e4m3",
            attention_backend="auto",
            page_size=1,
        )
        _adjust_config(cfg_fp8)
        assert cfg_fp8.kv_cache_dtype == torch.float8_e4m3fn
        assert cfg_fp8.attention_backend == "fi"

        # _adjust_config rejects unsupported attention backend with fp8_e4m3
        cfg_bad_backend = EngineConfig(
            model_path="dummy",
            tp_info=DistributedInfo(0, 1),
            dtype=torch.bfloat16,
            kv_cache_dtype="fp8_e4m3",
            attention_backend="fa",
            page_size=1,
        )
        try:
            _adjust_config(cfg_bad_backend)
            raise AssertionError("Expected ValueError for attention_backend='fa' with fp8_e4m3")
        except ValueError:
            pass

        # _adjust_config rejects page_size != 1 with fp8_e4m3
        cfg_bad_page = EngineConfig(
            model_path="dummy",
            tp_info=DistributedInfo(0, 1),
            dtype=torch.bfloat16,
            kv_cache_dtype="fp8_e4m3",
            attention_backend="fi",
            page_size=16,
        )
        try:
            _adjust_config(cfg_bad_page)
            raise AssertionError("Expected ValueError for page_size=16 with fp8_e4m3")
        except ValueError:
            pass

    print("[PASS] test_parse_args_and_config")


def test_mha_kvcache_fp8_store_and_clamping() -> None:
    from minisgl.distributed import set_tp_info
    from minisgl.kvcache.mha_pool import FP8_E4M3_MAX, MHAKVCache, quantize_fp8_e4m3

    try:
        set_tp_info(rank=0, size=1)
    except (AssertionError, RuntimeError):
        pass

    device = torch.device("cuda:0")
    num_layers = 2
    num_kv_heads = 8
    head_dim = 128
    num_pages = 256
    page_size = 1

    bf16_pool = MHAKVCache(
        num_kv_heads=num_kv_heads,
        num_layers=num_layers,
        head_dim=head_dim,
        num_pages=num_pages,
        page_size=page_size,
        dtype=torch.bfloat16,
        device=device,
    )
    fp8_pool = MHAKVCache(
        num_kv_heads=num_kv_heads,
        num_layers=num_layers,
        head_dim=head_dim,
        num_pages=num_pages,
        page_size=page_size,
        dtype=torch.float8_e4m3fn,
        device=device,
        k_scale=(1.0, 0.5),
        v_scale=(1.0, 2.0),
    )

    # 1. Exact 2x memory reduction
    bf16_bytes = bf16_pool._kv_buffer.numel() * bf16_pool._kv_buffer.element_size()
    fp8_bytes = fp8_pool._kv_buffer.numel() * fp8_pool._kv_buffer.element_size()
    assert fp8_pool.dtype == torch.float8_e4m3fn
    assert bf16_bytes == 2 * fp8_bytes, f"Expected 2x bytes, got {bf16_bytes} vs {fp8_bytes}"

    # 2. Dummy (last) page is zeroed
    assert (fp8_pool._kv_buffer.view(torch.uint8)[:, :, -1] == 0).all()

    # 3. Per-layer scales stored accurately
    assert fp8_pool.k_scale(0) == 1.0 and fp8_pool.v_scale(0) == 1.0
    assert fp8_pool.k_scale(1) == 0.5 and fp8_pool.v_scale(1) == 2.0

    # 4. Scattered writes + slot reuse + extreme values/Inf clamping (must stay finite, no NaN)
    torch.manual_seed(123)
    kv_dim = num_kv_heads * head_dim
    out_loc = torch.tensor([17, 3, 200, 42, 99], dtype=torch.int32, device=device)

    for layer_id in range(num_layers):
        # Simulate non-contiguous split from a packed QKV projection
        qkv = torch.randn(len(out_loc), kv_dim * 4, device=device, dtype=torch.bfloat16)
        k = qkv[:, :kv_dim]
        v = qkv[:, kv_dim : kv_dim * 2]
        # Inject extreme overflow & +/-Inf values into token 0 to verify safe saturation
        k[0, 0] = 1000.0
        k[0, 1] = -1000.0
        k[0, 2] = float("inf")
        k[0, 3] = float("-inf")
        v[0, 0] = 2000.0

        fp8_pool.store_kv(k, v, out_loc, layer_id)
        torch.cuda.synchronize()

        k_stored = fp8_pool.k_cache(layer_id)[out_loc, 0]
        v_stored = fp8_pool.v_cache(layer_id)[out_loc, 0]
        assert torch.isfinite(k_stored.float()).all(), "FP8 K cache contains NaN/Inf!"
        assert torch.isfinite(v_stored.float()).all(), "FP8 V cache contains NaN/Inf!"

        k_ref = quantize_fp8_e4m3(k, fp8_pool.k_scale(layer_id)).view(-1, num_kv_heads, head_dim)
        v_ref = quantize_fp8_e4m3(v, fp8_pool.v_scale(layer_id)).view(-1, num_kv_heads, head_dim)
        assert torch.equal(k_stored.view(torch.uint8), k_ref.view(torch.uint8))
        assert torch.equal(v_stored.view(torch.uint8), v_ref.view(torch.uint8))
        assert float(k_stored[0, 0, 0].float().item()) == FP8_E4M3_MAX
        assert float(k_stored[0, 0, 1].float().item()) == -FP8_E4M3_MAX
        assert float(k_stored[0, 0, 2].float().item()) == FP8_E4M3_MAX
        assert float(k_stored[0, 0, 3].float().item()) == -FP8_E4M3_MAX

    # 5. Overwrite/reuse the same slots with new data
    k_new = torch.randn(len(out_loc), kv_dim, device=device, dtype=torch.bfloat16)
    v_new = torch.randn(len(out_loc), kv_dim, device=device, dtype=torch.bfloat16)
    fp8_pool.store_kv(k_new, v_new, out_loc, layer_id=0)
    torch.cuda.synchronize()
    k_ref_new = quantize_fp8_e4m3(k_new, 1.0).view(-1, num_kv_heads, head_dim)
    assert torch.equal(
        fp8_pool.k_cache(0)[out_loc, 0].view(torch.uint8), k_ref_new.view(torch.uint8)
    )

    print("[PASS] test_mha_kvcache_fp8_store_and_clamping")


def test_flashinfer_backend_fp8_integration() -> None:
    """Exercise FlashInferBackend directly with MHAKVCache for prefill, decode, and CUDA Graph."""
    import minisgl.core as core
    from minisgl.attention.fi import FIMetadata, FlashInferBackend
    from minisgl.core import Batch, Context, Req
    from minisgl.distributed import set_tp_info
    from minisgl.kvcache.mha_pool import MHAKVCache
    from minisgl.models.config import ModelConfig, RotaryConfig

    try:
        set_tp_info(rank=0, size=1)
    except (AssertionError, RuntimeError):
        pass

    device = torch.device("cuda:0")
    model_cfg = ModelConfig(
        num_layers=2,
        num_qo_heads=32,
        num_kv_heads=8,
        head_dim=128,
        hidden_size=2560,
        vocab_size=1024,
        intermediate_size=5120,
        rms_norm_eps=1e-6,
        rotary_config=RotaryConfig(
            head_dim=128, rotary_dim=128, max_position=4096, base=1000000.0, scaling=None
        ),
        hidden_act="silu",
        tie_word_embeddings=True,
        num_experts=0,
        num_experts_per_tok=0,
        moe_intermediate_size=0,
        norm_topk_prob=False,
        model_type="qwen3",
        architectures=["Qwen3ForCausalLM"],
    )

    seq_lens = [37, 128, 64, 192]
    bs = len(seq_lens)
    total_prefill = sum(seq_lens)
    total_pages = 1024
    kv_dim = model_cfg.num_kv_heads * model_cfg.head_dim

    torch.manual_seed(42)
    perm = torch.randperm(total_pages - 1, device=device, dtype=torch.int32)
    q_prefill = torch.randn(
        total_prefill, model_cfg.num_qo_heads, model_cfg.head_dim, device=device, dtype=torch.bfloat16
    )
    k_prefill = torch.randn(total_prefill, kv_dim, device=device, dtype=torch.bfloat16)
    v_prefill = torch.randn(total_prefill, kv_dim, device=device, dtype=torch.bfloat16)
    q_decode = torch.randn(
        bs, model_cfg.num_qo_heads, model_cfg.head_dim, device=device, dtype=torch.bfloat16
    )
    k_decode = torch.randn(bs, kv_dim, device=device, dtype=torch.bfloat16)
    v_decode = torch.randn(bs, kv_dim, device=device, dtype=torch.bfloat16)

    def _run_backend(
        kv_dtype: torch.dtype, k_scale: float, v_scale: float, test_graph: bool = False
    ):
        ctx = Context(page_size=1, dtype=torch.bfloat16)
        core._GLOBAL_CTX = ctx
        ctx.kv_cache = MHAKVCache(
            num_kv_heads=model_cfg.num_kv_heads,
            num_layers=model_cfg.num_layers,
            head_dim=model_cfg.head_dim,
            num_pages=total_pages,
            page_size=1,
            dtype=kv_dtype,
            device=device,
            k_scale=(k_scale, k_scale),
            v_scale=(v_scale, v_scale),
        )
        ctx.page_table = torch.zeros((bs + 1, 512), dtype=torch.int32, device=device)
        backend = FlashInferBackend(model_cfg)

        # Build prefill batch & populate page_table
        reqs: List[Req] = []
        offset = 0
        for i, slen in enumerate(seq_lens):
            slots = perm[offset : offset + slen]
            ctx.page_table[i, :slen] = slots
            offset += slen
            reqs.append(
                Req(
                    input_ids=torch.zeros(slen, dtype=torch.int32),
                    table_idx=i,
                    cached_len=0,
                    output_len=4,
                    uid=i,
                    sampling_params=None,  # type: ignore
                    cache_handle=None,  # type: ignore
                )
            )
        prefill_batch = Batch(reqs=reqs, phase="prefill")
        prefill_batch.padded_reqs = reqs
        prefill_batch.out_loc = perm[:total_prefill]
        backend.prepare_metadata(prefill_batch)
        assert isinstance(prefill_batch.attn_metadata, FIMetadata)
        assert prefill_batch.attn_metadata.q_dtype == torch.bfloat16
        assert prefill_batch.attn_metadata.kv_dtype == kv_dtype

        out_prefill = backend.forward(q_prefill, k_prefill, v_prefill, layer_id=0, batch=prefill_batch)

        # Advance requests by 1 decode token on the SAME pool
        new_slots = perm[total_prefill : total_prefill + bs]
        for i, req in enumerate(reqs):
            req.complete_one()
            ctx.page_table[i, req.cached_len] = new_slots[i]

        decode_batch = Batch(reqs=reqs, phase="decode")
        decode_batch.padded_reqs = reqs
        decode_batch.out_loc = new_slots
        backend.prepare_metadata(decode_batch)
        assert isinstance(decode_batch.attn_metadata, FIMetadata)
        assert decode_batch.attn_metadata.q_dtype == torch.bfloat16
        assert decode_batch.attn_metadata.kv_dtype == kv_dtype

        out_decode_eager = backend.forward(q_decode, k_decode, v_decode, layer_id=0, batch=decode_batch)

        out_decode_graph = None
        if test_graph:
            backend.init_capture_graph(max_seq_len=512, bs_list=[bs])
            dummy_req = Req(
                input_ids=torch.zeros(1, dtype=torch.int32),
                table_idx=bs,
                cached_len=0,
                output_len=1,
                uid=-1,
                sampling_params=None,  # type: ignore
                cache_handle=None,  # type: ignore
            )
            ctx.page_table[bs].fill_(total_pages - 1)

            cap_batch = Batch(reqs=[dummy_req] * bs, phase="decode")
            cap_batch.padded_reqs = cap_batch.reqs
            q_buf = torch.zeros_like(q_decode)
            k_buf = torch.zeros_like(k_decode)
            v_buf = torch.zeros_like(v_decode)
            out_loc_buf = torch.full((bs,), total_pages - 1, dtype=torch.int32, device=device)
            cap_batch.out_loc = out_loc_buf

            torch.cuda.synchronize()
            stream = torch.cuda.Stream()
            with torch.cuda.stream(stream):
                backend.prepare_for_capture(cap_batch)
                _ = backend.forward(q_buf, k_buf, v_buf, layer_id=0, batch=cap_batch)
                stream.synchronize()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, stream=stream):
                    out_buf = backend.forward(q_buf, k_buf, v_buf, layer_id=0, batch=cap_batch)

                # Replay using the real decode batch metadata & inputs
                q_buf.copy_(q_decode)
                k_buf.copy_(k_decode)
                v_buf.copy_(v_decode)
                out_loc_buf.copy_(new_slots)

                replay_batch = Batch(reqs=reqs, phase="decode")
                replay_batch.padded_reqs = reqs
                replay_batch.out_loc = new_slots
                backend.prepare_metadata(replay_batch)
                backend.prepare_for_replay(replay_batch)
                g.replay()
                stream.synchronize()
                out_decode_graph = out_buf.clone()

        torch.cuda.synchronize()
        core._GLOBAL_CTX = None
        return out_prefill, out_decode_eager, out_decode_graph

    ref_p, ref_d, _ = _run_backend(torch.bfloat16, 1.0, 1.0, test_graph=False)
    fp8_p, fp8_d, fp8_g = _run_backend(torch.float8_e4m3fn, 0.5, 2.0, test_graph=True)

    cos_p = float(F.cosine_similarity(ref_p.float().reshape(-1), fp8_p.float().reshape(-1), dim=0))
    cos_d = float(F.cosine_similarity(ref_d.float().reshape(-1), fp8_d.float().reshape(-1), dim=0))
    graph_diff = float((fp8_d.float() - fp8_g.float()).abs().max().item())

    assert cos_p > 0.99, f"FP8 prefill cosine similarity too low: {cos_p}"
    assert cos_d > 0.99, f"FP8 decode cosine similarity too low: {cos_d}"
    assert graph_diff < 1e-3, f"FP8 CUDA graph vs eager max diff too high: {graph_diff}"
    print(
        f"[PASS] test_flashinfer_backend_fp8_integration "
        f"(prefill cos={cos_p:.6f}, decode cos={cos_d:.6f}, graph_max_diff={graph_diff:.6f})"
    )


# ==============================================================================
# Part 2: Subprocess Worker for End-to-End Model Verification (--model)
# ==============================================================================

DEFAULT_PROMPTS = [
    "Explain in two concise sentences why KV cache memory bandwidth limits LLM decode speed.",
    "What is 17 * 24? Show the arithmetic briefly and give the final number.",
    "Write a Python function to compute the nth Fibonacci number iteratively.",
]


def _run_e2e_worker(args: argparse.Namespace) -> None:
    from minisgl.core import SamplingParams
    from minisgl.llm import LLM

    llm_kwargs: Dict[str, Any] = {
        "attention_backend": "fi",
        "page_size": 1,
        "memory_ratio": args.memory_ratio,
        "max_running_req": max(16, len(DEFAULT_PROMPTS)),
        "max_seq_len_override": args.max_seq_len_override,
        "cuda_graph_max_bs": args.cuda_graph_max_bs,
        "cache_type": "naive",
        "kv_cache_dtype": args.kv_cache_dtype,
        "kv_cache_k_scale": args.kv_cache_k_scale,
        "kv_cache_v_scale": args.kv_cache_v_scale,
    }
    llm = LLM(args.model, dtype=torch.bfloat16, **llm_kwargs)

    kv_tokens = int(llm.engine.num_pages)
    kv_bytes = int(
        llm.engine.kv_cache._kv_buffer.numel() * llm.engine.kv_cache._kv_buffer.element_size()
    )
    kv_dtype_str = str(llm.engine.kv_cache.dtype)

    # Capture per-step logits via a lightweight wrapper around sampler.sample
    orig_sample = llm.engine.sampler.sample
    captured_logits: List[torch.Tensor] = []

    def _recording_sample(logits: torch.Tensor, sample_args):
        if len(captured_logits) < 4:  # capture prefill + first 3 decode steps
            captured_logits.append(logits.detach().float().cpu())
        return orig_sample(logits, sample_args)

    llm.engine.sampler.sample = _recording_sample  # type: ignore[method-assign]

    # Single-prompt logits check (prefill + first few decode steps)
    sp_single = SamplingParams(temperature=0.0, ignore_eos=False, max_tokens=args.max_tokens)
    single_out = llm.generate([DEFAULT_PROMPTS[0]], [sp_single])[0]

    # Restore sampler and run batched greedy generation
    llm.engine.sampler.sample = orig_sample  # type: ignore[method-assign]
    sp_batch = [
        SamplingParams(temperature=0.0, ignore_eos=False, max_tokens=args.max_tokens)
        for _ in DEFAULT_PROMPTS
    ]
    batch_outs = llm.generate(DEFAULT_PROMPTS, sp_batch)
    llm.shutdown()

    payload = {
        "kv_cache_dtype": kv_dtype_str,
        "cuda_graph_max_bs": args.cuda_graph_max_bs,
        "kv_tokens": kv_tokens,
        "kv_bytes": kv_bytes,
        "single_out": single_out,
        "batch_outs": batch_outs,
    }
    Path(args.worker_out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    torch.save(captured_logits, args.worker_logits_out)


def run_e2e_comparison(args: argparse.Namespace) -> Dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="minisgl_fp8_verify_") as tmpdir:
        tmp = Path(tmpdir)
        configs = [
            ("bf16_graph", "auto", args.cuda_graph_max_bs),
            ("fp8_eager", "fp8_e4m3", 0),
            ("fp8_graph", "fp8_e4m3", args.cuda_graph_max_bs),
        ]
        results: Dict[str, Dict[str, Any]] = {}
        logits_map: Dict[str, List[torch.Tensor]] = {}

        for tag, kv_dtype, graph_bs in configs:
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
                "--kv-cache-k-scale",
                str(args.kv_cache_k_scale),
                "--kv-cache-v-scale",
                str(args.kv_cache_v_scale),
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
            print(f"\n[E2E] Running {tag} (kv_dtype={kv_dtype}, cuda_graph_max_bs={graph_bs})...")
            subprocess.run(cmd, check=True)
            results[tag] = json.loads(out_json.read_text(encoding="utf-8"))
            logits_map[tag] = torch.load(out_pt, map_location="cpu", weights_only=True)

        bf16_tokens = results["bf16_graph"]["kv_tokens"]
        fp8_tokens = results["fp8_graph"]["kv_tokens"]
        cap_ratio = fp8_tokens / bf16_tokens
        print(
            f"\n[CAPACITY] BF16={bf16_tokens:,} tokens ({results['bf16_graph']['kv_bytes'] / (1 << 30):.2f} GiB) | "
            f"FP8={fp8_tokens:,} tokens ({results['fp8_graph']['kv_bytes'] / (1 << 30):.2f} GiB) | "
            f"ratio={cap_ratio:.3f}x"
        )
        assert cap_ratio > 1.9, f"Expected ~2x KV token capacity, got {cap_ratio:.3f}x"

        # Compare logits: BF16 vs FP8 (prefill step 0 & decode steps 1..3) and FP8 eager vs FP8 graph
        step_metrics: List[Dict[str, Any]] = []
        n_steps = min(
            len(logits_map["bf16_graph"]),
            len(logits_map["fp8_eager"]),
            len(logits_map["fp8_graph"]),
        )
        for s in range(n_steps):
            l_bf16 = logits_map["bf16_graph"][s]
            l_fp8_e = logits_map["fp8_eager"][s]
            l_fp8_g = logits_map["fp8_graph"][s]
            assert torch.isfinite(l_fp8_e).all() and torch.isfinite(l_fp8_g).all()

            diff_bf16_fp8 = (l_bf16 - l_fp8_g).abs()
            cos_bf16_fp8 = float(
                F.cosine_similarity(l_bf16.reshape(-1), l_fp8_g.reshape(-1), dim=0)
            )
            top1_match = bool(l_bf16.argmax(dim=-1).equal(l_fp8_g.argmax(dim=-1)))

            diff_eager_graph = (l_fp8_e - l_fp8_g).abs()
            eg_max = float(diff_eager_graph.max().item())
            eg_top1_match = bool(l_fp8_e.argmax(dim=-1).equal(l_fp8_g.argmax(dim=-1)))

            m = {
                "step": s,
                "bf16_vs_fp8_max_abs_err": float(diff_bf16_fp8.max().item()),
                "bf16_vs_fp8_mean_abs_err": float(diff_bf16_fp8.mean().item()),
                "bf16_vs_fp8_cos_sim": cos_bf16_fp8,
                "bf16_vs_fp8_top1_match": top1_match,
                "fp8_eager_vs_graph_max_abs_err": eg_max,
                "fp8_eager_vs_graph_top1_match": eg_top1_match,
            }
            step_metrics.append(m)
            print(
                f"[LOGITS step={s}] BF16 vs FP8: max_err={m['bf16_vs_fp8_max_abs_err']:.4f}, "
                f"mean_err={m['bf16_vs_fp8_mean_abs_err']:.5f}, cos={cos_bf16_fp8:.6f}, "
                f"top1_match={top1_match} | FP8 eager vs graph max_err={eg_max:.5f}"
            )

        # Print side-by-side greedy outputs
        print("\n================ Greedy Output Comparison ================")
        for idx, prompt in enumerate(DEFAULT_PROMPTS):
            t_bf16 = results["bf16_graph"]["batch_outs"][idx]["text"]
            t_fp8_e = results["fp8_eager"]["batch_outs"][idx]["text"]
            t_fp8_g = results["fp8_graph"]["batch_outs"][idx]["text"]
            print(f"\n--- Prompt {idx}: {prompt}")
            print(f"[BF16      ]: {t_bf16!r}")
            print(f"[FP8 eager ]: {t_fp8_e!r}")
            print(f"[FP8 graph ]: {t_fp8_g!r}")

        summary = {
            "model": args.model,
            "k_scale": args.kv_cache_k_scale,
            "v_scale": args.kv_cache_v_scale,
            "capacity": {
                "bf16_tokens": bf16_tokens,
                "fp8_tokens": fp8_tokens,
                "ratio": cap_ratio,
            },
            "step_logits_metrics": step_metrics,
            "outputs": {
                tag: results[tag]["batch_outs"] for tag in ("bf16_graph", "fp8_eager", "fp8_graph")
            },
        }
        return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 1 FP8 KV Cache verification suite")
    parser.add_argument("--model", type=str, default=None, help="Optional model path for E2E check")
    parser.add_argument("--kv-cache-dtype", choices=["auto", "fp8_e4m3"], default="fp8_e4m3")
    parser.add_argument("--kv-cache-k-scale", type=float, default=1.0)
    parser.add_argument("--kv-cache-v-scale", type=float, default=1.0)
    parser.add_argument("--cuda-graph-max-bs", type=int, default=16)
    parser.add_argument("--memory-ratio", type=float, default=0.85)
    parser.add_argument("--max-seq-len-override", type=int, default=4096)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--skip-unit", action="store_true")
    parser.add_argument("--out", type=str, default=None, help="Optional JSON summary output path")
    # Internal subprocess worker flags
    parser.add_argument("--_worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--worker-out", type=str, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--worker-logits-out", type=str, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args._worker:
        _run_e2e_worker(args)
        return 0

    if not args.skip_unit:
        test_parse_args_and_config()
        test_mha_kvcache_fp8_store_and_clamping()
        test_flashinfer_backend_fp8_integration()

    summary: Dict[str, Any] = {"unit_passed": not args.skip_unit}
    if args.model:
        summary["e2e"] = run_e2e_comparison(args)

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n[INFO] Saved Stage 1 verification report to {out_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
