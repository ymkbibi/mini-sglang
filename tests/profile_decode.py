"""Phase 0 Decode Profiler for mini-sglang on L4 (FlashInfer, page_size=1).

Runs a steady-state workload with warmup excluded from profiling so we can
inspect per-layer kernel breakdown (q_norm, k_norm, rotary, store_cache,
FlashInfer attention, GEMM).

Two profiling modes:
  1. Nsight Systems (default, recommended):
       nsys profile \
         --trace=cuda,nvtx \
         --sample=none \
         --cpuctxsw=none \
         --capture-range=cudaProfilerApi \
         --capture-range-end=stop \
         -o /content/runs/profile_bf16 \
         uv run --active --no-project python tests/profile_decode.py \
           --model /content/models/Qwen3-4B --batch-size 16 --prompt-len 1024 --decode-steps 32

  2. PyTorch Profiler fallback (if nsys is restricted on Colab):
       uv run --active --no-project python tests/profile_decode.py \
         --model /content/models/Qwen3-4B --batch-size 16 --prompt-len 1024 --decode-steps 32 \
         --torch-profiler --out-dir /content/runs/profile_bf16
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import torch


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile steady-state decode in mini-sglang")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-4B")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--prompt-len", type=int, default=1024)
    parser.add_argument("--decode-steps", type=int, default=32)
    parser.add_argument("--cuda-graph-max-bs", type=int, default=64)
    parser.add_argument("--memory-ratio", type=float, default=0.85)
    parser.add_argument("--max-seq-len-override", type=int, default=4096)
    parser.add_argument("--kv-cache-dtype", choices=["auto", "fp8_e4m3"], default="auto")
    parser.add_argument("--kv-cache-k-scale", type=float, default=1.0)
    parser.add_argument("--kv-cache-v-scale", type=float, default=1.0)
    parser.add_argument(
        "--kv-fusion-mode", choices=["unfused", "v1", "v2", "v3"], default="unfused"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--torch-profiler",
        action="store_true",
        help="Use torch.profiler and export Chrome trace + kernel table instead of cudaProfilerApi",
    )
    parser.add_argument("--out-dir", type=str, default="/content/runs/profile_decode")
    args = parser.parse_args()

    from minisgl.core import SamplingParams
    from minisgl.llm import LLM

    rng = random.Random(args.seed)
    llm = LLM(
        args.model,
        dtype=torch.bfloat16,
        attention_backend="fi",
        page_size=1,
        memory_ratio=args.memory_ratio,
        max_running_req=max(64, args.batch_size),
        max_seq_len_override=args.max_seq_len_override,
        cuda_graph_max_bs=args.cuda_graph_max_bs,
        cache_type="naive",
        kv_cache_dtype=args.kv_cache_dtype,
        kv_cache_k_scale=args.kv_cache_k_scale,
        kv_cache_v_scale=args.kv_cache_v_scale,
        kv_fusion_mode=args.kv_fusion_mode,
    )

    # Warmup: trigger JIT compilations and CUDA graph replay paths
    warm_prompts = [[rng.randint(100, 30000) for _ in range(64)] for _ in range(args.batch_size)]
    warm_sp = [SamplingParams(temperature=0.0, ignore_eos=True, max_tokens=4)] * args.batch_size
    llm.generate(warm_prompts, warm_sp)
    torch.cuda.synchronize()

    # Profiled workload
    prompts = [
        [rng.randint(100, 30000) for _ in range(args.prompt_len)] for _ in range(args.batch_size)
    ]
    sp = [
        SamplingParams(temperature=0.0, ignore_eos=True, max_tokens=args.decode_steps)
    ] * args.batch_size

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.torch_profiler:
        from torch.profiler import ProfilerActivity, profile

        with profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
            record_shapes=False,
            with_stack=False,
        ) as prof:
            llm.generate(prompts, sp)
            torch.cuda.synchronize()

        table = prof.key_averages().table(sort_by="cuda_time_total", row_limit=40)
        print("\n================ Top 40 CUDA Kernels (torch.profiler) ================\n")
        print(table)
        (out_dir / "torch_profiler_table.txt").write_text(table, encoding="utf-8")
        trace_path = out_dir / "torch_profiler_trace.json"
        prof.export_chrome_trace(str(trace_path))
        print(f"[INFO] Exported Chrome trace to {trace_path}")
    else:
        torch.cuda.synchronize()
        torch.cuda.profiler.start()
        torch.cuda.nvtx.range_push(
            f"minisgl_bs{args.batch_size}_in{args.prompt_len}_dec{args.decode_steps}"
        )
        llm.generate(prompts, sp)
        torch.cuda.nvtx.range_pop()
        torch.cuda.synchronize()
        torch.cuda.profiler.stop()
        print("[INFO] Completed cudaProfilerApi capture window.")

    llm.shutdown()


if __name__ == "__main__":
    main()
