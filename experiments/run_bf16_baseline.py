"""Phase 0 BF16 Baseline Benchmark for mini-sglang on L4 (FlashInfer, page_size=1).

Replaces benchmark/offline/bench.py (which hardcodes page_size=256 and fails with
FlashInferBackend's page_size=1 constraint). Supports both offline throughput
measurement and online TTFT/TPOT measurement, and writes structured artifacts:
  - manifest.json (commit, GPU, versions, timestamp, seed)
  - config.json   (benchmark parameters)
  - metrics.json  (per-repeat measurements + mean/std + KV pool capacity)

Examples:
  # Offline smoke (Qwen3-0.6B)
  uv run --active --no-project python experiments/run_bf16_baseline.py \
      --mode offline --model Qwen/Qwen3-0.6B --num-reqs 8 --input-len 256 --output-len 64 \
      --cuda-graph-max-bs 0 --repeats 1 --run-dir /content/runs/smoke_0.6b

  # Offline baseline (Qwen3-4B)
  uv run --active --no-project python experiments/run_bf16_baseline.py \
      --mode offline --model /content/models/Qwen3-4B --num-reqs 32 --input-len 1024 \
      --output-len 256 --cuda-graph-max-bs 64 --repeats 3 --run-dir /content/runs/bf16_4b_off

  # Online TTFT/TPOT baseline (requires `python -m minisgl --attn fi --port 1919` running)
  uv run --active --no-project python experiments/run_bf16_baseline.py \
      --mode online --port 1919 --num-reqs 32 --input-len 1024 --output-len 256 \
      --repeats 3 --run-dir /content/runs/bf16_4b_on
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import statistics
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import torch


def get_source_commit() -> str:
    commit_file = Path("/content/SOURCE_COMMIT")
    if commit_file.exists():
        return commit_file.read_text(encoding="utf-8").strip()
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL)
            .decode("utf-8")
            .strip()
        )
    except Exception:
        return "unknown"


def percentile(values: List[float], p: float) -> float:
    if not values:
        return 0.0
    xs = sorted(values)
    k = (len(xs) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(xs) - 1)
    if f == c:
        return xs[f]
    return xs[f] + (xs[c] - xs[f]) * (k - f)


def summarize_series(vals: List[float]) -> Dict[str, float]:
    return {
        "mean": statistics.mean(vals),
        "std": statistics.stdev(vals) if len(vals) > 1 else 0.0,
        "min": min(vals),
        "max": max(vals),
    }


def write_run_artifacts(
    run_dir: Path,
    args: argparse.Namespace,
    metrics: Dict[str, Any],
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    cc = list(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else []

    manifest = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source_commit": get_source_commit(),
        "gpu": gpu_name,
        "compute_capability": cc,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "seed": args.seed,
        "env": {
            "MINISGL_DISABLE_OVERLAP_SCHEDULING": os.environ.get(
                "MINISGL_DISABLE_OVERLAP_SCHEDULING", ""
            ),
            "FLASHINFER_USE_TENSOR_CORES": os.environ.get("FLASHINFER_USE_TENSOR_CORES", ""),
        },
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (run_dir / "config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"[INFO] Wrote manifest.json, config.json, metrics.json to {run_dir}")


def run_offline(args: argparse.Namespace) -> Dict[str, Any]:
    from minisgl.core import SamplingParams
    from minisgl.llm import LLM

    random.seed(args.seed)
    t_init_start = time.perf_counter()
    llm_kwargs: Dict[str, Any] = {
        "attention_backend": "fi",
        "page_size": 1,
        "memory_ratio": args.memory_ratio,
        "max_running_req": max(args.num_reqs, args.max_running_req),
        "max_extend_tokens": args.max_prefill_length,
        "cuda_graph_max_bs": args.cuda_graph_max_bs,
        "cache_type": args.cache_type,
        "kv_cache_dtype": args.kv_cache_dtype,
        "kv_cache_k_scale": args.kv_cache_k_scale,
        "kv_cache_v_scale": args.kv_cache_v_scale,
        "kv_fusion_mode": args.kv_fusion_mode,
    }
    if args.max_seq_len_override is not None:
        llm_kwargs["max_seq_len_override"] = args.max_seq_len_override
    if args.num_pages is not None:
        llm_kwargs["num_page_override"] = args.num_pages

    llm = LLM(args.model, dtype=torch.bfloat16, **llm_kwargs)
    init_time_s = time.perf_counter() - t_init_start

    kv_tokens = int(llm.engine.num_pages)
    kv_bytes = int(llm.engine.kv_cache._kv_buffer.numel() * llm.engine.kv_cache._kv_buffer.element_size())
    kv_dtype_str = str(llm.engine.kv_cache.dtype)

    # Warmup (excluded from steady-state measurements)
    t_warm_start = time.perf_counter()
    llm.generate(
        [[100, 101, 102, 103]],
        SamplingParams(temperature=0.0, ignore_eos=True, max_tokens=8),
    )
    torch.cuda.synchronize()
    warmup_time_s = time.perf_counter() - t_warm_start

    repeat_records = []
    for r in range(args.repeats):
        rng = random.Random(args.seed + r)
        # Avoid prefix sharing between requests by giving each prompt unique random token IDs
        prompts = [
            [rng.randint(100, 30000) for _ in range(args.input_len)] for _ in range(args.num_reqs)
        ]
        sampling_params = [
            SamplingParams(temperature=0.0, ignore_eos=True, max_tokens=args.output_len)
            for _ in range(args.num_reqs)
        ]

        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        outputs = llm.generate(prompts, sampling_params)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0

        total_out_tokens = sum(len(o["token_ids"]) for o in outputs)
        total_in_tokens = args.num_reqs * args.input_len
        out_tps = total_out_tokens / elapsed
        total_tps = (total_in_tokens + total_out_tokens) / elapsed
        peak_mem_gb = torch.cuda.max_memory_allocated() / (1 << 30)

        rec = {
            "repeat": r,
            "elapsed_s": elapsed,
            "total_input_tokens": total_in_tokens,
            "total_output_tokens": total_out_tokens,
            "output_tokens_per_s": out_tps,
            "total_tokens_per_s": total_tps,
            "peak_allocated_gb": peak_mem_gb,
        }
        repeat_records.append(rec)
        print(
            f"[Repeat {r + 1}/{args.repeats}] "
            f"out={total_out_tokens} tok | time={elapsed:.3f}s | "
            f"output_tps={out_tps:.2f} tok/s | peak_mem={peak_mem_gb:.2f} GiB"
        )

    llm.shutdown()

    return {
        "mode": "offline",
        "init_time_s": init_time_s,
        "warmup_time_s": warmup_time_s,
        "kv_cache_dtype": kv_dtype_str,
        "kv_fusion_mode": llm.engine.kv_fusion_mode,
        "kv_cache_tokens": kv_tokens,
        "kv_cache_gib": kv_bytes / (1 << 30),
        "summary": {
            "elapsed_s": summarize_series([x["elapsed_s"] for x in repeat_records]),
            "output_tokens_per_s": summarize_series(
                [x["output_tokens_per_s"] for x in repeat_records]
            ),
            "total_tokens_per_s": summarize_series(
                [x["total_tokens_per_s"] for x in repeat_records]
            ),
        },
        "repeats": repeat_records,
    }


async def run_online_async(args: argparse.Namespace) -> Dict[str, Any]:
    from minisgl.benchmark.client import benchmark_one, benchmark_one_batch, generate_prompt, get_model_name
    from openai import AsyncOpenAI as OpenAI
    from transformers import AutoTokenizer

    async with OpenAI(base_url=f"http://127.0.0.1:{args.port}/v1", api_key="dummy") as client:
        model_id = await get_model_name(client)
        tokenizer = AutoTokenizer.from_pretrained(model_id)

        # Warmup
        t_warm_start = time.perf_counter()
        warm_msg = generate_prompt(tokenizer, 64)
        await benchmark_one(client, warm_msg, 8, model_id, pbar=False)
        warmup_time_s = time.perf_counter() - t_warm_start

        repeat_records = []
        for r in range(args.repeats):
            random.seed(args.seed + r)
            msgs = [generate_prompt(tokenizer, args.input_len) for _ in range(args.num_reqs)]
            out_lens = [args.output_len] * args.num_reqs

            t0 = time.perf_counter()
            results = await benchmark_one_batch(client, msgs, out_lens, model_id)
            elapsed = time.perf_counter() - t0

            ttfts_ms: List[float] = []
            tpots_ms: List[float] = []
            total_out_tokens = 0
            for res in results:
                tics = res.tics
                if len(tics) >= 2:
                    ttfts_ms.append((tics[1] - tics[0]) * 1000.0)
                if len(tics) >= 3:
                    decode_tokens = len(tics) - 2
                    tpots_ms.append(((tics[-1] - tics[1]) / decode_tokens) * 1000.0)
                total_out_tokens += max(0, len(tics) - 1)

            out_tps = total_out_tokens / elapsed if elapsed > 0 else 0.0
            rec = {
                "repeat": r,
                "elapsed_s": elapsed,
                "total_output_tokens": total_out_tokens,
                "output_tokens_per_s": out_tps,
                "ttft_ms_p50": percentile(ttfts_ms, 50),
                "ttft_ms_p90": percentile(ttfts_ms, 90),
                "ttft_ms_p99": percentile(ttfts_ms, 99),
                "tpot_ms_p50": percentile(tpots_ms, 50),
                "tpot_ms_p90": percentile(tpots_ms, 90),
                "tpot_ms_p99": percentile(tpots_ms, 99),
            }
            repeat_records.append(rec)
            print(
                f"[Repeat {r + 1}/{args.repeats}] "
                f"out_tps={out_tps:.2f} tok/s | "
                f"TTFT P50/P99={rec['ttft_ms_p50']:.1f}/{rec['ttft_ms_p99']:.1f} ms | "
                f"TPOT P50/P99={rec['tpot_ms_p50']:.2f}/{rec['tpot_ms_p99']:.2f} ms"
            )

    return {
        "mode": "online",
        "server_model": model_id,
        "warmup_time_s": warmup_time_s,
        "summary": {
            "output_tokens_per_s": summarize_series(
                [x["output_tokens_per_s"] for x in repeat_records]
            ),
            "ttft_ms_p50": summarize_series([x["ttft_ms_p50"] for x in repeat_records]),
            "tpot_ms_p50": summarize_series([x["tpot_ms_p50"] for x in repeat_records]),
        },
        "repeats": repeat_records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 0 BF16 baseline runner for mini-sglang")
    parser.add_argument("--mode", choices=["offline", "online"], default="offline")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-4B")
    parser.add_argument("--port", type=int, default=1919)
    parser.add_argument("--num-reqs", type=int, default=32)
    parser.add_argument("--input-len", type=int, default=1024)
    parser.add_argument("--output-len", type=int, default=256)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--memory-ratio", type=float, default=0.9)
    parser.add_argument("--cuda-graph-max-bs", type=int, default=64)
    parser.add_argument("--max-running-req", type=int, default=256)
    parser.add_argument("--max-prefill-length", type=int, default=8192)
    parser.add_argument("--max-seq-len-override", type=int, default=4096)
    parser.add_argument("--num-pages", type=int, default=None)
    parser.add_argument("--cache-type", choices=["radix", "naive"], default="naive")
    parser.add_argument("--kv-cache-dtype", choices=["auto", "fp8_e4m3"], default="auto")
    parser.add_argument("--kv-cache-k-scale", type=float, default=1.0)
    parser.add_argument("--kv-cache-v-scale", type=float, default=1.0)
    parser.add_argument(
        "--kv-fusion-mode", choices=["unfused", "v1", "v2", "v3"], default="unfused"
    )
    parser.add_argument("--run-dir", type=str, default="/content/runs/bf16_baseline")
    args = parser.parse_args()

    if args.mode == "offline":
        metrics = run_offline(args)
    else:
        metrics = asyncio.run(run_online_async(args))

    write_run_artifacts(Path(args.run_dir), args, metrics)


if __name__ == "__main__":
    main()
