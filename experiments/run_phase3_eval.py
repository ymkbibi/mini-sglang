"""Stage 3 Orchestrator: Accuracy + Dual-Budget + Online TTFT/TPOT + Qwen3-8B Showcase.

Run on Colab L4 once an L4 runtime is available:
  python experiments/run_phase3_eval.py --run-root /content/runs/phase3_eval

Supports running individual stages via --steps:
  --steps accuracy same_budget online_4b qwen3_8b
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import List


def _run(cmd: List[str]) -> None:
    print("\n>>>", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def _wait_for_server(port: int, timeout_s: float = 300.0) -> None:
    url = f"http://127.0.0.1:{port}/v1/models"
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                if resp.status == 200:
                    return
        except Exception:
            time.sleep(2.0)
    raise TimeoutError(f"Server on port {port} did not become ready within {timeout_s}s")


def run_accuracy(py: str, run_root: Path, model_4b: str) -> None:
    _run(
        [
            py,
            "experiments/eval_accuracy.py",
            "--model",
            model_4b,
            "--tasks",
            "ppl",
            "gsm8k",
            "--configs",
            "bf16_unfused",
            "bf16_v3",
            "fp8_unfused",
            "fp8_v3",
            "--ppl-seq-len",
            "1024",
            "--ppl-chunk-size",
            "256",
            "--ppl-max-windows",
            "64",
            "--gsm8k-samples",
            "200",
            "--gsm8k-batch-size",
            "32",
            "--gsm8k-max-tokens",
            "512",
            "--memory-ratio",
            "0.85",
            "--cuda-graph-max-bs",
            "64",
            "--out",
            str(run_root / "accuracy_4b.json"),
        ]
    )


def run_same_token_budget(py: str, run_root: Path, model_4b: str) -> None:
    """Compare BF16 vs FP8+V3 under identical KV token capacity (--num-pages 70000)."""
    base = [
        py,
        "experiments/run_bf16_baseline.py",
        "--mode",
        "offline",
        "--model",
        model_4b,
        "--num-pages",
        "70000",
        "--cuda-graph-max-bs",
        "64",
        "--max-running-req",
        "256",
        "--max-prefill-length",
        "8192",
        "--max-seq-len-override",
        "4608",
        "--cache-type",
        "naive",
        "--repeats",
        "3",
        "--seed",
        "42",
    ]
    cases = [
        ("same_tok_bf16_bs32_in1024", "auto", "unfused", 32, 1024),
        ("same_tok_fp8v3_bs32_in1024", "fp8_e4m3", "v3", 32, 1024),
        ("same_tok_bf16_bs8_in4096", "auto", "unfused", 8, 4096),
        ("same_tok_fp8v3_bs8_in4096", "fp8_e4m3", "v3", 8, 4096),
    ]
    for name, kv_dtype, fmode, bs, in_len in cases:
        _run(
            base
            + [
                "--kv-cache-dtype",
                kv_dtype,
                "--kv-fusion-mode",
                fmode,
                "--num-reqs",
                str(bs),
                "--input-len",
                str(in_len),
                "--output-len",
                "256",
                "--run-dir",
                str(run_root / name),
            ]
        )


def run_online_4b(py: str, run_root: Path, model_4b: str, port: int = 1919) -> None:
    """Measure Online TTFT/TPOT (P50/P99) for FP8 + V3 to compare against Phase 0 BF16."""
    server_log = (run_root / "online_fp8_v3_server.log").open("w", encoding="utf-8")
    server_cmd = [
        py,
        "-m",
        "minisgl",
        "--model",
        model_4b,
        "--attn",
        "fi",
        "--kv-cache-dtype",
        "fp8_e4m3",
        "--kv-fusion-mode",
        "v3",
        "--memory-ratio",
        "0.85",
        "--cuda-graph-max-bs",
        "64",
        "--max-seq-len-override",
        "4608",
        "--cache-type",
        "naive",
        "--port",
        str(port),
    ]
    print("\n>>> Launching server:", " ".join(server_cmd), flush=True)
    proc = subprocess.Popen(
        server_cmd, stdout=server_log, stderr=subprocess.STDOUT, start_new_session=True
    )
    try:
        _wait_for_server(port, timeout_s=300.0)
        for bs in (1, 8, 32):
            _run(
                [
                    py,
                    "experiments/run_bf16_baseline.py",
                    "--mode",
                    "online",
                    "--port",
                    str(port),
                    "--num-reqs",
                    str(bs),
                    "--input-len",
                    "1024",
                    "--output-len",
                    "256",
                    "--repeats",
                    "3",
                    "--seed",
                    "42",
                    "--run-dir",
                    str(run_root / f"on_fp8v3_bs{bs}_in1024_out256"),
                ]
            )
    finally:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=15)
        except Exception:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except Exception:
                pass
        server_log.close()


def run_qwen3_8b(py: str, run_root: Path, model_8b: str) -> None:
    """Qwen3-8B L4 (24GB) capacity doubling & high-concurrency throughput showcase."""
    base = [
        py,
        "experiments/run_bf16_baseline.py",
        "--mode",
        "offline",
        "--model",
        model_8b,
        "--memory-ratio",
        "0.88",
        "--cuda-graph-max-bs",
        "32",
        "--max-running-req",
        "64",
        "--max-prefill-length",
        "4096",
        "--max-seq-len-override",
        "4608",
        "--cache-type",
        "naive",
        "--repeats",
        "2",
        "--seed",
        "42",
    ]
    cases = [
        ("qwen8b_bf16_bs8_in1024", "auto", "unfused", 8, 1024),
        ("qwen8b_fp8v3_bs8_in1024", "fp8_e4m3", "v3", 8, 1024),
        ("qwen8b_bf16_bs32_in1024", "auto", "unfused", 32, 1024),
        ("qwen8b_fp8v3_bs32_in1024", "fp8_e4m3", "v3", 32, 1024),
        ("qwen8b_bf16_bs16_in2048", "auto", "unfused", 16, 2048),
        ("qwen8b_fp8v3_bs16_in2048", "fp8_e4m3", "v3", 16, 2048),
    ]
    for name, kv_dtype, fmode, bs, in_len in cases:
        _run(
            base
            + [
                "--kv-cache-dtype",
                kv_dtype,
                "--kv-fusion-mode",
                fmode,
                "--num-reqs",
                str(bs),
                "--input-len",
                str(in_len),
                "--output-len",
                "256",
                "--run-dir",
                str(run_root / name),
            ]
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 3 evaluation orchestrator on Colab L4")
    parser.add_argument("--model-4b", type=str, default="Qwen/Qwen3-4B")
    parser.add_argument("--model-8b", type=str, default="Qwen/Qwen3-8B")
    parser.add_argument("--run-root", type=str, default="/content/runs/phase3_eval")
    parser.add_argument(
        "--steps",
        nargs="+",
        choices=["accuracy", "same_budget", "online_4b", "qwen3_8b"],
        default=["accuracy", "same_budget", "online_4b", "qwen3_8b"],
    )
    args = parser.parse_args()

    run_root = Path(args.run_root)
    run_root.mkdir(parents=True, exist_ok=True)
    py = sys.executable

    if "accuracy" in args.steps:
        run_accuracy(py, run_root, args.model_4b)
    if "same_budget" in args.steps:
        run_same_token_budget(py, run_root, args.model_4b)
    if "online_4b" in args.steps:
        run_online_4b(py, run_root, args.model_4b)
    if "qwen3_8b" in args.steps:
        run_qwen3_8b(py, run_root, args.model_8b)

    print(f"\n[DONE] Completed Stage 3 steps {args.steps} -> {run_root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
