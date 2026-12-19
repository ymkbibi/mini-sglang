"""Stage 3 Accuracy Evaluation: WikiText-2 Perplexity (PPL) + GSM8K Accuracy.

Evaluates mini-sglang's actual Engine/KVCache/FlashInfer/Triton-V3 execution path across:
  - BF16 baseline (unfused)
  - BF16 + Triton V3 fused
  - FP8 E4M3FN KV (unfused PyTorch cast)
  - FP8 E4M3FN KV + Triton V3 fused

Each configuration runs in an isolated subprocess (matching Engine's fresh CUDA context
assumption) with fixed dataset splits, tokenization, chunking, prompt template, and greedy
decoding parameters.

Examples:
  python experiments/eval_accuracy.py \
      --model Qwen/Qwen3-4B \
      --tasks ppl gsm8k \
      --ppl-seq-len 1024 --ppl-chunk-size 256 --ppl-max-windows 64 \
      --gsm8k-samples 200 --gsm8k-max-tokens 512 \
      --out /content/runs/phase3_eval/accuracy_4b.json
"""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn.functional as F


# ==============================================================================
# Dataset helpers (deterministic, cached in HF_HOME)
# ==============================================================================


def load_wikitext2_tokens(model_path: str, seq_len: int, max_windows: int) -> List[List[int]]:
    from datasets import load_dataset
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n\n".join(x for x in ds["text"] if x.strip())
    token_ids = tokenizer.encode(text, add_special_tokens=False)
    total_windows = len(token_ids) // seq_len
    n_windows = min(total_windows, max_windows) if max_windows > 0 else total_windows
    return [token_ids[i * seq_len : (i + 1) * seq_len] for i in range(n_windows)]


def load_gsm8k_samples(model_path: str, num_samples: int) -> Tuple[List[str], List[str]]:
    from datasets import load_dataset
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    ds = load_dataset("openai/gsm8k", "main", split="test")
    n = min(num_samples, len(ds))
    prompts: List[str] = []
    golds: List[str] = []
    for i in range(n):
        q = ds[i]["question"].strip()
        a = ds[i]["answer"].strip()
        gold = extract_gold_answer(a)
        messages = [
            {
                "role": "system",
                "content": (
                    "Solve the math problem step by step concisely. "
                    "End your response with '#### <final_number>'."
                ),
            },
            {"role": "user", "content": q},
        ]
        try:
            prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        prompts.append(prompt)
        golds.append(gold)
    return prompts, golds


def _normalize_number(s: str) -> str:
    s = s.replace(",", "").replace("$", "").strip().rstrip(".")
    return s


def extract_gold_answer(answer_text: str) -> str:
    m = re.search(r"####\s*([^\n]+)", answer_text)
    if not m:
        raise ValueError(f"Could not extract gold answer from: {answer_text!r}")
    return _normalize_number(m.group(1))


def extract_pred_answer(text: str) -> str | None:
    # 1. Preferred explicit #### marker
    m = re.findall(r"####\s*([-+]?\$?\d[\d,]*(?:\.\d+)?)", text)
    if m:
        return _normalize_number(m[-1])
    # 2. LaTeX \boxed{...}
    m = re.findall(r"\\boxed\{([^{}]+)\}", text)
    if m:
        nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", m[-1])
        if nums:
            return _normalize_number(nums[-1])
    # 3. Fallback: last number in response
    nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", text)
    if nums:
        return _normalize_number(nums[-1])
    return None


def answers_match(pred: str | None, gold: str) -> bool:
    if pred is None:
        return False
    try:
        return abs(float(pred) - float(gold)) < 1e-4
    except ValueError:
        return pred.strip() == gold.strip()


# ==============================================================================
# Subprocess Worker
# ==============================================================================


def _run_ppl_on_engine(
    engine, windows: List[List[int]], chunk_size: int
) -> Dict[str, Any]:
    from minisgl.core import Batch, Req

    device = engine.device
    lm_head = engine.model.lm_head
    lm_weight = lm_head.tied_embedding.weight if lm_head.tied_embedding is not None else lm_head.weight
    lm_bias = lm_head.bias

    total_nll = 0.0
    total_tokens = 0
    t0 = time.perf_counter()

    with torch.inference_mode():
        for w_ids in windows:
            seq_len = len(w_ids)
            window_cpu = torch.tensor(w_ids, dtype=torch.int32, device="cpu")
            # Map virtual positions 0..seq_len-1 to physical slots 0..seq_len-1
            slots = torch.arange(0, seq_len, dtype=torch.int32, device=device)
            engine.page_table[0, :seq_len] = slots

            for start in range(0, seq_len, chunk_size):
                end = min(start + chunk_size, seq_len)
                req = Req(
                    input_ids=window_cpu[:end],
                    table_idx=0,
                    cached_len=start,
                    output_len=1,
                    uid=0,
                    sampling_params=None,  # type: ignore
                    cache_handle=None,  # type: ignore
                )
                batch = Batch(reqs=[req], phase="prefill")
                batch.padded_reqs = [req]
                batch.input_ids = window_cpu[start:end].to(device=device, dtype=torch.int32)
                batch.positions = torch.arange(start, end, dtype=torch.int32, device=device)
                batch.out_loc = slots[start:end]
                engine.attn_backend.prepare_metadata(batch)

                with engine.ctx.forward_batch(batch):
                    hidden = engine.model.model.forward(batch.input_ids)

                logits = F.linear(hidden, lm_weight, lm_bias).float()
                if end < seq_len:
                    pred_logits = logits
                    targets = window_cpu[start + 1 : end + 1].to(device=device, dtype=torch.long)
                else:
                    pred_logits = logits[:-1]
                    targets = window_cpu[start + 1 : end].to(device=device, dtype=torch.long)

                if targets.numel() > 0:
                    loss_sum = F.cross_entropy(pred_logits, targets, reduction="sum")
                    total_nll += float(loss_sum.item())
                    total_tokens += int(targets.numel())

        torch.cuda.synchronize(device)

    elapsed = time.perf_counter() - t0
    avg_nll = total_nll / max(total_tokens, 1)
    return {
        "num_windows": len(windows),
        "seq_len": len(windows[0]) if windows else 0,
        "chunk_size": chunk_size,
        "evaluated_tokens": total_tokens,
        "avg_nll": avg_nll,
        "perplexity": math.exp(avg_nll),
        "elapsed_s": elapsed,
    }


def _run_worker(args: argparse.Namespace) -> None:
    from minisgl.core import SamplingParams
    from minisgl.llm import LLM

    tasks = set(args.tasks)
    windows: List[List[int]] = []
    gsm_prompts: List[str] = []
    gsm_golds: List[str] = []

    if "ppl" in tasks:
        windows = load_wikitext2_tokens(args.model, args.ppl_seq_len, args.ppl_max_windows)
    if "gsm8k" in tasks:
        gsm_prompts, gsm_golds = load_gsm8k_samples(args.model, args.gsm8k_samples)

    llm = LLM(
        args.model,
        dtype=torch.bfloat16,
        attention_backend="fi",
        page_size=1,
        memory_ratio=args.memory_ratio,
        max_running_req=max(64, args.gsm8k_batch_size),
        max_seq_len_override=args.max_seq_len_override,
        cuda_graph_max_bs=args.cuda_graph_max_bs,
        cache_type="naive",
        kv_cache_dtype=args.kv_cache_dtype,
        kv_fusion_mode=args.kv_fusion_mode,
    )

    payload: Dict[str, Any] = {
        "model": args.model,
        "kv_cache_dtype": str(llm.engine.kv_cache.dtype),
        "kv_fusion_mode": llm.engine.kv_fusion_mode,
        "kv_tokens": int(llm.engine.num_pages),
    }

    if "ppl" in tasks:
        ppl_res = _run_ppl_on_engine(llm.engine, windows, args.ppl_chunk_size)
        payload["wikitext2_ppl"] = ppl_res
        print(
            f"[PPL] dtype={payload['kv_cache_dtype']} fusion={payload['kv_fusion_mode']} | "
            f"tokens={ppl_res['evaluated_tokens']:,} | PPL={ppl_res['perplexity']:.4f} "
            f"(NLL={ppl_res['avg_nll']:.5f}, time={ppl_res['elapsed_s']:.1f}s)",
            flush=True,
        )

    if "gsm8k" in tasks:
        t0 = time.perf_counter()
        correct = 0
        extracted = 0
        total_out_tokens = 0
        records = []
        bs = args.gsm8k_batch_size
        for start in range(0, len(gsm_prompts), bs):
            batch_prompts = gsm_prompts[start : start + bs]
            batch_golds = gsm_golds[start : start + bs]
            sp = [
                SamplingParams(temperature=0.0, ignore_eos=False, max_tokens=args.gsm8k_max_tokens)
                for _ in batch_prompts
            ]
            outs = llm.generate(batch_prompts, sp)
            for idx_in_b, (out, gold) in enumerate(zip(outs, batch_golds)):
                text = out["text"]
                pred = extract_pred_answer(text)
                if pred is not None:
                    extracted += 1
                ok = answers_match(pred, gold)
                if ok:
                    correct += 1
                total_out_tokens += len(out["token_ids"])
                records.append(
                    {
                        "id": start + idx_in_b,
                        "gold": gold,
                        "pred": pred,
                        "correct": ok,
                        "out_tokens": len(out["token_ids"]),
                    }
                )
        elapsed = time.perf_counter() - t0
        acc = correct / max(len(gsm_prompts), 1)
        payload["gsm8k"] = {
            "num_samples": len(gsm_prompts),
            "correct": correct,
            "extracted": extracted,
            "accuracy": acc,
            "accuracy_pct": acc * 100.0,
            "avg_output_tokens": total_out_tokens / max(len(gsm_prompts), 1),
            "elapsed_s": elapsed,
            "records": records,
        }
        print(
            f"[GSM8K] dtype={payload['kv_cache_dtype']} fusion={payload['kv_fusion_mode']} | "
            f"acc={correct}/{len(gsm_prompts)} ({acc * 100.0:.2f}%) | "
            f"avg_out={payload['gsm8k']['avg_output_tokens']:.1f} tok | time={elapsed:.1f}s",
            flush=True,
        )

    llm.shutdown()
    Path(args.worker_out).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 3 WikiText-2 PPL + GSM8K accuracy evaluation")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-4B")
    parser.add_argument("--tasks", nargs="+", choices=["ppl", "gsm8k"], default=["ppl", "gsm8k"])
    parser.add_argument(
        "--configs",
        nargs="+",
        default=["bf16_unfused", "bf16_v3", "fp8_unfused", "fp8_v3"],
        choices=["bf16_unfused", "bf16_v3", "fp8_unfused", "fp8_v3"],
    )
    parser.add_argument("--ppl-seq-len", type=int, default=1024)
    parser.add_argument("--ppl-chunk-size", type=int, default=256)
    parser.add_argument("--ppl-max-windows", type=int, default=64)
    parser.add_argument("--gsm8k-samples", type=int, default=200)
    parser.add_argument("--gsm8k-batch-size", type=int, default=32)
    parser.add_argument("--gsm8k-max-tokens", type=int, default=512)
    parser.add_argument("--memory-ratio", type=float, default=0.85)
    parser.add_argument("--max-seq-len-override", type=int, default=4096)
    parser.add_argument("--cuda-graph-max-bs", type=int, default=64)
    parser.add_argument("--out", type=str, default=None)
    # Internal worker flags
    parser.add_argument("--_worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--kv-cache-dtype", choices=["auto", "fp8_e4m3"], default="auto", help=argparse.SUPPRESS)
    parser.add_argument("--kv-fusion-mode", choices=["unfused", "v1", "v2", "v3"], default="unfused", help=argparse.SUPPRESS)
    parser.add_argument("--worker-out", type=str, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args._worker:
        _run_worker(args)
        return 0

    CONFIG_MAP = {
        "bf16_unfused": ("auto", "unfused"),
        "bf16_v3": ("auto", "v3"),
        "fp8_unfused": ("fp8_e4m3", "unfused"),
        "fp8_v3": ("fp8_e4m3", "v3"),
    }

    results: Dict[str, Any] = {
        "model": args.model,
        "tasks": args.tasks,
        "settings": {
            "ppl_seq_len": args.ppl_seq_len,
            "ppl_chunk_size": args.ppl_chunk_size,
            "ppl_max_windows": args.ppl_max_windows,
            "gsm8k_samples": args.gsm8k_samples,
            "gsm8k_max_tokens": args.gsm8k_max_tokens,
        },
        "configs": {},
    }

    with tempfile.TemporaryDirectory(prefix="minisgl_stage3_acc_") as tmpdir:
        tmp = Path(tmpdir)
        for cfg_name in args.configs:
            kv_dtype, fmode = CONFIG_MAP[cfg_name]
            out_json = tmp / f"{cfg_name}.json"
            cmd = [
                sys.executable,
                __file__,
                "--_worker",
                "--model",
                args.model,
                "--tasks",
                *args.tasks,
                "--kv-cache-dtype",
                kv_dtype,
                "--kv-fusion-mode",
                fmode,
                "--ppl-seq-len",
                str(args.ppl_seq_len),
                "--ppl-chunk-size",
                str(args.ppl_chunk_size),
                "--ppl-max-windows",
                str(args.ppl_max_windows),
                "--gsm8k-samples",
                str(args.gsm8k_samples),
                "--gsm8k-batch-size",
                str(args.gsm8k_batch_size),
                "--gsm8k-max-tokens",
                str(args.gsm8k_max_tokens),
                "--memory-ratio",
                str(args.memory_ratio),
                "--max-seq-len-override",
                str(args.max_seq_len_override),
                "--cuda-graph-max-bs",
                str(args.cuda_graph_max_bs),
                "--worker-out",
                str(out_json),
            ]
            print(f"\n================ Evaluating {cfg_name} ================", flush=True)
            subprocess.run(cmd, check=True)
            results["configs"][cfg_name] = json.loads(out_json.read_text(encoding="utf-8"))

    print("\n================ Stage 3 Accuracy Summary ================")
    print(f"{'Config':<16} | {'WikiText-2 PPL':>14} | {'GSM8K Acc':>18}")
    print("-" * 56)
    for cfg_name, data in results["configs"].items():
        ppl_str = f"{data['wikitext2_ppl']['perplexity']:.4f}" if "wikitext2_ppl" in data else "N/A"
        gsm_str = (
            f"{data['gsm8k']['correct']}/{data['gsm8k']['num_samples']} ({data['gsm8k']['accuracy_pct']:.2f}%)"
            if "gsm8k" in data
            else "N/A"
        )
        print(f"{cfg_name:<16} | {ppl_str:>14} | {gsm_str:>18}")

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\n[INFO] Saved accuracy report to {out_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
