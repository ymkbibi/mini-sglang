"""Consolidate all Phase 0-3 experimental results into unified JSON, CSV tables, and SVG charts.

Reads raw artifacts from `results/` (read-only) and writes:
  - `results/summary/all_metrics.json`
  - `results/summary/*.csv`
  - `results/summary/charts/*.svg`
  - `docs/assets/*.svg` (synced copies for self-contained documentation & blog rendering)

Usage:
  python3 experiments/summarize_results.py
"""

from __future__ import annotations

import csv
import html
import json
import math
import shutil
import statistics
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"
SUMMARY_DIR = RESULTS_DIR / "summary"
CHARTS_DIR = SUMMARY_DIR / "charts"
DOCS_ASSETS_DIR = REPO_ROOT / "docs" / "assets"


def load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_csv(path: Path, fieldnames: List[str], rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _mean_repeat_field(metrics: Dict[str, Any], field: str) -> float:
    vals = [r[field] for r in metrics.get("repeats", []) if field in r]
    return statistics.mean(vals) if vals else float("nan")


def _std_repeat_field(metrics: Dict[str, Any], field: str) -> float:
    vals = [r[field] for r in metrics.get("repeats", []) if field in r]
    return statistics.stdev(vals) if len(vals) > 1 else 0.0


def collect_all_metrics() -> Dict[str, Any]:
    # 1. Phase 0 compat
    compat = load_json(RESULTS_DIR / "phase0-compat" / "fi_fp8_compat.json")

    # 2. Microbenchmark
    microbench = load_json(RESULTS_DIR / "phase2_fused" / "microbench.json")

    # 3. Qwen3-4B 4-way offline ablation
    p0 = RESULTS_DIR / "phase0_bf16_4b"
    p1 = RESULTS_DIR / "phase1_fp8_4b"
    p2 = RESULTS_DIR / "phase2_fused"
    p3 = RESULTS_DIR / "phase3_eval"

    workloads_4b = [
        ("bs=1, in=1024, out=256", "off_bs1_in1024_out256", None, "off_bs1_in1024_out256", "fp8_v3_bs1_in1024_out256"),
        ("bs=8, in=1024, out=256", "off_bs8_in1024_out256", None, "off_bs8_in1024_out256", "fp8_v3_bs8_in1024_out256"),
        ("bs=32, in=1024, out=256", "off_bs32_in1024_out256", "bf16_v3_bs32_in1024_out256", "off_bs32_in1024_out256", "fp8_v3_bs32_in1024_out256"),
        ("bs=8, in=4096, out=256", "off_bs8_in4096_out256", "bf16_v3_bs8_in4096_out256", "off_bs8_in4096_out256", "fp8_v3_bs8_in4096_out256"),
    ]

    offline_4b_rows: List[Dict[str, Any]] = []
    for label, d_bf16, d_bf16_v3, d_fp8, d_fp8_v3 in workloads_4b:
        m_bf16 = load_json(p0 / d_bf16 / "metrics.json")["summary"]["output_tokens_per_s"]
        m_fp8 = load_json(p1 / d_fp8 / "metrics.json")["summary"]["output_tokens_per_s"]
        m_fp8_v3 = load_json(p2 / d_fp8_v3 / "metrics.json")["summary"]["output_tokens_per_s"]
        m_bf16_v3 = load_json(p2 / d_bf16_v3 / "metrics.json")["summary"]["output_tokens_per_s"] if d_bf16_v3 else None
        offline_4b_rows.append(
            {
                "workload": label,
                "bf16_mean_tok_s": round(m_bf16["mean"], 2),
                "bf16_std_tok_s": round(m_bf16["std"], 2),
                "bf16_v3_mean_tok_s": round(m_bf16_v3["mean"], 2) if m_bf16_v3 else None,
                "bf16_v3_std_tok_s": round(m_bf16_v3["std"], 2) if m_bf16_v3 else None,
                "bf16_v3_vs_bf16_pct": round((m_bf16_v3["mean"] / m_bf16["mean"] - 1.0) * 100.0, 2) if m_bf16_v3 else None,
                "fp8_unfused_mean_tok_s": round(m_fp8["mean"], 2),
                "fp8_unfused_std_tok_s": round(m_fp8["std"], 2),
                "fp8_unfused_vs_bf16_pct": round((m_fp8["mean"] / m_bf16["mean"] - 1.0) * 100.0, 2),
                "fp8_v3_mean_tok_s": round(m_fp8_v3["mean"], 2),
                "fp8_v3_std_tok_s": round(m_fp8_v3["std"], 2),
                "v3_vs_fp8_unfused_pct": round((m_fp8_v3["mean"] / m_fp8["mean"] - 1.0) * 100.0, 2),
                "fp8_v3_vs_bf16_pct": round((m_fp8_v3["mean"] / m_bf16["mean"] - 1.0) * 100.0, 2),
            }
        )

    # Capacity-bound 4B case (bs=64, in=1536, out=256)
    m_bs64_bf16 = load_json(p1 / "off_bs64_in1536_out256_bf16" / "metrics.json")["summary"]["output_tokens_per_s"]
    m_bs64_fp8 = load_json(p1 / "off_bs64_in1536_out256_fp8" / "metrics.json")["summary"]["output_tokens_per_s"]
    offline_4b_rows.append(
        {
            "workload": "bs=64, in=1536, out=256 (KV capacity bound)",
            "bf16_mean_tok_s": round(m_bs64_bf16["mean"], 2),
            "bf16_std_tok_s": round(m_bs64_bf16["std"], 2),
            "bf16_v3_mean_tok_s": None,
            "bf16_v3_std_tok_s": None,
            "bf16_v3_vs_bf16_pct": None,
            "fp8_unfused_mean_tok_s": round(m_bs64_fp8["mean"], 2),
            "fp8_unfused_std_tok_s": round(m_bs64_fp8["std"], 2),
            "fp8_unfused_vs_bf16_pct": round((m_bs64_fp8["mean"] / m_bs64_bf16["mean"] - 1.0) * 100.0, 2),
            "fp8_v3_mean_tok_s": None,
            "fp8_v3_std_tok_s": None,
            "v3_vs_fp8_unfused_pct": None,
            "fp8_v3_vs_bf16_pct": None,
        }
    )

    # 4. Fixed KV token budget (70,000 pages)
    same_budget_rows = []
    for label, k_bf16, k_fp8 in [
        ("bs=32, in=1024, out=256", "same_tok_bf16_bs32_in1024", "same_tok_fp8v3_bs32_in1024"),
        ("bs=8, in=4096, out=256", "same_tok_bf16_bs8_in4096", "same_tok_fp8v3_bs8_in4096"),
    ]:
        mb = load_json(p3 / k_bf16 / "metrics.json")["summary"]["output_tokens_per_s"]
        mf = load_json(p3 / k_fp8 / "metrics.json")["summary"]["output_tokens_per_s"]
        same_budget_rows.append(
            {
                "workload": label,
                "num_pages": 70000,
                "bf16_kv_gib": 9.61,
                "fp8_kv_gib": 4.81,
                "bf16_mean_tok_s": round(mb["mean"], 2),
                "bf16_std_tok_s": round(mb["std"], 2),
                "fp8_v3_mean_tok_s": round(mf["mean"], 2),
                "fp8_v3_std_tok_s": round(mf["std"], 2),
                "speedup_pct": round((mf["mean"] / mb["mean"] - 1.0) * 100.0, 2),
            }
        )

    # 5. Online 4B TTFT/TPOT (P50 & P99)
    online_4b_rows = []
    for bs in (1, 8, 32):
        mb = load_json(p0 / f"on_bs{bs}_in1024_out256" / "metrics.json")
        mf = load_json(p3 / f"on_fp8v3_bs{bs}_in1024_out256" / "metrics.json")
        b_tps = mb["summary"]["output_tokens_per_s"]["mean"]
        f_tps = mf["summary"]["output_tokens_per_s"]["mean"]
        b_ttft50 = mb["summary"]["ttft_ms_p50"]["mean"]
        f_ttft50 = mf["summary"]["ttft_ms_p50"]["mean"]
        b_ttft99 = _mean_repeat_field(mb, "ttft_ms_p99")
        f_ttft99 = _mean_repeat_field(mf, "ttft_ms_p99")
        b_tpot50 = mb["summary"]["tpot_ms_p50"]["mean"]
        f_tpot50 = mf["summary"]["tpot_ms_p50"]["mean"]
        b_tpot99 = _mean_repeat_field(mb, "tpot_ms_p99")
        f_tpot99 = _mean_repeat_field(mf, "tpot_ms_p99")
        online_4b_rows.append(
            {
                "concurrency": bs,
                "bf16_tok_s": round(b_tps, 2),
                "fp8_v3_tok_s": round(f_tps, 2),
                "throughput_delta_pct": round((f_tps / b_tps - 1.0) * 100.0, 2),
                "bf16_ttft_p50_ms": round(b_ttft50, 2),
                "fp8_v3_ttft_p50_ms": round(f_ttft50, 2),
                "ttft_p50_delta_pct": round((f_ttft50 / b_ttft50 - 1.0) * 100.0, 2),
                "bf16_ttft_p99_ms": round(b_ttft99, 2),
                "fp8_v3_ttft_p99_ms": round(f_ttft99, 2),
                "bf16_tpot_p50_ms": round(b_tpot50, 2),
                "fp8_v3_tpot_p50_ms": round(f_tpot50, 2),
                "tpot_p50_delta_pct": round((f_tpot50 / b_tpot50 - 1.0) * 100.0, 2),
                "bf16_tpot_p99_ms": round(b_tpot99, 2),
                "fp8_v3_tpot_p99_ms": round(f_tpot99, 2),
                "tpot_p99_delta_pct": round((f_tpot99 / b_tpot99 - 1.0) * 100.0, 2),
            }
        )

    # 6. Qwen3-8B showcase
    qwen8b_rows = []
    for label, req_kv, k_bf16, k_fp8, regime in [
        ("bs=8, in=1024, out=256", 10240, "qwen8b_bf16_bs8_in1024", "qwen8b_fp8v3_bs8_in1024", "Fits in both pools (execution bound)"),
        ("bs=32, in=1024, out=256", 40960, "qwen8b_bf16_bs32_in1024", "qwen8b_fp8v3_bs32_in1024", "Exceeds BF16 24k pool; fits in FP8 48k pool"),
        ("bs=16, in=2048, out=256", 36864, "qwen8b_bf16_bs16_in2048", "qwen8b_fp8v3_bs16_in2048", "Exceeds BF16 24k pool; fits in FP8 48k pool"),
    ]:
        mb = load_json(p3 / k_bf16 / "metrics.json")["summary"]["output_tokens_per_s"]
        mf = load_json(p3 / k_fp8 / "metrics.json")["summary"]["output_tokens_per_s"]
        qwen8b_rows.append(
            {
                "workload": label,
                "required_kv_tokens": req_kv,
                "bf16_kv_pool_tokens": 24001,
                "fp8_kv_pool_tokens": 48003,
                "bf16_mean_tok_s": round(mb["mean"], 2),
                "bf16_std_tok_s": round(mb["std"], 2),
                "fp8_v3_mean_tok_s": round(mf["mean"], 2),
                "fp8_v3_std_tok_s": round(mf["std"], 2),
                "speedup_pct": round((mf["mean"] / mb["mean"] - 1.0) * 100.0, 2),
                "regime": regime,
            }
        )

    # 7. Accuracy (Qwen3-4B)
    acc_raw = load_json(p3 / "accuracy_4b.json")
    acc_rows = []
    base_gsm8k = acc_raw["configs"]["bf16_unfused"]["gsm8k"]["accuracy_pct"]
    base_ppl = acc_raw["configs"]["bf16_unfused"]["wikitext2_ppl"]["perplexity"]
    for cfg_name in ("bf16_unfused", "bf16_v3", "fp8_unfused", "fp8_v3"):
        c = acc_raw["configs"][cfg_name]
        ppl = c["wikitext2_ppl"]["perplexity"]
        gsm_pct = c["gsm8k"]["accuracy_pct"]
        acc_rows.append(
            {
                "config": cfg_name,
                "kv_cache_dtype": c["kv_cache_dtype"],
                "kv_fusion_mode": c["kv_fusion_mode"],
                "kv_tokens": c["kv_tokens"],
                "wikitext2_ppl": round(ppl, 4),
                "wikitext2_avg_nll": round(c["wikitext2_ppl"]["avg_nll"], 4),
                "ppl_delta_vs_bf16": round(ppl - base_ppl, 4),
                "gsm8k_correct": c["gsm8k"]["correct"],
                "gsm8k_total": c["gsm8k"]["num_samples"],
                "gsm8k_accuracy_pct": round(gsm_pct, 2),
                "gsm8k_delta_vs_bf16_pct": round(gsm_pct - base_gsm8k, 2),
                "gsm8k_avg_output_tokens": round(c["gsm8k"]["avg_output_tokens"], 2),
            }
        )

    # 8. E2E logits consistency
    stage1_v = load_json(p1 / "stage1_verify_4b.json")
    stage2_v = load_json(p2 / "e2e_verify_v3.json")

    # 9. nsys profile summary (exact values parsed from nsys_kern_sum_nodes.txt)
    nsys_rows = [
        {
            "stage": "Phase 0: BF16 Unfused",
            "decode_attn_avg_us": 282.46,
            "decode_attn_total_ms": 315.23,
            "pre_attn_kernel_families": 3,
            "pre_attn_launches": 4752,
            "pre_attn_total_ms": 129.07,
            "pre_attn_decode_med_us_per_layer": 8.20,
            "note": "QKRMSNorm (2376) + RoPE (72+1116) + store_kv_cache (1188)",
        },
        {
            "stage": "Phase 1: FP8 Unfused",
            "decode_attn_avg_us": 166.78,
            "decode_attn_total_ms": 186.12,
            "pre_attn_kernel_families": 5,
            "pre_attn_launches": 9504,
            "pre_attn_total_ms": 145.39,
            "pre_attn_decode_med_us_per_layer": 16.96,
            "note": "Adds clamp (2376) + float8_copy (2376); 8 kernels/layer",
        },
        {
            "stage": "Phase 2: FP8 + Triton V3",
            "decode_attn_avg_us": 166.63,
            "decode_attn_total_ms": 185.96,
            "pre_attn_kernel_families": 1,
            "pre_attn_launches": 1188,
            "pre_attn_total_ms": 60.41,
            "pre_attn_decode_med_us_per_layer": 2.46,
            "note": "Single _fused_qkv_norm_rope_store_kernel; 8x fewer launches, 6.9x faster decode",
        },
    ]

    return {
        "hardware": {
            "gpu": "1x NVIDIA L4 (Ada Lovelace sm_89)",
            "vram_mib": 23034,
            "peak_bw_gbps": 300.0,
            "driver": "580.82.07",
            "cuda": "13.0 (nvcc 13.0.88)",
            "torch": "2.9.1+cu128",
            "flashinfer": "0.7.7",
        },
        "kv_capacity": {
            "qwen3_4b_mem85": {"bf16_tokens": 73975, "fp8_tokens": 147950, "ratio": 2.0, "kv_gib": 10.16},
            "qwen3_4b_acc_eval": {"bf16_tokens": 74174, "fp8_tokens": 148348, "ratio": 2.0},
            "qwen3_8b_mem88": {"bf16_tokens": 24001, "fp8_tokens": 48003, "ratio": 2.0, "kv_gib": 3.30},
        },
        "phase0_compat": compat,
        "microbench": microbench,
        "offline_4b_ablation": offline_4b_rows,
        "same_budget_4b": same_budget_rows,
        "online_4b_latency": online_4b_rows,
        "qwen8b_showcase": qwen8b_rows,
        "accuracy_4b": acc_rows,
        "nsys_comparison": nsys_rows,
        "verification": {
            "stage1_bf16_vs_fp8_steps": stage1_v["e2e"]["step_logits_metrics"],
            "stage2_bf16_vs_fp8_fused": stage2_v["bf16_vs_fp8_fused"],
            "stage2_fp8_eager_vs_graph": stage2_v["fp8_eager_vs_graph"],
            "stage2_bf16_unfused_vs_fused": stage2_v["bf16_unfused_vs_fused"],
        },
    }


# ==============================================================================
# Clean Pure-Python SVG Chart Generators (Zero External Dependencies)
# ==============================================================================


def _svg_header(width: int, height: int, title: str, subtitle: str) -> List[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        "  <style>",
        "    text { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', 'Noto Sans SC', 'PingFang SC', sans-serif; }",
        "    .title { font-size: 18px; font-weight: 700; fill: #0f172a; }",
        "    .subtitle { font-size: 12px; fill: #475569; }",
        "    .axis-label { font-size: 11px; fill: #334155; font-weight: 600; }",
        "    .tick { font-size: 11px; fill: #475569; }",
        "    .val { font-size: 10.5px; font-weight: 700; fill: #0f172a; }",
        "    .legend { font-size: 11.5px; fill: #1e293b; }",
        "    .panel-title { font-size: 13.5px; font-weight: 700; fill: #1e293b; }",
        "    .badge { font-size: 11px; font-weight: 700; fill: #065f46; }",
        "  </style>",
        f'  <rect x="0" y="0" width="{width}" height="{height}" rx="12" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.5"/>',
        f'  <text x="28" y="34" class="title">{html.escape(title)}</text>',
        f'  <text x="28" y="54" class="subtitle">{html.escape(subtitle)}</text>',
    ]


def generate_chart1_microbench(microbench: Dict[str, Any], out_path: Path) -> None:
    """Two-panel chart: (Left) FP8 Speedup V1/V2/V3 vs Unfused; (Right) V3 Effective Bandwidth vs L4 Peak."""
    w, h = 960, 440
    lines = _svg_header(
        w,
        h,
        "Triton Pre-Attention Fusion Microbenchmark on NVIDIA L4",
        "Qwen3 geometry (32 QO heads, 8 KV heads, head_dim=128) | V1 (Quant+Store) -> V2 (2-Kernel) -> V3 (Single-Kernel Full Fusion)",
    )

    fp8 = microbench["full_chain"]["fp8_e4m3"]
    bf16 = microbench["full_chain"]["bf16"]
    ns = [r["num_tokens"] for r in fp8]

    # Left panel: FP8 Speedup (grouped bars for V1, V2, V3)
    lx, ly, lw, lh = 62, 102, 395, 275
    lines.append(f'  <text x="{lx}" y="84" class="panel-title">A. FP8 Full-Chain Speedup vs Unfused (x)</text>')
    max_sp = 4.0
    for tick in [0, 1, 2, 3, 4]:
        yy = ly + lh - (tick / max_sp) * lh
        stroke = "#94a3b8" if tick == 1 else "#e2e8f0"
        dash = ' stroke-dasharray="4,3"' if tick == 1 else ""
        lines.append(f'  <line x1="{lx}" y1="{yy:.1f}" x2="{lx+lw}" y2="{yy:.1f}" stroke="{stroke}" stroke-width="1"{dash}/>')
        lines.append(f'  <text x="{lx-8}" y="{yy+4:.1f}" text-anchor="end" class="tick">{tick:.0f}x</text>')

    group_w = lw / len(ns)
    bar_w = group_w * 0.24
    colors = ["#94a3b8", "#3b82f6", "#059669"]
    keys = ["v1_speedup", "v2_speedup", "v3_speedup"]
    for i, r in enumerate(fp8):
        gx = lx + i * group_w + group_w * 0.14
        for j, (k, col) in enumerate(zip(keys, colors)):
            val = r[k]
            bh = (val / max_sp) * lh
            bx = gx + j * (bar_w + 1.5)
            by = ly + lh - bh
            lines.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="2.5" fill="{col}"/>')
            if j == 2:
                lines.append(f'  <text x="{bx + bar_w/2:.1f}" y="{by-5:.1f}" text-anchor="middle" class="val">{val:.2f}x</text>')
        lines.append(f'  <text x="{lx + (i+0.5)*group_w:.1f}" y="{ly+lh+18}" text-anchor="middle" class="tick">{r["num_tokens"]}</text>')
    lines.append(f'  <text x="{lx + lw/2:.1f}" y="{ly+lh+38}" text-anchor="middle" class="axis-label">num_tokens (N)</text>')

    # Legend left
    for idx, (lbl, col) in enumerate([("V1", "#94a3b8"), ("V2", "#3b82f6"), ("V3 (Full)", "#059669")]):
        xx = lx + 195 + idx * 70
        lines.append(f'  <rect x="{xx}" y="73" width="11" height="11" rx="2" fill="{col}"/>')
        lines.append(f'  <text x="{xx+15}" y="83" class="legend">{lbl}</text>')

    # Right panel: Effective Bandwidth (GB/s) line chart vs L4 300 GB/s
    rx, ry, rw, rh = 530, 102, 395, 275
    lines.append(f'  <text x="{rx}" y="84" class="panel-title">B. Effective Bandwidth vs L4 Peak (300 GB/s)</text>')
    max_bw = 320.0
    for tick in [0, 50, 100, 150, 200, 250, 300]:
        yy = ry + rh - (tick / max_bw) * rh
        is_peak = tick == 300
        stroke = "#dc2626" if is_peak else "#e2e8f0"
        dash = ' stroke-dasharray="6,4"' if is_peak else ""
        sw = "1.5" if is_peak else "1"
        lines.append(f'  <line x1="{rx}" y1="{yy:.1f}" x2="{rx+rw}" y2="{yy:.1f}" stroke="{stroke}" stroke-width="{sw}"{dash}/>')
        lines.append(f'  <text x="{rx-8}" y="{yy+4:.1f}" text-anchor="end" class="tick">{tick}</text>')
    lines.append(f'  <text x="{rx+rw-4}" y="{ry + rh - (300/max_bw)*rh - 6:.1f}" text-anchor="end" style="font-size:10.5px;font-weight:700;fill:#dc2626;">L4 Theoretical Peak (300 GB/s)</text>')

    def plot_series(rows: List[Dict[str, Any]], key: str, color: str, dashed: bool = False) -> None:
        pts = []
        for i, r in enumerate(rows):
            px = rx + (i + 0.5) * (rw / len(rows))
            py = ry + rh - (r[key] / max_bw) * rh
            pts.append((px, py, r[key]))
        path_d = " ".join(f"{'M' if i == 0 else 'L'} {px:.1f} {py:.1f}" for i, (px, py, _) in enumerate(pts))
        dash_attr = ' stroke-dasharray="5,4"' if dashed else ""
        lines.append(f'  <path d="{path_d}" fill="none" stroke="{color}" stroke-width="2.5"{dash_attr}/>')
        for px, py, val in pts:
            lines.append(f'  <circle cx="{px:.1f}" cy="{py:.1f}" r="3.8" fill="{color}" stroke="#ffffff" stroke-width="1.2"/>')

    plot_series(fp8, "unfused_bw_gbps", "#94a3b8", dashed=True)
    plot_series(fp8, "v3_bw_gbps", "#059669", dashed=False)
    plot_series(bf16, "v3_bw_gbps", "#2563eb", dashed=False)

    # Annotate N=8192 values
    last_x = rx + (len(ns) - 0.5) * (rw / len(ns))
    v3_fp8_last = fp8[-1]["v3_bw_gbps"]
    v3_bf16_last = bf16[-1]["v3_bw_gbps"]
    unf_last = fp8[-1]["unfused_bw_gbps"]
    lines.append(f'  <text x="{last_x-6:.1f}" y="{ry + rh - (v3_bf16_last/max_bw)*rh - 11:.1f}" text-anchor="end" style="font-size:10.5px;font-weight:700;fill:#2563eb;">BF16 V3: 208.8 (69.6%)</text>')
    lines.append(f'  <text x="{last_x-6:.1f}" y="{ry + rh - (v3_fp8_last/max_bw)*rh + 15:.1f}" text-anchor="end" style="font-size:10.5px;font-weight:700;fill:#059669;">FP8 V3: 205.7 (68.6%)</text>')
    lines.append(f'  <text x="{last_x-6:.1f}" y="{ry + rh - (unf_last/max_bw)*rh + 15:.1f}" text-anchor="end" style="font-size:10.5px;font-weight:600;fill:#64748b;">FP8 Unfused: 103.0</text>')

    for i, n in enumerate(ns):
        px = rx + (i + 0.5) * (rw / len(ns))
        lines.append(f'  <text x="{px:.1f}" y="{ry+rh+18}" text-anchor="middle" class="tick">{n}</text>')
    lines.append(f'  <text x="{rx + rw/2:.1f}" y="{ry+rh+38}" text-anchor="middle" class="axis-label">num_tokens (N) | Unit: GB/s</text>')

    # Legend right
    for idx, (lbl, col) in enumerate([("FP8 V3", "#059669"), ("BF16 V3", "#2563eb"), ("FP8 Unfused", "#94a3b8")]):
        xx = rx + 6 + idx * 100
        lines.append(f'  <line x1="{xx}" y1="115" x2="{xx+16}" y2="115" stroke="{col}" stroke-width="2.5"/>')
        lines.append(f'  <text x="{xx+20}" y="119" class="legend">{lbl}</text>')

    lines.append("</svg>")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def generate_chart2_nsys(nsys_rows: List[Dict[str, Any]], out_path: Path) -> None:
    """Two-panel nsys comparison: Decode Attention latency & Pre-Attention Chain total time + launches."""
    w, h = 960, 410
    lines = _svg_header(
        w,
        h,
        "Nsight Systems (--cuda-graph-trace=node) Kernel Breakdown",
        "Qwen3-4B (bs=16, in=1024, dec=32) on NVIDIA L4 | Comparing Phase 0 (BF16) -> Phase 1 (FP8 Unfused) -> Phase 2 (FP8 + Triton V3)",
    )

    stages = ["Phase 0\nBF16 Unfused", "Phase 1\nFP8 Unfused", "Phase 2\nFP8 + V3"]
    cols = ["#64748b", "#f59e0b", "#059669"]

    # Panel A: Decode Attention avg latency (us/layer)
    lx, ly, lw, lh = 62, 105, 380, 235
    lines.append(f'  <text x="{lx}" y="86" class="panel-title">A. Decode Attention Avg Latency (us/layer)</text>')
    max_v = 320.0
    for tick in [0, 80, 160, 240, 320]:
        yy = ly + lh - (tick / max_v) * lh
        lines.append(f'  <line x1="{lx}" y1="{yy:.1f}" x2="{lx+lw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        lines.append(f'  <text x="{lx-8}" y="{yy+4:.1f}" text-anchor="end" class="tick">{tick}</text>')

    bw = 74
    gap = (lw - 3 * bw) / 4
    for i, r in enumerate(nsys_rows):
        v = r["decode_attn_avg_us"]
        bh = (v / max_v) * lh
        bx = lx + gap + i * (bw + gap)
        by = ly + lh - bh
        lines.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bw}" height="{bh:.1f}" rx="5" fill="{cols[i]}"/>')
        lines.append(f'  <text x="{bx+bw/2:.1f}" y="{by-7:.1f}" text-anchor="middle" class="val">{v:.1f} us</text>')
        for li, part in enumerate(stages[i].split("\n")):
            lines.append(f'  <text x="{bx+bw/2:.1f}" y="{ly+lh+18+li*15}" text-anchor="middle" class="tick">{part}</text>')
    # Callout badge
    lines.append(f'  <rect x="{lx+180}" y="{ly+16}" width="185" height="28" rx="6" fill="#ecfdf5" stroke="#a7f3d0"/>')
    lines.append(f'  <text x="{lx+272}" y="{ly+34}" text-anchor="middle" class="badge">FP8 KV: 1.69x Faster (-41.0%)</text>')

    # Panel B: Pre-Attention Chain total time (ms) + launch count annotation
    rx, ry, rw, rh = 530, 105, 395, 235
    lines.append(f'  <text x="{rx}" y="86" class="panel-title">B. Pre-Attention Chain Total Time (ms) &amp; Launches</text>')
    max_ms = 180.0
    for tick in [0, 45, 90, 135, 180]:
        yy = ry + rh - (tick / max_ms) * rh
        lines.append(f'  <line x1="{rx}" y1="{yy:.1f}" x2="{rx+rw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        lines.append(f'  <text x="{rx-8}" y="{yy+4:.1f}" text-anchor="end" class="tick">{tick}</text>')

    gap_r = (rw - 3 * bw) / 4
    for i, r in enumerate(nsys_rows):
        v = r["pre_attn_total_ms"]
        launches = r["pre_attn_launches"]
        med = r["pre_attn_decode_med_us_per_layer"]
        bh = (v / max_ms) * rh
        bx = rx + gap_r + i * (bw + gap_r)
        by = ry + rh - bh
        lines.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bw}" height="{bh:.1f}" rx="5" fill="{cols[i]}"/>')
        lines.append(f'  <text x="{bx+bw/2:.1f}" y="{by-18:.1f}" text-anchor="middle" class="val">{v:.2f} ms</text>')
        lines.append(f'  <text x="{bx+bw/2:.1f}" y="{by-5:.1f}" text-anchor="middle" style="font-size:9.8px;fill:#475569;">({launches:,} launches)</text>')
        lines.append(f'  <text x="{bx+bw/2:.1f}" y="{by+bh/2+4:.1f}" text-anchor="middle" style="font-size:9.8px;font-weight:700;fill:#ffffff;">med {med:.2f}us</text>')
        for li, part in enumerate(stages[i].split("\n")):
            lines.append(f'  <text x="{bx+bw/2:.1f}" y="{ry+rh+18+li*15}" text-anchor="middle" class="tick">{part}</text>')

    lines.append(f'  <rect x="{rx+178}" y="{ry+14}" width="212" height="28" rx="6" fill="#ecfdf5" stroke="#a7f3d0"/>')
    lines.append(f'  <text x="{rx+284}" y="{ry+32}" text-anchor="middle" class="badge">V3: 8x Fewer Launches, 6.9x Decode</text>')

    lines.append("</svg>")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def generate_chart3_qwen4b(offline_rows: List[Dict[str, Any]], online_rows: List[Dict[str, Any]], out_path: Path) -> None:
    """Two-panel chart: (Left) Qwen3-4B Offline Ablation; (Right) Online TPOT P50 & P99."""
    w, h = 960, 430
    lines = _svg_header(
        w,
        h,
        "Qwen3-4B End-to-End Performance on Single NVIDIA L4",
        "Offline Throughput Ablation (BF16 vs FP8 Unfused vs FP8+V3) and Online Serving TPOT Latency (in=1024, out=256, 3 repeats)",
    )

    # Panel A: Offline throughput across 4 core workloads + bs=64 capacity bound
    lx, ly, lw, lh = 62, 108, 460, 260
    lines.append(f'  <text x="{lx}" y="86" class="panel-title">A. Offline Output Throughput (tokens/s)</text>')
    max_tps = 550.0
    for tick in [0, 100, 200, 300, 400, 500]:
        yy = ly + lh - (tick / max_tps) * lh
        lines.append(f'  <line x1="{lx}" y1="{yy:.1f}" x2="{lx+lw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        lines.append(f'  <text x="{lx-8}" y="{yy+4:.1f}" text-anchor="end" class="tick">{tick}</text>')

    short_labels = ["bs=1\nin=1024", "bs=8\nin=1024", "bs=32\nin=1024", "bs=8\nin=4096", "bs=64*\nin=1536"]
    gw = lw / len(offline_rows)
    bw = gw * 0.24
    for i, r in enumerate(offline_rows):
        gx = lx + i * gw + gw * 0.13
        vals = [
            (r["bf16_mean_tok_s"], "#64748b"),
            (r["fp8_unfused_mean_tok_s"], "#f59e0b"),
            (r["fp8_v3_mean_tok_s"], "#059669"),
        ]
        for j, (v, col) in enumerate(vals):
            if v is None:
                continue
            bh = (v / max_tps) * lh
            bx = gx + j * (bw + 2)
            by = ly + lh - bh
            lines.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="2.5" fill="{col}"/>')
        # Top delta annotation
        top_v = r["fp8_v3_mean_tok_s"] if r["fp8_v3_mean_tok_s"] is not None else r["fp8_unfused_mean_tok_s"]
        delta = r["fp8_v3_vs_bf16_pct"] if r["fp8_v3_vs_bf16_pct"] is not None else r["fp8_unfused_vs_bf16_pct"]
        top_y = ly + lh - (top_v / max_tps) * lh - 6
        lines.append(f'  <text x="{lx + (i+0.5)*gw:.1f}" y="{top_y:.1f}" text-anchor="middle" style="font-size:10.5px;font-weight:700;fill:#065f46;">+{delta:.1f}%</text>')
        for li, part in enumerate(short_labels[i].split("\n")):
            lines.append(f'  <text x="{lx + (i+0.5)*gw:.1f}" y="{ly+lh+17+li*14}" text-anchor="middle" class="tick">{part}</text>')

    for idx, (lbl, col) in enumerate([("BF16", "#64748b"), ("FP8 Unfused", "#f59e0b"), ("FP8 + V3", "#059669")]):
        xx = lx + 205 + idx * 88
        lines.append(f'  <rect x="{xx}" y="75" width="11" height="11" rx="2" fill="{col}"/>')
        lines.append(f'  <text x="{xx+15}" y="85" class="legend">{lbl}</text>')
    lines.append(f'  <text x="{lx}" y="{h-12}" style="font-size:10px;fill:#64748b;">*bs=64 (in=1536) exceeds BF16 74k KV pool; measured with Stage 1 FP8 vs BF16.</text>')

    # Panel B: Online TPOT P50 & P99 (ms)
    rx, ry, rw, rh = 585, 108, 345, 260
    lines.append(f'  <text x="{rx}" y="86" class="panel-title">B. Online Serving TPOT Latency (ms, lower is better)</text>')
    max_ms = 90.0
    for tick in [0, 20, 40, 60, 80]:
        yy = ry + rh - (tick / max_ms) * rh
        lines.append(f'  <line x1="{rx}" y1="{yy:.1f}" x2="{rx+rw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        lines.append(f'  <text x="{rx-8}" y="{yy+4:.1f}" text-anchor="end" class="tick">{tick}</text>')

    gw_r = rw / len(online_rows)
    bw_r = gw_r * 0.19
    for i, r in enumerate(online_rows):
        gx = rx + i * gw_r + gw_r * 0.11
        bars = [
            (r["bf16_tpot_p50_ms"], "#64748b"),
            (r["fp8_v3_tpot_p50_ms"], "#059669"),
            (r["bf16_tpot_p99_ms"], "#cbd5e1"),
            (r["fp8_v3_tpot_p99_ms"], "#34d399"),
        ]
        for j, (v, col) in enumerate(bars):
            bh = (v / max_ms) * rh
            bx = gx + j * (bw_r + 2)
            by = ry + rh - bh
            lines.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bw_r:.1f}" height="{bh:.1f}" rx="2" fill="{col}"/>')
        top_ms = max(r["bf16_tpot_p99_ms"], r["bf16_tpot_p50_ms"])
        lines.append(
            f'  <text x="{rx + (i+0.5)*gw_r:.1f}" y="{ry + rh - (top_ms/max_ms)*rh - 6:.1f}" text-anchor="middle" style="font-size:10.5px;font-weight:700;fill:#065f46;">P50 {r["tpot_p50_delta_pct"]:.1f}%</text>'
        )
        lines.append(f'  <text x="{rx + (i+0.5)*gw_r:.1f}" y="{ry+rh+18}" text-anchor="middle" class="tick">bs={r["concurrency"]}</text>')

    for idx, (lbl, col) in enumerate([("BF16 P50", "#64748b"), ("FP8+V3 P50", "#059669"), ("BF16 P99", "#cbd5e1"), ("FP8+V3 P99", "#34d399")]):
        xx = rx + (idx % 2) * 145
        yy = ry + rh + 32 + (idx // 2) * 16
        lines.append(f'  <rect x="{xx}" y="{yy-9}" width="10" height="10" rx="2" fill="{col}"/>')
        lines.append(f'  <text x="{xx+14}" y="{yy}" style="font-size:10.5px;fill:#334155;">{lbl}</text>')

    lines.append("</svg>")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def generate_chart4_qwen8b(qwen8b_rows: List[Dict[str, Any]], out_path: Path) -> None:
    """Two-panel chart: Qwen3-8B KV Capacity (24k -> 48k) and Throughput Showcase (+62.5% / +65.2%)."""
    w, h = 960, 410
    lines = _svg_header(
        w,
        h,
        "Qwen3-8B Showcase on Single NVIDIA L4 (24 GB VRAM, memory_ratio=0.88)",
        "Breaking the 24 GB KV Capacity Wall: Exact 2.000x KV Token Pool -> +62.5% High-Concurrency & +65.2% Long-Context Throughput",
    )

    # Panel A: KV Pool Capacity
    lx, ly, lw, lh = 66, 105, 290, 235
    lines.append(f'  <text x="{lx}" y="86" class="panel-title">A. KV Cache Pool Capacity (tokens)</text>')
    max_tok = 55000.0
    for tick in [0, 10000, 20000, 30000, 40000, 50000]:
        yy = ly + lh - (tick / max_tok) * lh
        lines.append(f'  <line x1="{lx}" y1="{yy:.1f}" x2="{lx+lw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        lines.append(f'  <text x="{lx-8}" y="{yy+4:.1f}" text-anchor="end" class="tick">{tick//1000}k</text>')

    for i, (lbl, val, col) in enumerate([("BF16\n(3.30 GiB)", 24001, "#64748b"), ("FP8 E4M3FN\n(3.30 GiB)", 48003, "#059669")]):
        bw = 80
        bx = lx + 42 + i * 126
        bh = (val / max_tok) * lh
        by = ly + lh - bh
        lines.append(f'  <rect x="{bx}" y="{by:.1f}" width="{bw}" height="{bh:.1f}" rx="5" fill="{col}"/>')
        lines.append(f'  <text x="{bx+bw/2:.1f}" y="{by-7:.1f}" text-anchor="middle" class="val">{val:,}</text>')
        for li, part in enumerate(lbl.split("\n")):
            lines.append(f'  <text x="{bx+bw/2:.1f}" y="{ly+lh+18+li*15}" text-anchor="middle" class="tick">{part}</text>')
    lines.append(f'  <rect x="{lx+20}" y="{ly+12}" width="118" height="26" rx="6" fill="#ecfdf5" stroke="#a7f3d0"/>')
    lines.append(f'  <text x="{lx+79}" y="{ly+29}" text-anchor="middle" class="badge">Exact 2.000x</text>')

    # Panel B: Qwen3-8B Throughput across 3 regimes
    rx, ry, rw, rh = 435, 105, 490, 235
    lines.append(f'  <text x="{rx}" y="86" class="panel-title">B. Qwen3-8B Offline Output Throughput (tokens/s)</text>')
    max_t = 320.0
    for tick in [0, 80, 160, 240, 320]:
        yy = ry + rh - (tick / max_t) * rh
        lines.append(f'  <line x1="{rx}" y1="{yy:.1f}" x2="{rx+rw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        lines.append(f'  <text x="{rx-8}" y="{yy+4:.1f}" text-anchor="end" class="tick">{tick}</text>')

    gw = rw / len(qwen8b_rows)
    bw = 48
    short = ["bs=8, in=1024\n(10.2k KV: fits both)", "bs=32, in=1024\n(41.0k KV: > BF16 24k)", "bs=16, in=2048\n(36.9k KV: > BF16 24k)"]
    for i, r in enumerate(qwen8b_rows):
        gx = rx + i * gw + (gw - 2 * bw - 10) / 2
        for j, (v, col) in enumerate([(r["bf16_mean_tok_s"], "#64748b"), (r["fp8_v3_mean_tok_s"], "#059669")]):
            bh = (v / max_t) * rh
            bx = gx + j * (bw + 10)
            by = ry + rh - bh
            lines.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bw}" height="{bh:.1f}" rx="4" fill="{col}"/>')
            lines.append(f'  <text x="{bx+bw/2:.1f}" y="{by-6:.1f}" text-anchor="middle" class="val">{v:.1f}</text>')
        top_y = ry + rh - (r["fp8_v3_mean_tok_s"] / max_t) * rh - 24
        lines.append(f'  <text x="{rx + (i+0.5)*gw:.1f}" y="{top_y:.1f}" text-anchor="middle" style="font-size:12px;font-weight:700;fill:#065f46;">+{r["speedup_pct"]:.2f}%</text>')
        for li, part in enumerate(short[i].split("\n")):
            lines.append(f'  <text x="{rx + (i+0.5)*gw:.1f}" y="{ry+rh+18+li*15}" text-anchor="middle" class="tick">{html.escape(part)}</text>')

    for idx, (lbl, col) in enumerate([("BF16 Unfused", "#64748b"), ("FP8 + Triton V3", "#059669")]):
        xx = rx + 275 + idx * 108
        lines.append(f'  <rect x="{xx}" y="74" width="11" height="11" rx="2" fill="{col}"/>')
        lines.append(f'  <text x="{xx+15}" y="84" class="legend">{lbl}</text>')

    lines.append("</svg>")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_ASSETS_DIR.mkdir(parents=True, exist_ok=True)

    data = collect_all_metrics()

    # Write unified JSON
    (SUMMARY_DIR / "all_metrics.json").write_text(
        json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # Write CSV tables
    micro_rows = []
    for mode in ("fp8_e4m3", "bf16"):
        for r in data["microbench"]["full_chain"][mode]:
            micro_rows.append(
                {
                    "mode": mode,
                    "num_tokens": r["num_tokens"],
                    "algo_bytes": r["algo_bytes"],
                    "unfused_us": round(r["unfused_us"], 2),
                    "v1_us": round(r["v1_us"], 2),
                    "v2_us": round(r["v2_us"], 2),
                    "v3_us": round(r["v3_us"], 2),
                    "v1_speedup": round(r["v1_speedup"], 2),
                    "v2_speedup": round(r["v2_speedup"], 2),
                    "v3_speedup": round(r["v3_speedup"], 2),
                    "unfused_bw_gbps": round(r["unfused_bw_gbps"], 2),
                    "v3_bw_gbps": round(r["v3_bw_gbps"], 2),
                    "v3_pct_l4_peak": round(r["v3_pct_l4_peak"], 2),
                }
            )
    write_csv(SUMMARY_DIR / "microbench_full_chain.csv", list(micro_rows[0].keys()), micro_rows)
    write_csv(SUMMARY_DIR / "offline_4b_ablation.csv", list(data["offline_4b_ablation"][0].keys()), data["offline_4b_ablation"])
    write_csv(SUMMARY_DIR / "same_budget_4b.csv", list(data["same_budget_4b"][0].keys()), data["same_budget_4b"])
    write_csv(SUMMARY_DIR / "online_4b_latency.csv", list(data["online_4b_latency"][0].keys()), data["online_4b_latency"])
    write_csv(SUMMARY_DIR / "qwen8b_showcase.csv", list(data["qwen8b_showcase"][0].keys()), data["qwen8b_showcase"])
    write_csv(SUMMARY_DIR / "accuracy_4b.csv", list(data["accuracy_4b"][0].keys()), data["accuracy_4b"])
    write_csv(SUMMARY_DIR / "nsys_kernel_comparison.csv", list(data["nsys_comparison"][0].keys()), data["nsys_comparison"])

    # Generate SVG charts
    chart_specs = [
        ("chart1_microbench_latency_bw.svg", lambda p: generate_chart1_microbench(data["microbench"], p)),
        ("chart2_nsys_kernel_breakdown.svg", lambda p: generate_chart2_nsys(data["nsys_comparison"], p)),
        ("chart3_qwen4b_4way_ablation.svg", lambda p: generate_chart3_qwen4b(data["offline_4b_ablation"], data["online_4b_latency"], p)),
        ("chart4_qwen8b_capacity_throughput.svg", lambda p: generate_chart4_qwen8b(data["qwen8b_showcase"], p)),
    ]
    for fname, fn in chart_specs:
        out_chart = CHARTS_DIR / fname
        fn(out_chart)
        shutil.copy2(out_chart, DOCS_ASSETS_DIR / fname)

    print(f"Consolidated summary written to: {SUMMARY_DIR}")
    print(f"Charts synced to: {DOCS_ASSETS_DIR}")


if __name__ == "__main__":
    main()
