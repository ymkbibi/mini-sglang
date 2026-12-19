from __future__ import annotations

import torch
import triton
import triton.language as tl

FP8_E4M3_MAX: tl.constexpr = 448.0


def _as_3d(x: torch.Tensor, num_heads: int, head_dim: int) -> torch.Tensor:
    if x.ndim == 2:
        assert x.shape[1] == num_heads * head_dim
        return x.view(x.shape[0], num_heads, head_dim)
    assert x.ndim == 3 and x.shape[1] == num_heads and x.shape[2] == head_dim
    return x


def _select_num_warps(head_dim: int) -> int:
    # One warp (32 threads) per token-head for head_dim <= 128 gives pure warp-shuffle
    # reductions with zero shared-memory overhead and high SM occupancy even at small bs.
    return 1 if head_dim <= 128 else 2


# ==============================================================================
# V1: Fused K/V FP8 Quantization (or BF16 copy) + Paged KV Store
# ==============================================================================


@triton.jit
def _fused_quant_store_kv_kernel(
    k_ptr,
    v_ptr,
    k_cache_ptr,
    v_cache_ptr,
    out_loc_ptr,
    k_stride_t,
    k_stride_h,
    v_stride_t,
    v_stride_h,
    kc_stride_t,
    kc_stride_h,
    vc_stride_t,
    vc_stride_h,
    k_inv_scale,
    v_inv_scale,
    NUM_KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    NEED_MASK: tl.constexpr,
    IS_FP8: tl.constexpr,
):
    pid_t = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1)
    slot = tl.load(out_loc_ptr + pid_t).to(tl.int64)

    offs = tl.arange(0, BLOCK_D)
    mask = offs < HEAD_DIM

    if pid_h < NUM_KV_HEADS:
        h = pid_h.to(tl.int64)
        src_ptr = k_ptr + pid_t * k_stride_t + h * k_stride_h + offs
        dst_ptr = k_cache_ptr + slot * kc_stride_t + h * kc_stride_h + offs
        x = tl.load(src_ptr, mask=mask, other=0.0) if NEED_MASK else tl.load(src_ptr)
        if IS_FP8:
            x_f = x.to(tl.float32) * k_inv_scale
            x_f = tl.clamp(x_f, -448.0, 448.0)
            out = x_f.to(tl.float8e4nv)
        else:
            out = x.to(k_cache_ptr.dtype.element_ty)
        if NEED_MASK:
            tl.store(dst_ptr, out, mask=mask)
        else:
            tl.store(dst_ptr, out)
    else:
        h = (pid_h - NUM_KV_HEADS).to(tl.int64)
        src_ptr = v_ptr + pid_t * v_stride_t + h * v_stride_h + offs
        dst_ptr = v_cache_ptr + slot * vc_stride_t + h * vc_stride_h + offs
        x = tl.load(src_ptr, mask=mask, other=0.0) if NEED_MASK else tl.load(src_ptr)
        if IS_FP8:
            x_f = x.to(tl.float32) * v_inv_scale
            x_f = tl.clamp(x_f, -448.0, 448.0)
            out = x_f.to(tl.float8e4nv)
        else:
            out = x.to(v_cache_ptr.dtype.element_ty)
        if NEED_MASK:
            tl.store(dst_ptr, out, mask=mask)
        else:
            tl.store(dst_ptr, out)


def fused_quant_store_kv_triton(
    k: torch.Tensor,
    v: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    out_loc: torch.Tensor,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
) -> None:
    """V1 fused kernel: (optional FP8 E4M3FN quant with clamp) + paged KV scatter store."""
    num_tokens = k.shape[0]
    if num_tokens == 0:
        return
    assert k_cache.ndim == 3 and v_cache.ndim == 3
    num_kv_heads, head_dim = k_cache.shape[1], k_cache.shape[2]
    k3 = _as_3d(k, num_kv_heads, head_dim)
    v3 = _as_3d(v, num_kv_heads, head_dim)
    assert k3.stride(2) == 1 and v3.stride(2) == 1
    assert k_cache.stride(2) == 1 and v_cache.stride(2) == 1

    is_fp8 = k_cache.dtype == torch.float8_e4m3fn
    assert k_cache.dtype == v_cache.dtype
    block_d = triton.next_power_of_2(head_dim)
    grid = (num_tokens, 2 * num_kv_heads)

    _fused_quant_store_kv_kernel[grid](
        k3,
        v3,
        k_cache,
        v_cache,
        out_loc,
        k3.stride(0),
        k3.stride(1),
        v3.stride(0),
        v3.stride(1),
        k_cache.stride(0),
        k_cache.stride(1),
        v_cache.stride(0),
        v_cache.stride(1),
        1.0 / float(k_scale),
        1.0 / float(v_scale),
        NUM_KV_HEADS=num_kv_heads,
        HEAD_DIM=head_dim,
        BLOCK_D=block_d,
        NEED_MASK=(block_d != head_dim),
        IS_FP8=is_fp8,
        num_warps=_select_num_warps(head_dim),
    )


# ==============================================================================
# V2 Helper: Fused Q-Norm + Q-RoPE (in-place, BF16/FP16)
# ==============================================================================


@triton.jit
def _fused_q_norm_rope_kernel(
    q_ptr,
    pos_ptr,
    cos_sin_ptr,
    q_norm_w_ptr,
    q_stride_t,
    q_stride_h,
    cs_stride_t,
    q_eps,
    HEAD_DIM: tl.constexpr,
    HALF_DIM: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
    NEED_MASK: tl.constexpr,
    HAS_Q_NORM: tl.constexpr,
):
    pid_t = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    pos = tl.load(pos_ptr + pid_t).to(tl.int64)

    offs = tl.arange(0, BLOCK_HALF)
    mask = offs < HALF_DIM

    base_q = q_ptr + pid_t * q_stride_t + h * q_stride_h
    if NEED_MASK:
        x_lo = tl.load(base_q + offs, mask=mask, other=0.0).to(tl.float32)
        x_hi = tl.load(base_q + HALF_DIM + offs, mask=mask, other=0.0).to(tl.float32)
    else:
        x_lo = tl.load(base_q + offs).to(tl.float32)
        x_hi = tl.load(base_q + HALF_DIM + offs).to(tl.float32)

    if HAS_Q_NORM:
        sum_sq = tl.sum(x_lo * x_lo + x_hi * x_hi, axis=0)
        inv_rms = tl.rsqrt(sum_sq / HEAD_DIM + q_eps)
        if NEED_MASK:
            w_lo = tl.load(q_norm_w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            w_hi = tl.load(q_norm_w_ptr + HALF_DIM + offs, mask=mask, other=0.0).to(tl.float32)
        else:
            w_lo = tl.load(q_norm_w_ptr + offs).to(tl.float32)
            w_hi = tl.load(q_norm_w_ptr + HALF_DIM + offs).to(tl.float32)
        x_lo = x_lo * inv_rms * w_lo
        x_hi = x_hi * inv_rms * w_hi

    base_cs = cos_sin_ptr + pos * cs_stride_t
    if NEED_MASK:
        cos = tl.load(base_cs + offs, mask=mask, other=1.0).to(tl.float32)
        sin = tl.load(base_cs + HALF_DIM + offs, mask=mask, other=0.0).to(tl.float32)
    else:
        cos = tl.load(base_cs + offs).to(tl.float32)
        sin = tl.load(base_cs + HALF_DIM + offs).to(tl.float32)

    y_lo = (x_lo * cos - x_hi * sin).to(q_ptr.dtype.element_ty)
    y_hi = (x_hi * cos + x_lo * sin).to(q_ptr.dtype.element_ty)

    if NEED_MASK:
        tl.store(base_q + offs, y_lo, mask=mask)
        tl.store(base_q + HALF_DIM + offs, y_hi, mask=mask)
    else:
        tl.store(base_q + offs, y_lo)
        tl.store(base_q + HALF_DIM + offs, y_hi)


def fused_q_norm_rope_triton(
    q: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    num_qo_heads: int,
    head_dim: int,
    q_norm_weight: torch.Tensor | None = None,
    q_eps: float = 1e-6,
) -> None:
    """In-place fused Q-Norm (optional) + NeoX RoPE on Q (keeps Q dtype, e.g. BF16)."""
    num_tokens = q.shape[0]
    if num_tokens == 0:
        return
    assert head_dim % 2 == 0
    q3 = _as_3d(q, num_qo_heads, head_dim)
    assert q3.stride(2) == 1
    half_dim = head_dim // 2
    block_half = triton.next_power_of_2(half_dim)
    has_q_norm = q_norm_weight is not None
    w_ptr = q_norm_weight if has_q_norm else q3

    grid = (num_tokens, num_qo_heads)
    _fused_q_norm_rope_kernel[grid](
        q3,
        positions,
        cos_sin_cache,
        w_ptr,
        q3.stride(0),
        q3.stride(1),
        cos_sin_cache.stride(0),
        float(q_eps),
        HEAD_DIM=head_dim,
        HALF_DIM=half_dim,
        BLOCK_HALF=block_half,
        NEED_MASK=(block_half != half_dim),
        HAS_Q_NORM=has_q_norm,
        num_warps=_select_num_warps(head_dim),
    )


# ==============================================================================
# V2: Fused K-Norm + K-RoPE + K Quant/Store + V Quant/Store
# ==============================================================================


@triton.jit
def _fused_kv_norm_rope_store_kernel(
    k_ptr,
    v_ptr,
    k_cache_ptr,
    v_cache_ptr,
    out_loc_ptr,
    pos_ptr,
    cos_sin_ptr,
    k_norm_w_ptr,
    k_stride_t,
    k_stride_h,
    v_stride_t,
    v_stride_h,
    kc_stride_t,
    kc_stride_h,
    vc_stride_t,
    vc_stride_h,
    cs_stride_t,
    k_eps,
    k_inv_scale,
    v_inv_scale,
    NUM_KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HALF_DIM: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
    NEED_MASK: tl.constexpr,
    HAS_K_NORM: tl.constexpr,
    IS_FP8: tl.constexpr,
):
    pid_t = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1)
    slot = tl.load(out_loc_ptr + pid_t).to(tl.int64)

    offs = tl.arange(0, BLOCK_HALF)
    mask = offs < HALF_DIM

    if pid_h < NUM_KV_HEADS:
        h = pid_h.to(tl.int64)
        pos = tl.load(pos_ptr + pid_t).to(tl.int64)
        base_k = k_ptr + pid_t * k_stride_t + h * k_stride_h
        if NEED_MASK:
            x_lo = tl.load(base_k + offs, mask=mask, other=0.0).to(tl.float32)
            x_hi = tl.load(base_k + HALF_DIM + offs, mask=mask, other=0.0).to(tl.float32)
        else:
            x_lo = tl.load(base_k + offs).to(tl.float32)
            x_hi = tl.load(base_k + HALF_DIM + offs).to(tl.float32)

        if HAS_K_NORM:
            sum_sq = tl.sum(x_lo * x_lo + x_hi * x_hi, axis=0)
            inv_rms = tl.rsqrt(sum_sq / HEAD_DIM + k_eps)
            if NEED_MASK:
                w_lo = tl.load(k_norm_w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
                w_hi = tl.load(k_norm_w_ptr + HALF_DIM + offs, mask=mask, other=0.0).to(tl.float32)
            else:
                w_lo = tl.load(k_norm_w_ptr + offs).to(tl.float32)
                w_hi = tl.load(k_norm_w_ptr + HALF_DIM + offs).to(tl.float32)
            x_lo = x_lo * inv_rms * w_lo
            x_hi = x_hi * inv_rms * w_hi

        base_cs = cos_sin_ptr + pos * cs_stride_t
        if NEED_MASK:
            cos = tl.load(base_cs + offs, mask=mask, other=1.0).to(tl.float32)
            sin = tl.load(base_cs + HALF_DIM + offs, mask=mask, other=0.0).to(tl.float32)
        else:
            cos = tl.load(base_cs + offs).to(tl.float32)
            sin = tl.load(base_cs + HALF_DIM + offs).to(tl.float32)

        y_lo = x_lo * cos - x_hi * sin
        y_hi = x_hi * cos + x_lo * sin

        if IS_FP8:
            out_lo = tl.clamp(y_lo * k_inv_scale, -448.0, 448.0).to(tl.float8e4nv)
            out_hi = tl.clamp(y_hi * k_inv_scale, -448.0, 448.0).to(tl.float8e4nv)
        else:
            out_lo = y_lo.to(k_cache_ptr.dtype.element_ty)
            out_hi = y_hi.to(k_cache_ptr.dtype.element_ty)

        dst_k = k_cache_ptr + slot * kc_stride_t + h * kc_stride_h
        if NEED_MASK:
            tl.store(dst_k + offs, out_lo, mask=mask)
            tl.store(dst_k + HALF_DIM + offs, out_hi, mask=mask)
        else:
            tl.store(dst_k + offs, out_lo)
            tl.store(dst_k + HALF_DIM + offs, out_hi)
    else:
        h = (pid_h - NUM_KV_HEADS).to(tl.int64)
        base_v = v_ptr + pid_t * v_stride_t + h * v_stride_h
        if NEED_MASK:
            v_lo = tl.load(base_v + offs, mask=mask, other=0.0)
            v_hi = tl.load(base_v + HALF_DIM + offs, mask=mask, other=0.0)
        else:
            v_lo = tl.load(base_v + offs)
            v_hi = tl.load(base_v + HALF_DIM + offs)

        if IS_FP8:
            out_lo = tl.clamp(v_lo.to(tl.float32) * v_inv_scale, -448.0, 448.0).to(tl.float8e4nv)
            out_hi = tl.clamp(v_hi.to(tl.float32) * v_inv_scale, -448.0, 448.0).to(tl.float8e4nv)
        else:
            out_lo = v_lo.to(v_cache_ptr.dtype.element_ty)
            out_hi = v_hi.to(v_cache_ptr.dtype.element_ty)

        dst_v = v_cache_ptr + slot * vc_stride_t + h * vc_stride_h
        if NEED_MASK:
            tl.store(dst_v + offs, out_lo, mask=mask)
            tl.store(dst_v + HALF_DIM + offs, out_hi, mask=mask)
        else:
            tl.store(dst_v + offs, out_lo)
            tl.store(dst_v + HALF_DIM + offs, out_hi)


def fused_kv_norm_rope_store_triton(
    k: torch.Tensor,
    v: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    out_loc: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    k_norm_weight: torch.Tensor | None = None,
    k_eps: float = 1e-6,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
) -> None:
    """V2 fused kernel: K-Norm (optional) + K-RoPE + K quant/store and V quant/store."""
    num_tokens = k.shape[0]
    if num_tokens == 0:
        return
    assert k_cache.ndim == 3 and v_cache.ndim == 3
    num_kv_heads, head_dim = k_cache.shape[1], k_cache.shape[2]
    assert head_dim % 2 == 0
    k3 = _as_3d(k, num_kv_heads, head_dim)
    v3 = _as_3d(v, num_kv_heads, head_dim)
    assert k3.stride(2) == 1 and v3.stride(2) == 1
    assert k_cache.stride(2) == 1 and v_cache.stride(2) == 1

    is_fp8 = k_cache.dtype == torch.float8_e4m3fn
    assert k_cache.dtype == v_cache.dtype
    half_dim = head_dim // 2
    block_half = triton.next_power_of_2(half_dim)
    has_k_norm = k_norm_weight is not None
    w_ptr = k_norm_weight if has_k_norm else k3

    grid = (num_tokens, 2 * num_kv_heads)
    _fused_kv_norm_rope_store_kernel[grid](
        k3,
        v3,
        k_cache,
        v_cache,
        out_loc,
        positions,
        cos_sin_cache,
        w_ptr,
        k3.stride(0),
        k3.stride(1),
        v3.stride(0),
        v3.stride(1),
        k_cache.stride(0),
        k_cache.stride(1),
        v_cache.stride(0),
        v_cache.stride(1),
        cos_sin_cache.stride(0),
        float(k_eps),
        1.0 / float(k_scale),
        1.0 / float(v_scale),
        NUM_KV_HEADS=num_kv_heads,
        HEAD_DIM=head_dim,
        HALF_DIM=half_dim,
        BLOCK_HALF=block_half,
        NEED_MASK=(block_half != half_dim),
        HAS_K_NORM=has_k_norm,
        IS_FP8=is_fp8,
        num_warps=_select_num_warps(head_dim),
    )


# ==============================================================================
# V3: Fully Fused Q-Norm + Q-RoPE + K-Norm + K-RoPE + K/V Quant + Paged Store
# ==============================================================================


@triton.jit
def _fused_qkv_norm_rope_store_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    k_cache_ptr,
    v_cache_ptr,
    out_loc_ptr,
    pos_ptr,
    cos_sin_ptr,
    q_norm_w_ptr,
    k_norm_w_ptr,
    q_stride_t,
    q_stride_h,
    k_stride_t,
    k_stride_h,
    v_stride_t,
    v_stride_h,
    kc_stride_t,
    kc_stride_h,
    vc_stride_t,
    vc_stride_h,
    cs_stride_t,
    q_eps,
    k_eps,
    k_inv_scale,
    v_inv_scale,
    NUM_QO_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HALF_DIM: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
    NEED_MASK: tl.constexpr,
    HAS_Q_NORM: tl.constexpr,
    HAS_K_NORM: tl.constexpr,
    IS_FP8: tl.constexpr,
):
    pid_t = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1)

    offs = tl.arange(0, BLOCK_HALF)
    mask = offs < HALF_DIM

    if pid_h < NUM_QO_HEADS:
        # ---- Q branch: Q-Norm + Q-RoPE, written in-place in Q dtype (BF16/FP16) ----
        h = pid_h.to(tl.int64)
        pos = tl.load(pos_ptr + pid_t).to(tl.int64)
        base_q = q_ptr + pid_t * q_stride_t + h * q_stride_h
        if NEED_MASK:
            x_lo = tl.load(base_q + offs, mask=mask, other=0.0).to(tl.float32)
            x_hi = tl.load(base_q + HALF_DIM + offs, mask=mask, other=0.0).to(tl.float32)
        else:
            x_lo = tl.load(base_q + offs).to(tl.float32)
            x_hi = tl.load(base_q + HALF_DIM + offs).to(tl.float32)

        if HAS_Q_NORM:
            sum_sq = tl.sum(x_lo * x_lo + x_hi * x_hi, axis=0)
            inv_rms = tl.rsqrt(sum_sq / HEAD_DIM + q_eps)
            if NEED_MASK:
                w_lo = tl.load(q_norm_w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
                w_hi = tl.load(q_norm_w_ptr + HALF_DIM + offs, mask=mask, other=0.0).to(tl.float32)
            else:
                w_lo = tl.load(q_norm_w_ptr + offs).to(tl.float32)
                w_hi = tl.load(q_norm_w_ptr + HALF_DIM + offs).to(tl.float32)
            x_lo = x_lo * inv_rms * w_lo
            x_hi = x_hi * inv_rms * w_hi

        base_cs = cos_sin_ptr + pos * cs_stride_t
        if NEED_MASK:
            cos = tl.load(base_cs + offs, mask=mask, other=1.0).to(tl.float32)
            sin = tl.load(base_cs + HALF_DIM + offs, mask=mask, other=0.0).to(tl.float32)
        else:
            cos = tl.load(base_cs + offs).to(tl.float32)
            sin = tl.load(base_cs + HALF_DIM + offs).to(tl.float32)

        y_lo = (x_lo * cos - x_hi * sin).to(q_ptr.dtype.element_ty)
        y_hi = (x_hi * cos + x_lo * sin).to(q_ptr.dtype.element_ty)

        if NEED_MASK:
            tl.store(base_q + offs, y_lo, mask=mask)
            tl.store(base_q + HALF_DIM + offs, y_hi, mask=mask)
        else:
            tl.store(base_q + offs, y_lo)
            tl.store(base_q + HALF_DIM + offs, y_hi)

    elif pid_h < NUM_QO_HEADS + NUM_KV_HEADS:
        # ---- K branch: K-Norm + K-RoPE + (FP8 Quant) + Paged Store ----
        h = (pid_h - NUM_QO_HEADS).to(tl.int64)
        pos = tl.load(pos_ptr + pid_t).to(tl.int64)
        slot = tl.load(out_loc_ptr + pid_t).to(tl.int64)
        base_k = k_ptr + pid_t * k_stride_t + h * k_stride_h
        if NEED_MASK:
            x_lo = tl.load(base_k + offs, mask=mask, other=0.0).to(tl.float32)
            x_hi = tl.load(base_k + HALF_DIM + offs, mask=mask, other=0.0).to(tl.float32)
        else:
            x_lo = tl.load(base_k + offs).to(tl.float32)
            x_hi = tl.load(base_k + HALF_DIM + offs).to(tl.float32)

        if HAS_K_NORM:
            sum_sq = tl.sum(x_lo * x_lo + x_hi * x_hi, axis=0)
            inv_rms = tl.rsqrt(sum_sq / HEAD_DIM + k_eps)
            if NEED_MASK:
                w_lo = tl.load(k_norm_w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
                w_hi = tl.load(k_norm_w_ptr + HALF_DIM + offs, mask=mask, other=0.0).to(tl.float32)
            else:
                w_lo = tl.load(k_norm_w_ptr + offs).to(tl.float32)
                w_hi = tl.load(k_norm_w_ptr + HALF_DIM + offs).to(tl.float32)
            x_lo = x_lo * inv_rms * w_lo
            x_hi = x_hi * inv_rms * w_hi

        base_cs = cos_sin_ptr + pos * cs_stride_t
        if NEED_MASK:
            cos = tl.load(base_cs + offs, mask=mask, other=1.0).to(tl.float32)
            sin = tl.load(base_cs + HALF_DIM + offs, mask=mask, other=0.0).to(tl.float32)
        else:
            cos = tl.load(base_cs + offs).to(tl.float32)
            sin = tl.load(base_cs + HALF_DIM + offs).to(tl.float32)

        y_lo = x_lo * cos - x_hi * sin
        y_hi = x_hi * cos + x_lo * sin

        if IS_FP8:
            out_lo = tl.clamp(y_lo * k_inv_scale, -448.0, 448.0).to(tl.float8e4nv)
            out_hi = tl.clamp(y_hi * k_inv_scale, -448.0, 448.0).to(tl.float8e4nv)
        else:
            out_lo = y_lo.to(k_cache_ptr.dtype.element_ty)
            out_hi = y_hi.to(k_cache_ptr.dtype.element_ty)

        dst_k = k_cache_ptr + slot * kc_stride_t + h * kc_stride_h
        if NEED_MASK:
            tl.store(dst_k + offs, out_lo, mask=mask)
            tl.store(dst_k + HALF_DIM + offs, out_hi, mask=mask)
        else:
            tl.store(dst_k + offs, out_lo)
            tl.store(dst_k + HALF_DIM + offs, out_hi)

    else:
        # ---- V branch: (FP8 Quant) + Paged Store ----
        h = (pid_h - NUM_QO_HEADS - NUM_KV_HEADS).to(tl.int64)
        slot = tl.load(out_loc_ptr + pid_t).to(tl.int64)
        base_v = v_ptr + pid_t * v_stride_t + h * v_stride_h
        if NEED_MASK:
            v_lo = tl.load(base_v + offs, mask=mask, other=0.0)
            v_hi = tl.load(base_v + HALF_DIM + offs, mask=mask, other=0.0)
        else:
            v_lo = tl.load(base_v + offs)
            v_hi = tl.load(base_v + HALF_DIM + offs)

        if IS_FP8:
            out_lo = tl.clamp(v_lo.to(tl.float32) * v_inv_scale, -448.0, 448.0).to(tl.float8e4nv)
            out_hi = tl.clamp(v_hi.to(tl.float32) * v_inv_scale, -448.0, 448.0).to(tl.float8e4nv)
        else:
            out_lo = v_lo.to(v_cache_ptr.dtype.element_ty)
            out_hi = v_hi.to(v_cache_ptr.dtype.element_ty)

        dst_v = v_cache_ptr + slot * vc_stride_t + h * vc_stride_h
        if NEED_MASK:
            tl.store(dst_v + offs, out_lo, mask=mask)
            tl.store(dst_v + HALF_DIM + offs, out_hi, mask=mask)
        else:
            tl.store(dst_v + offs, out_lo)
            tl.store(dst_v + HALF_DIM + offs, out_hi)


def fused_qkv_norm_rope_store_triton(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    out_loc: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    num_qo_heads: int,
    q_norm_weight: torch.Tensor | None = None,
    k_norm_weight: torch.Tensor | None = None,
    q_eps: float = 1e-6,
    k_eps: float = 1e-6,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
) -> None:
    """V3 single-kernel fusion: Q-Norm + Q-RoPE (in-place BF16/FP16) + K-Norm + K-RoPE + K/V quant & paged store."""
    num_tokens = q.shape[0]
    if num_tokens == 0:
        return
    assert k_cache.ndim == 3 and v_cache.ndim == 3
    num_kv_heads, head_dim = k_cache.shape[1], k_cache.shape[2]
    assert head_dim % 2 == 0
    q3 = _as_3d(q, num_qo_heads, head_dim)
    k3 = _as_3d(k, num_kv_heads, head_dim)
    v3 = _as_3d(v, num_kv_heads, head_dim)
    assert q3.stride(2) == 1 and k3.stride(2) == 1 and v3.stride(2) == 1
    assert k_cache.stride(2) == 1 and v_cache.stride(2) == 1

    is_fp8 = k_cache.dtype == torch.float8_e4m3fn
    assert k_cache.dtype == v_cache.dtype
    half_dim = head_dim // 2
    block_half = triton.next_power_of_2(half_dim)
    has_q_norm = q_norm_weight is not None
    has_k_norm = k_norm_weight is not None
    qw_ptr = q_norm_weight if has_q_norm else q3
    kw_ptr = k_norm_weight if has_k_norm else k3

    grid = (num_tokens, num_qo_heads + 2 * num_kv_heads)
    _fused_qkv_norm_rope_store_kernel[grid](
        q3,
        k3,
        v3,
        k_cache,
        v_cache,
        out_loc,
        positions,
        cos_sin_cache,
        qw_ptr,
        kw_ptr,
        q3.stride(0),
        q3.stride(1),
        k3.stride(0),
        k3.stride(1),
        v3.stride(0),
        v3.stride(1),
        k_cache.stride(0),
        k_cache.stride(1),
        v_cache.stride(0),
        v_cache.stride(1),
        cos_sin_cache.stride(0),
        float(q_eps),
        float(k_eps),
        1.0 / float(k_scale),
        1.0 / float(v_scale),
        NUM_QO_HEADS=num_qo_heads,
        NUM_KV_HEADS=num_kv_heads,
        HEAD_DIM=head_dim,
        HALF_DIM=half_dim,
        BLOCK_HALF=block_half,
        NEED_MASK=(block_half != half_dim),
        HAS_Q_NORM=has_q_norm,
        HAS_K_NORM=has_k_norm,
        IS_FP8=is_fp8,
        num_warps=_select_num_warps(head_dim),
    )


__all__ = [
    "fused_quant_store_kv_triton",
    "fused_q_norm_rope_triton",
    "fused_kv_norm_rope_store_triton",
    "fused_qkv_norm_rope_store_triton",
]
