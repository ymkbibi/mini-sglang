from __future__ import annotations

import math
from typing import Sequence, Tuple

import torch
from minisgl.distributed import get_tp_info
from minisgl.utils import div_even

from .base import BaseKVCachePool

FP8_E4M3_MAX = float(torch.finfo(torch.float8_e4m3fn).max)  # 448.0


def _normalize_scales(
    scale: float | Sequence[float], num_layers: int, name: str
) -> Tuple[float, ...]:
    if isinstance(scale, (int, float)):
        s = float(scale)
        if not math.isfinite(s) or s <= 0.0:
            raise ValueError(f"{name} must be finite and > 0, got {scale}")
        return (s,) * num_layers
    scales = tuple(float(s) for s in scale)
    if len(scales) != num_layers:
        raise ValueError(f"{name} length ({len(scales)}) must match num_layers ({num_layers})")
    for i, s in enumerate(scales):
        if not math.isfinite(s) or s <= 0.0:
            raise ValueError(f"{name}[{i}] must be finite and > 0, got {s}")
    return scales


def quantize_fp8_e4m3(x: torch.Tensor, scale: float) -> torch.Tensor:
    """Quantize tensor to FP8 E4M3FN using static dequantization scale: x ~= scale * x_fp8."""
    if scale == 1.0:
        return x.clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    return (x.float() * (1.0 / scale)).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)


class MHAKVCache(BaseKVCachePool):
    """
    Base class for key-value caches.
    This class defines the interface for key-value caches used in LLMs.
    """

    def __init__(
        self,
        num_kv_heads: int,
        num_layers: int,
        head_dim: int,
        num_pages: int,
        page_size: int,
        dtype: torch.dtype,
        device: torch.device,
        k_scale: float | Sequence[float] = 1.0,
        v_scale: float | Sequence[float] = 1.0,
        fusion_mode: str = "unfused",
    ) -> None:
        tp_info = get_tp_info()
        local_kv_heads = div_even(num_kv_heads, tp_info.size, allow_replicate=True)
        self._kv_buffer = torch.empty(
            (2, num_layers, num_pages, page_size, local_kv_heads, head_dim),
            device=device,
            dtype=dtype,
        )
        # Zero the dummy (last) page via uint8 view so uninitialized bytes (e.g. 0x7F/0xFF NaN in
        # FP8 E4M3FN) can never poison CUDA Graph capture or padded decode slots.
        if num_pages > 0:
            self._kv_buffer.view(torch.uint8)[:, :, -1].zero_()
        self._num_layers = num_layers
        self._k_buffer = self._kv_buffer[0]
        self._v_buffer = self._kv_buffer[1]
        self._device = device
        self._kv_dim = local_kv_heads * head_dim
        self._storage_shape = (num_pages * page_size, local_kv_heads, head_dim)
        self._is_fp8 = dtype == torch.float8_e4m3fn
        self._fusion_mode = fusion_mode
        self._k_scales = _normalize_scales(k_scale, num_layers, "k_scale")
        self._v_scales = _normalize_scales(v_scale, num_layers, "v_scale")
        self._k_inv_scales = tuple(1.0 / s for s in self._k_scales)
        self._v_inv_scales = tuple(1.0 / s for s in self._v_scales)

    def k_cache(self, index: int) -> torch.Tensor:
        return self._k_buffer[index]

    def v_cache(self, index: int) -> torch.Tensor:
        return self._v_buffer[index]

    def k_scale(self, index: int) -> float:
        return self._k_scales[index]

    def v_scale(self, index: int) -> float:
        return self._v_scales[index]

    def store_kv(
        self, k: torch.Tensor, v: torch.Tensor, out_loc: torch.Tensor, layer_id: int
    ) -> None:
        k_cache = self._k_buffer[layer_id].view(self._storage_shape)
        v_cache = self._v_buffer[layer_id].view(self._storage_shape)

        if self._fusion_mode == "v1":
            from minisgl.kernel import fused_quant_store_kv_triton

            fused_quant_store_kv_triton(
                k=k,
                v=v,
                k_cache=k_cache,
                v_cache=v_cache,
                out_loc=out_loc,
                k_scale=self._k_scales[layer_id],
                v_scale=self._v_scales[layer_id],
            )
            return

        from minisgl.kernel import store_cache

        if self._is_fp8:
            # Stage 1 v1 reference write path: PyTorch clamp + cast to FP8 E4M3FN, then copy via
            # uint8 byte-view through the existing warp-copy store kernel.
            k_inv = self._k_inv_scales[layer_id]
            v_inv = self._v_inv_scales[layer_id]
            if k_inv == 1.0:
                k_fp8 = k.clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
            else:
                k_fp8 = (k.float() * k_inv).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(
                    torch.float8_e4m3fn
                )
            if v_inv == 1.0:
                v_fp8 = v.clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
            else:
                v_fp8 = (v.float() * v_inv).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(
                    torch.float8_e4m3fn
                )
            store_cache(
                k_cache=k_cache.view(torch.uint8),
                v_cache=v_cache.view(torch.uint8),
                indices=out_loc,
                k=k_fp8.view(k.shape[0], self._kv_dim).view(torch.uint8),
                v=v_fp8.view(v.shape[0], self._kv_dim).view(torch.uint8),
            )
            return

        store_cache(
            k_cache=k_cache,
            v_cache=v_cache,
            indices=out_loc,
            k=k,
            v=v,
        )

    def store_kv_norm_rope(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        out_loc: torch.Tensor,
        layer_id: int,
        positions: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        k_norm_weight: torch.Tensor | None = None,
        k_eps: float = 1e-6,
    ) -> None:
        from minisgl.kernel import fused_kv_norm_rope_store_triton

        fused_kv_norm_rope_store_triton(
            k=k,
            v=v,
            k_cache=self._k_buffer[layer_id].view(self._storage_shape),
            v_cache=self._v_buffer[layer_id].view(self._storage_shape),
            out_loc=out_loc,
            positions=positions,
            cos_sin_cache=cos_sin_cache,
            k_norm_weight=k_norm_weight,
            k_eps=k_eps,
            k_scale=self._k_scales[layer_id],
            v_scale=self._v_scales[layer_id],
        )

    def store_qkv_norm_rope(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        out_loc: torch.Tensor,
        layer_id: int,
        positions: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        num_qo_heads: int,
        q_norm_weight: torch.Tensor | None = None,
        k_norm_weight: torch.Tensor | None = None,
        q_eps: float = 1e-6,
        k_eps: float = 1e-6,
    ) -> None:
        from minisgl.kernel import fused_qkv_norm_rope_store_triton

        fused_qkv_norm_rope_store_triton(
            q=q,
            k=k,
            v=v,
            k_cache=self._k_buffer[layer_id].view(self._storage_shape),
            v_cache=self._v_buffer[layer_id].view(self._storage_shape),
            out_loc=out_loc,
            positions=positions,
            cos_sin_cache=cos_sin_cache,
            num_qo_heads=num_qo_heads,
            q_norm_weight=q_norm_weight,
            k_norm_weight=k_norm_weight,
            q_eps=q_eps,
            k_eps=k_eps,
            k_scale=self._k_scales[layer_id],
            v_scale=self._v_scales[layer_id],
        )

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def dtype(self) -> torch.dtype:
        return self._kv_buffer.dtype

    @property
    def num_layers(self) -> int:
        return self._num_layers
