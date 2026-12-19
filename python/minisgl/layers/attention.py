from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from minisgl.core import get_global_ctx
from minisgl.distributed import get_tp_info
from minisgl.utils import div_even

from .base import StateLessOP
from .rotary import get_rope

if TYPE_CHECKING:
    from minisgl.layers import RMSNorm
    from minisgl.models import RotaryConfig


class AttentionLayer(StateLessOP):
    def __init__(
        self,
        layer_id: int,
        num_qo_heads: int,
        num_kv_heads: int,
        head_dim: int,
        rotary_config: RotaryConfig,
        q_norm: RMSNorm | None = None,
        k_norm: RMSNorm | None = None,
    ):
        assert num_qo_heads % num_kv_heads == 0
        self.layer_id = layer_id
        self.head_dim = head_dim
        tp_size = get_tp_info().size
        self.num_qo_heads = div_even(num_qo_heads, tp_size)
        self.num_kv_heads = div_even(num_kv_heads, tp_size, allow_replicate=True)
        self.qo_attn_dim = self.num_qo_heads * head_dim
        self.kv_attn_dim = self.num_kv_heads * head_dim
        self.rotary = get_rope(
            head_dim=head_dim,
            rotary_dim=rotary_config.rotary_dim,
            max_position=rotary_config.max_position,
            base=rotary_config.base,
            rope_scaling=tuple(rotary_config.scaling.items()) if rotary_config.scaling else None,
        )
        self.q_norm = q_norm
        self.k_norm = k_norm

    def forward(self, qkv: torch.Tensor) -> torch.Tensor:
        ctx = get_global_ctx()
        q, k, v = qkv.split([self.qo_attn_dim, self.kv_attn_dim, self.kv_attn_dim], dim=-1)
        fusion_mode = ctx.kv_fusion_mode

        if fusion_mode == "v3":
            ctx.kv_cache.store_qkv_norm_rope(
                q=q,
                k=k,
                v=v,
                out_loc=ctx.batch.out_loc,
                layer_id=self.layer_id,
                positions=ctx.batch.positions,
                cos_sin_cache=self.rotary._cos_sin_cache,
                num_qo_heads=self.num_qo_heads,
                q_norm_weight=self.q_norm.weight if self.q_norm is not None else None,
                k_norm_weight=self.k_norm.weight if self.k_norm is not None else None,
                q_eps=self.q_norm.eps if self.q_norm is not None else 1e-6,
                k_eps=self.k_norm.eps if self.k_norm is not None else 1e-6,
            )
            q = q.view(-1, self.num_qo_heads, self.head_dim)
            o = ctx.attn_backend.forward(q, None, None, self.layer_id, ctx.batch)
            return o.view(-1, self.qo_attn_dim)

        if fusion_mode == "v2":
            from minisgl.kernel import fused_q_norm_rope_triton

            fused_q_norm_rope_triton(
                q=q,
                positions=ctx.batch.positions,
                cos_sin_cache=self.rotary._cos_sin_cache,
                num_qo_heads=self.num_qo_heads,
                head_dim=self.head_dim,
                q_norm_weight=self.q_norm.weight if self.q_norm is not None else None,
                q_eps=self.q_norm.eps if self.q_norm is not None else 1e-6,
            )
            ctx.kv_cache.store_kv_norm_rope(
                k=k,
                v=v,
                out_loc=ctx.batch.out_loc,
                layer_id=self.layer_id,
                positions=ctx.batch.positions,
                cos_sin_cache=self.rotary._cos_sin_cache,
                k_norm_weight=self.k_norm.weight if self.k_norm is not None else None,
                k_eps=self.k_norm.eps if self.k_norm is not None else 1e-6,
            )
            q = q.view(-1, self.num_qo_heads, self.head_dim)
            o = ctx.attn_backend.forward(q, None, None, self.layer_id, ctx.batch)
            return o.view(-1, self.qo_attn_dim)

        if self.q_norm is not None:
            self.q_norm.forward_inplace(q.view(-1, self.num_qo_heads, self.head_dim))
        if self.k_norm is not None:
            self.k_norm.forward_inplace(k.view(-1, self.num_kv_heads, self.head_dim))
        q, k = self.rotary.forward(ctx.batch.positions, q, k)
        q = q.view(-1, self.num_qo_heads, self.head_dim)
        o = ctx.attn_backend.forward(q, k, v, self.layer_id, ctx.batch)
        return o.view(-1, self.qo_attn_dim)
