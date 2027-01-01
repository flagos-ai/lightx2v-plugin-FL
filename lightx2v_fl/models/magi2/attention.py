# SPDX-License-Identifier: Apache-2.0
"""Full-attention context parallelism with original global positions and sinks."""

import json
import math

import torch
import torch.distributed as dist

from lightx2v_fl.dispatch import dispatch_op, resolve_policy


def context_attention(q, k, v, sinks, used, scale, group, *, policy=""):
    """Exchange head-local K/V across CP, preserving the global token order."""
    if group is None:
        cp, rank = 1, 0
    else:
        cp, rank = dist.get_world_size(group), dist.get_rank(group)
        if cp < 2 or not 0 <= rank < cp:
            raise ValueError("Invalid context parallel group")
    # Reject malformed shards before packing (cat can silently promote dtype).
    if (
        any(
            x.ndim != 3 or x.device != q.device or x.dtype != torch.bfloat16
            for x in (q, k, v)
        )
        or k.shape != v.shape
        or q.shape[0] != k.shape[0]
        or q.shape[2] != k.shape[2]
        or not q.shape[1]
        or not k.shape[1]
        or q.shape[1] % k.shape[1]
    ):
        raise ValueError("Expected compatible BF16 context Q/K/V shards")
    node_tokens = q.shape[0]
    total = cp * node_tokens
    if type(used) is not int or not 0 <= used <= total:
        raise ValueError("Invalid global live token count")
    if type(scale) not in (int, float) or not math.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid attention scale")
    if sinks is not None and (
        sinks.shape != (q.shape[1],)
        or sinks.device != q.device
        or sinks.dtype not in (torch.float32, torch.bfloat16)
    ):
        raise ValueError("Expected one floating sink per local query head")
    local = max(0, min(node_tokens, used - rank * node_tokens))
    if group is not None:
        # Even a rank without live queries must participate in this collective.
        packed = torch.cat((k, v), dim=1).contiguous()
        gathered = packed.new_empty((total, *packed.shape[1:]))
        dist.all_gather_into_tensor(gathered, packed, group=group)
        if not local:
            return torch.zeros_like(q)
        heads = k.shape[1]
        k = gathered[:, :heads].contiguous()
        v = gathered[:, heads:].contiguous()
        del gathered, packed
    config = {"model_cls": "magi2"}
    if policy:
        config["fl_dispatch"] = {"full_attention": json.loads(policy)}
    return dispatch_op(
        "full_attention",
        q,
        k,
        v,
        sinks=sinks,
        q_used=local,
        kv_used=used,
        scale=scale,
        config=config,
        torch_impl=None,
    )


@torch.library.custom_op("lightx2v_fl::magi2_full_cp_attn", mutates_args=())
def cp_attn(
    qkv: torch.Tensor,
    gate: torch.Tensor,
    q_norm: torch.Tensor,
    k_norm: torch.Tensor,
    rope: torch.Tensor,
    ids: torch.Tensor,
    sinks: torch.Tensor,
    used: int,
    modalities: int,
    nq: int,
    nkv: int,
    dim: int,
    eps: float,
    scale: float,
    sp_key: int,
    cp_key: int,
    policy: str = "",
) -> torch.Tensor:
    from lightx2v.models.networks.magi2 import kernels as native

    sp = native._get_process_group(sp_key)
    cp = native._get_process_group(cp_key)
    q, k, v = native._fused_qknorm_rope_sp_prep(
        qkv, q_norm, k_norm, rope, ids, modalities, nq, nkv, dim, eps, sp, None
    )
    out = context_attention(
        q, k, v, sinks if sinks.numel() else None, used, scale, cp, policy=policy
    )
    del q, k, v
    return native._fused_sp_out_gate(out, gate, sp, None)


@cp_attn.register_fake
def _cp_attn_fake(
    qkv,
    gate,
    q_norm,
    k_norm,
    rope,
    ids,
    sinks,
    used,
    modalities,
    nq,
    nkv,
    dim,
    eps,
    scale,
    sp_key,
    cp_key,
    policy="",
):
    return qkv.new_empty((qkv.shape[0], nq * dim))


class FullAttentionMixin:
    def __init__(self, config, arch, **kwargs):
        from lightx2v.models.networks.magi2 import kernels as native

        # Carry only this operator's override across the custom-op boundary.
        # Validate once before initializing the host or registering groups.
        overrides = config.get("fl_dispatch", {})
        policy = ""
        if "full_attention" in overrides:
            resolve_policy("full_attention", config=config)
            policy = json.dumps(overrides["full_attention"])
        super().__init__(config, arch, **kwargs)
        self._full_attention_policy = policy
        cp = int((config.get("parallel") or {}).get("context_p_size", 1))
        self.cp_group = config["device_mesh"].get_group("context_p") if cp > 1 else None
        self.cp_group_key = native.register_process_group(self.cp_group)

    def _infer_attention(
        self, attn_w, x, rope, modality_ids, used_tokens, sparse_blocks=None
    ):
        if self.cp_group is None and x.device.type == "cuda":
            return super()._infer_attention(
                attn_w, x, rope, modality_ids, used_tokens, sparse_blocks
            )
        if (
            self.attn_type != "flash_attn3"
            or self.seq_p_quant_scheme
            or sparse_blocks is not None
        ):
            raise ValueError(
                "Portable full attention requires unquantized dense attention"
            )
        qkv = attn_w.linear_qkv.apply(x, modality_ids)
        gate = attn_w.linear_g.apply(x, modality_ids)
        sinks = attn_w.sinks.tensor
        if sinks.ndim == 2 and sinks.shape[0] == 1:
            sinks = sinks.squeeze(0)
        sinks = sinks[..., self._sink_start : self._sink_end].contiguous()
        out = cp_attn(
            qkv,
            gate,
            attn_w.q_norm.weight,
            attn_w.k_norm.weight,
            rope,
            modality_ids,
            sinks,
            used_tokens,
            attn_w.num_modality,
            self.num_heads,
            self.num_kv_heads,
            self.head_dim,
            attn_w.q_norm.eps,
            self.softmax_scale,
            self.sp_group_key,
            self.cp_group_key,
            self._full_attention_policy,
        )
        return attn_w.linear_proj.apply(out, modality_ids)
