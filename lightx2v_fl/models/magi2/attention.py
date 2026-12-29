# SPDX-License-Identifier: Apache-2.0
"""Full-attention context parallelism with original global positions and sinks."""
import torch
import torch.distributed as dist
from lightx2v.models.networks.magi2 import kernels as native


def full_attention(q, k, v, sinks, q_used, kv_used, scale):
    if q_used == 0:
        return torch.zeros_like(q)
    if not (0 < kv_used <= k.shape[0] and k.shape == v.shape):
        raise ValueError("Invalid attention extent")
    if q.device.type == "cuda":
        if not native._HAS_FA3_INTERFACE or torch.cuda.get_device_capability(q.device)[0] != 9:
            raise RuntimeError("FlagOS MAGI-2 full attention requires Hopper FA3 on CUDA")
        out, lse, *_ = native._fa3_func(
            q[None, :q_used], k[None, :kv_used], v[None, :kv_used],
            softmax_scale=scale, causal=False, return_attn_probs=True)
        out, lse = out[0], lse[0].transpose(0, 1)
    elif q.device.type in ("musa", "privateuseone"):
        from mate.mha_interface import flash_attn_varlen_func
        cu_q = torch.tensor([0, q_used], dtype=torch.int32, device=q.device)
        cu_k = torch.tensor([0, kv_used], dtype=torch.int32, device=q.device)
        out, lse, *_ = flash_attn_varlen_func(
            q[:q_used].contiguous(), k[:kv_used].contiguous(), v[:kv_used].contiguous(),
            cu_seqlens_q=cu_q, cu_seqlens_k=cu_k, max_seqlen_q=q_used,
            max_seqlen_k=kv_used, softmax_scale=scale, causal=False,
            return_softmax_lse=True)
        if lse.ndim == 3 and lse.shape[0] == 1:
            lse = lse[0]
        if lse.shape == (q.shape[1], q_used):
            lse = lse.transpose(0, 1)
    else:
        raise RuntimeError(f"Unsupported MAGI-2 attention device {q.device}")
    if lse.dtype != torch.float32 or lse.shape != (q_used, q.shape[1]):
        raise RuntimeError(f"Unexpected full-attention LSE {lse.shape} {lse.dtype}")
    if sinks is not None:
        out = (out.float() * torch.sigmoid(lse - sinks.float().unsqueeze(0)).unsqueeze(-1)).to(q.dtype)
    if q_used < q.shape[0]:
        padded = torch.zeros_like(q)
        padded[:q_used] = out
        return padded
    return out


def context_attention(q, k, v, sinks, used, scale, group):
    if group is None:
        live = used if 0 < used <= q.shape[0] else q.shape[0]
        return full_attention(q, k, v, sinks, live, live, scale)
    cp = dist.get_world_size(group)
    rank = dist.get_rank(group)
    node_tokens = q.shape[0]
    if cp < 2 or k.shape[0] != node_tokens or k.shape != v.shape:
        raise ValueError("Invalid context Q/K/V layout")
    total = cp * node_tokens
    live = used if 0 < used <= total else total
    local = max(0, min(node_tokens, live - rank * node_tokens))
    packed = torch.cat((k, v), dim=1).contiguous()
    gathered = packed.new_empty((total, packed.shape[1], packed.shape[2]))
    dist.all_gather_into_tensor(gathered, packed, group=group)
    if local == 0:
        return torch.zeros_like(q)
    heads = k.shape[1]
    return full_attention(q, gathered[:, :heads].contiguous(),
                          gathered[:, heads:].contiguous(), sinks, local, live, scale)


@torch.library.custom_op("lightx2v_fl::magi2_full_cp_attn", mutates_args=())
def cp_attn(qkv: torch.Tensor, gate: torch.Tensor, q_norm: torch.Tensor,
            k_norm: torch.Tensor, rope: torch.Tensor, ids: torch.Tensor,
            sinks: torch.Tensor, used: int, modalities: int, nq: int, nkv: int,
            dim: int, eps: float, scale: float, sp_key: int, cp_key: int) -> torch.Tensor:
    sp = native._get_process_group(sp_key)
    cp = native._get_process_group(cp_key)
    q, k, v = native._fused_qknorm_rope_sp_prep(
        qkv, q_norm, k_norm, rope, ids, modalities, nq, nkv, dim, eps, sp, None)
    out = context_attention(q, k, v, sinks if sinks.numel() else None, used, scale, cp)
    del q, k, v
    return native._fused_sp_out_gate(out, gate, sp, None)


@cp_attn.register_fake
def _cp_attn_fake(qkv, gate, q_norm, k_norm, rope, ids, sinks, used, modalities,
                  nq, nkv, dim, eps, scale, sp_key, cp_key):
    return qkv.new_empty((qkv.shape[0], nq * dim))


class FullAttentionMixin:
    def __init__(self, config, arch, **kwargs):
        super().__init__(config, arch, **kwargs)
        cp = int((config.get("parallel") or {}).get("context_p_size", 1))
        self.cp_group = config["device_mesh"].get_group("context_p") if cp > 1 else None
        self.cp_group_key = native.register_process_group(self.cp_group)

    def _infer_attention(self, attn_w, x, rope, modality_ids, used_tokens, sparse_blocks=None):
        if self.cp_group is None and x.device.type == "cuda":
            return super()._infer_attention(attn_w, x, rope, modality_ids, used_tokens, sparse_blocks)
        if self.attn_type != "flash_attn3" or self.seq_p_quant_scheme or sparse_blocks is not None:
            raise ValueError("Portable full attention requires unquantized dense attention")
        qkv = attn_w.linear_qkv.apply(x, modality_ids)
        gate = attn_w.linear_g.apply(x, modality_ids)
        sinks = attn_w.sinks.tensor
        if sinks.ndim == 2 and sinks.shape[0] == 1:
            sinks = sinks.squeeze(0)
        sinks = sinks[..., self._sink_start:self._sink_end].contiguous()
        out = cp_attn(qkv, gate, attn_w.q_norm.weight, attn_w.k_norm.weight,
                      rope, modality_ids, sinks, used_tokens, attn_w.num_modality,
                      self.num_heads, self.num_kv_heads, self.head_dim, attn_w.q_norm.eps,
                      self.softmax_scale, self.sp_group_key, self.cp_group_key)
        return attn_w.linear_proj.apply(out, modality_ids)
