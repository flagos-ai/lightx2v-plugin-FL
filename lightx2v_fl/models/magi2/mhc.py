# SPDX-License-Identifier: Apache-2.0
"""MAGI-2 official MUSA mHC pre-normalization provider."""
import torch
import torch.nn.functional as F


def musa_mhc_pre_norm(
    streams: torch.Tensor,
    proj_weight: torch.Tensor,
    bias: torch.Tensor,
    mhc_eps: float,
    out_norm_weight: torch.Tensor,
    out_norm_eps: float,
    modality_ids: torch.Tensor,
    mhc_num_modality: int,
    out_num_modality: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Preserve the official non-CUDA fallback's intermediate rounding.

    The native fallback returns two views of the same fused projection as
    separate custom-op outputs. Torch 2.9 enforces the non-aliasing schema
    against those outputs. This provider owns independent gate storage and
    uses the native modality-run schedule without touching CUDA dispatch.
    """
    from lightx2v.models.networks.magi2.kernels import cached_modality_runs

    tokens, num_stream, hidden = streams.shape
    k_dim = num_stream * hidden
    flat = streams.reshape(tokens, k_dim).float()
    rms = flat * torch.rsqrt(flat.pow(2).mean(-1, keepdim=True) + mhc_eps)
    n_cols = proj_weight.shape[0] // mhc_num_modality
    w_f = proj_weight.float().view(mhc_num_modality, n_cols, k_dim)
    if mhc_num_modality == 1:
        fused = F.linear(rms, w_f[0]) + bias.float()
    else:
        fused = torch.empty((tokens, n_cols), dtype=torch.float32, device=streams.device)
        for start, count, mod in cached_modality_runs(modality_ids):
            fused[start : start + count] = F.linear(rms[start : start + count], w_f[mod]) + bias.float()
    h_pre, h_post, h_res = torch.split(fused, [num_stream, num_stream, num_stream * num_stream], dim=-1)
    gate = torch.sigmoid(h_pre).to(streams.dtype).float()
    x_in = torch.einsum("tn,tnc->tc", gate, streams.float()).to(streams.dtype)
    xf = x_in.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + out_norm_eps)
    if out_num_modality == 1:
        x_norm = (xf * out_norm_weight.float()).to(streams.dtype)
    else:
        w2 = out_norm_weight.float().view(out_num_modality, hidden).index_select(0, modality_ids)
        x_norm = (xf * w2).to(streams.dtype)
    return (
        x_norm,
        h_post.clone(memory_format=torch.contiguous_format),
        h_res.view(tokens, num_stream, num_stream).clone(memory_format=torch.contiguous_format),
    )


# Token-independent original residual mix is the actual large allocation.
_MAX_MHC_TOKENS = 2048

def musa_chunked_mix(original):
    """Bound the original MUSA sinkhorn/residual fallback's FP32 scratch.

    On non-CUDA the original returns new storage, even with inplace=True.
    Keep that ownership and every per-token reduction/rounding unchanged.
    """
    def mix(streams, block_out, h_post, h_res, sinkhorn_iters, eps, *, inplace=False):
        if streams.shape[0] <= _MAX_MHC_TOKENS:
            return original(streams, block_out, h_post, h_res, sinkhorn_iters, eps, inplace=inplace)
        out = torch.empty_like(streams)
        for start in range(0, len(streams), _MAX_MHC_TOKENS):
            rows = slice(start, start + _MAX_MHC_TOKENS)
            out[rows].copy_(original(
                streams[rows], block_out[rows], h_post[rows], h_res[rows],
                sinkhorn_iters, eps, inplace=False,
            ))
        return out
    return mix
