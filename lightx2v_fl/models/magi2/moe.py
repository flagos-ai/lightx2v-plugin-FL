# SPDX-License-Identifier: Apache-2.0
"""Model router adapter for previously validated FlagOmni MUSA expert kernels."""
import torch
import torch.nn.functional as F
from lightx2v.models.networks.magi2 import kernels as native


@torch.library.custom_op("lightx2v_fl::magi2_musa_ranked_moe", mutates_args=())
def ranked_moe(tokens: torch.Tensor, gate: torch.Tensor, bias: torch.Tensor,
               w13: torch.Tensor, w2: torch.Tensor, topk: int, scale: float,
               normalize: bool, score_func: str, heads: int, experts: int,
               backend: str) -> torch.Tensor:
    if (tokens.device.type not in ("musa", "privateuseone") or tokens.dtype != torch.bfloat16 or
        w13.dtype != torch.bfloat16 or w2.dtype != torch.bfloat16):
        raise ValueError("MUSA MAGI-2 routed experts require BF16")
    n,h,d=tokens.shape
    inter=w13.shape[1]//2
    if h != heads or w13.shape != (heads*experts,inter*2,d) or w2.shape != (heads*experts,d,inter):
        raise ValueError("MAGI-2 expert weights do not match router shard")
    if score_func not in ("sigmoid","softmax") or not 1 <= topk <= experts:
        raise ValueError("Unsupported expert score function or topk")
    if backend=="mate_grouped":
        from flag_omni.runtime.backend._mthreads.lightx2v.magi2 import vendor_moe
        run,workspace=vendor_moe.forward,vendor_moe.required_workspace
    elif backend=="flagtree":
        from flag_omni.lightx2v.magi2 import moe_candidate
        run,workspace=moe_candidate.forward,moe_candidate.workspace_bytes
    else:
        raise ValueError(f"Unsupported MAGI-2 MUSA provider {backend}")
    limit=2<<30
    chunk=min(max(1,n),8192)
    while workspace(chunk,h,topk,d,inter,experts)>limit and chunk>1:
        chunk=max(1,chunk//2)
    if workspace(chunk,h,topk,d,inter,experts)>limit:
        raise RuntimeError("Expert workspace exceeds fixed admission budget")
    out=torch.empty_like(tokens)
    gate_t=gate.view(heads,experts,d).transpose(1,2).float()
    for start in range(0,n,chunk):
        x=tokens[start:start+chunk].contiguous()
        # Same unquantized original router: biased selection, unbiased probabilities.
        logits=torch.bmm(x.float().transpose(0,1),gate_t)
        scores=F.softmax(logits,dim=-1) if score_func=="softmax" else logits.sigmoid()
        ids=torch.topk(scores+bias.view(heads,1,experts),k=topk,dim=-1,sorted=False)[1]
        p=scores.gather(-1,ids)
        if normalize and topk>1:
            p=F.normalize(p,p=1,dim=-1,eps=native.ROUTE_NORM_EPS)
        p=(p*scale).contiguous()
        out[start:start+len(x)]=run(x,w13,w2,ids.int().contiguous(),p,limit)
    return out


@ranked_moe.register_fake
def _ranked_moe_fake(tokens,gate,bias,w13,w2,topk,scale,normalize,score_func,heads,experts,backend):
    return torch.empty_like(tokens)


def selected_ranked_moe(original,config_state):
    def run(tokens,gate3,gate_fp32,expert_bias,w13,w2,top_k,route_scale,route_norm,score_func,
            num_heads,num_experts,w13_scale=None,w2_scale=None,activation_qmax=None):
        backend=config_state.get("musa_moe_backend","mate_grouped")
        if tokens.device.type not in ("musa","privateuseone") or backend=="native":
            return original(tokens,gate3,gate_fp32,expert_bias,w13,w2,top_k,route_scale,route_norm,
                            score_func,num_heads,num_experts,w13_scale,w2_scale,activation_qmax)
        if w13_scale is not None or w2_scale is not None or activation_qmax is not None:
            raise ValueError("This MAGI-2 MUSA expert provider requires BF16")
        return ranked_moe(tokens,gate_fp32,expert_bias,w13,w2,top_k,route_scale,route_norm,
                          score_func,num_heads,num_experts,backend)
    return run
