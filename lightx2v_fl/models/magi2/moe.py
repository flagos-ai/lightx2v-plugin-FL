# SPDX-License-Identifier: Apache-2.0
"""Schedule local unquantized expert chunks after the model's EP exchange."""

import json

import torch

from lightx2v_fl.dispatch import dispatch_op

# Per-call MUSA admission policy. The estimate excludes model input/output
# storage and allocator/vendor internals. The token cap is a scheduling tile,
# never a limit on the total number of received tokens or a CUDA setting.
_WORKSPACE_LIMIT = 2 << 30
_TOKEN_TILE = 8192


def _chunk_shape(n, heads, topk, width, inter, experts, backend, config):
    def estimate(rows, local_heads):
        return dispatch_op(
            "ranked_moe_workspace_bytes",
            rows,
            local_heads,
            topk,
            width,
            inter,
            experts,
            backend=backend,
            config=config,
            torch_impl=None,
        )

    # MATE pads every head's expert groups. Splitting independent heads
    # first avoids paying that padding again for every smaller token tile.
    # The portable path has no such padding. Neither path repeats EP.
    h, chunk = heads, min(n, _TOKEN_TILE)
    while estimate(chunk, h) > _WORKSPACE_LIMIT:
        if h > 1 and (backend == "mate_grouped" or chunk == 1):
            h = (h + 1) // 2
        elif chunk > 1:
            chunk //= 2
        else:
            raise RuntimeError(
                "One token and head exceed the MUSA expert workspace budget"
            )
    return chunk, h


def _on_musa(tokens):
    return tokens.device.type in ("musa", "privateuseone")


@torch.library.custom_op("lightx2v_fl::magi2_musa_ranked_moe", mutates_args=())
def ranked_moe(
    tokens: torch.Tensor,
    gate: torch.Tensor,
    bias: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    topk: int,
    scale: float,
    normalize: bool,
    score_func: str,
    heads: int,
    experts: int,
    backend: str,
    policy: str = "",
) -> torch.Tensor:
    if not _on_musa(tokens):
        raise ValueError("MUSA ranked experts require MUSA tokens")
    if tokens.ndim != 3 or heads < 1 or experts < 1 or tokens.size(1) != heads:
        raise ValueError("Expected a [tokens, local heads, width] expert shard")
    n, _, d = tokens.shape
    if (
        w2.ndim != 3
        or w2.shape[:2] != (heads * experts, d)
        or w13.shape != (heads * experts, 2 * w2.size(2), d)
    ):
        raise ValueError("MAGI-2 expert weights do not match the local head shard")
    # Map the host's flattened checkpoint rows to the public per-head ABI.
    if (
        gate.shape not in ((heads * experts, d), (heads, experts, d))
        or bias.numel() != heads * experts
    ):
        raise ValueError("MAGI-2 router weights do not match the local head shard")
    gate = gate.view(heads, experts, d)
    bias = bias.view(heads, experts)
    config = {"model_cls": "magi2", "fl_dispatch": json.loads(policy) if policy else {}}

    def run(x, hs, ws):
        return dispatch_op(
            "ranked_moe",
            x,
            gate[hs],
            bias[hs],
            w13[ws],
            w2[ws],
            topk,
            scale=scale,
            normalize=normalize,
            score_func=score_func,
            backend=backend,
            workspace_limit=_WORKSPACE_LIMIT,
            config=config,
            torch_impl=None,
        )

    if n == 0:
        return run(tokens, slice(None), slice(None))
    chunk, local = _chunk_shape(n, heads, topk, d, w2.size(2), experts, backend, config)
    if n == chunk and heads == local and tokens.is_contiguous():
        return run(tokens, slice(None), slice(None))
    out = torch.empty_like(tokens)
    for head in range(0, heads, local):
        hs = slice(head, head + local)
        ws = slice(head * experts, (head + local) * experts)
        for start in range(0, n, chunk):
            rows = slice(start, start + chunk)
            out[rows, hs].copy_(run(tokens[rows, hs], hs, ws))
    return out


@ranked_moe.register_fake
def _ranked_moe_fake(
    tokens,
    gate,
    bias,
    w13,
    w2,
    topk,
    scale,
    normalize,
    score_func,
    heads,
    experts,
    backend,
    policy="",
):
    return torch.empty_like(tokens)


def selected_ranked_moe(original, config_state):
    def run(tokens, *args, **kwargs):
        backend = config_state.get("musa_moe_backend", "mate_grouped")
        if not _on_musa(tokens) or backend == "native":
            # Keep the caller's exact ABI. Older hosts omit the trailing
            # reference_precision argument. Newer ones also pass it over EP.
            return original(tokens, *args, **kwargs)
        return run_musa(backend, tokens, *args, **kwargs)

    def run_musa(
        backend,
        tokens,
        gate3,
        gate_fp32,
        expert_bias,
        w13,
        w2,
        top_k,
        route_scale,
        route_norm,
        score_func,
        num_heads,
        num_experts,
        w13_scale=None,
        w2_scale=None,
        activation_qmax=None,
        reference_precision=False,
    ):
        if reference_precision:
            raise ValueError(
                "MUSA ranked experts do not support magi2_reference_precision"
            )
        if w13_scale is not None or w2_scale is not None or activation_qmax is not None:
            raise ValueError("This MAGI-2 MUSA expert provider requires BF16")
        # A custom op accepts immutable scalar arguments, not model dictionaries.
        # Keep dispatch policy per activation, without mutable module globals.
        overrides = config_state.get("fl_dispatch")
        return ranked_moe(
            tokens,
            gate_fp32,
            expert_bias,
            w13,
            w2,
            top_k,
            route_scale,
            route_norm,
            score_func,
            num_heads,
            num_experts,
            backend,
            json.dumps(overrides) if overrides else "",
        )

    return run
