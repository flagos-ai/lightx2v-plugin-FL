# SPDX-License-Identifier: Apache-2.0
"""MUSA-only adapters for the host mHC signatures."""

from lightx2v_fl.dispatch import dispatch_op


def musa_mhc_pre_norm(
    streams,
    proj_weight,
    bias,
    mhc_eps,
    out_norm_weight,
    out_norm_eps,
    modality_ids,
    mhc_num_modality,
    out_num_modality,
    *,
    dispatch_config=None,
):
    return dispatch_op(
        "mhc_pre_norm",
        streams,
        proj_weight,
        bias,
        mhc_eps,
        out_norm_weight,
        out_norm_eps,
        modality_ids,
        mhc_num_modality,
        out_num_modality,
        config={"model_cls": "magi2", "fl_dispatch": dispatch_config or {}},
        torch_impl=None,
    )


def musa_mhc_residual_mix(
    streams,
    block_out,
    h_post,
    h_res,
    sinkhorn_iters,
    eps,
    *,
    inplace=False,
    dispatch_config=None,
):
    """Forward the reuse hint. The portable provider always returns fresh storage."""
    return dispatch_op(
        "mhc_residual_mix",
        streams,
        block_out,
        h_post,
        h_res,
        sinkhorn_iters,
        eps,
        inplace=inplace,
        config={"model_cls": "magi2", "fl_dispatch": dispatch_config or {}},
        torch_impl=None,
    )
