# SPDX-License-Identifier: Apache-2.0
"""Test the plugin dispatch contract. Numerical oracles live in FlagOmni."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch


@pytest.fixture
def wiring(monkeypatch):
    from lightx2v_fl import dispatch
    from lightx2v_fl.models.magi2 import mhc

    monkeypatch.setattr(dispatch.backends, "load_flaggems", lambda: None)
    return dispatch, mhc


@pytest.mark.parametrize("hint", [False, True])
def test_mhc_public_arguments(wiring, monkeypatch, hint):
    dispatch, mhc = wiring
    pre = Mock(return_value=(object(), object(), object()))
    mix = Mock(return_value=object())
    library = SimpleNamespace(mhc_pre_norm=pre, mhc_residual_mix=mix)
    monkeypatch.setattr(dispatch.backends, "load_flagomni", lambda: library)
    x, w, b, norm, ids = (object() for _ in range(5))
    args = (x, w, b, 1e-6, norm, 1e-5, ids, 3, 1)
    prepared = mhc.musa_mhc_pre_norm(*args)
    pre.assert_called_once_with(*args)
    assert prepared is pre.return_value
    mix_args = (x, *prepared, 20, 1e-12)
    y = mhc.musa_mhc_residual_mix(*mix_args, inplace=hint)
    mix.assert_called_once_with(*mix_args, inplace=hint)
    assert y is mix.return_value


def test_mhc_missing_api_and_failure_do_not_retry(wiring, monkeypatch):
    dispatch, mhc = wiring
    provider = Mock(side_effect=RuntimeError("launch failed"))
    library = SimpleNamespace(mhc_residual_mix=provider)
    monkeypatch.setattr(dispatch.backends, "load_flagomni", lambda: library)
    with pytest.raises(dispatch.NoImplementationError, match="mhc_pre_norm"):
        mhc.musa_mhc_pre_norm(*(object() for _ in range(9)))
    with pytest.raises(RuntimeError, match="launch failed"):
        mhc.musa_mhc_residual_mix(*(object() for _ in range(4)), 20, 1e-12)
    provider.assert_called_once()


def test_mhc_real_flagomni_abi(wiring, monkeypatch):
    from flag_omni import lightx2v

    dispatch, mhc = wiring
    monkeypatch.setattr(dispatch.backends, "load_flagomni", lambda: lightx2v)
    x = torch.zeros(7, 4, 64, dtype=torch.bfloat16)
    ids = torch.arange(7) % 3
    with pytest.raises(NotImplementedError, match="CUDA or MUSA"):
        mhc.musa_mhc_pre_norm(
            x,
            torch.zeros(72, 256),
            torch.zeros(24),
            1e-6,
            torch.ones(192),
            1e-6,
            ids,
            3,
            3,
        )
    with pytest.raises(NotImplementedError, match="CUDA or MUSA"):
        mhc.musa_mhc_residual_mix(
            x, x[:, 0], torch.zeros(7, 4), torch.zeros(7, 4, 4), 20, 1e-12
        )


def test_mhc_override_cannot_select_sdpa(wiring, monkeypatch):
    dispatch, mhc = wiring
    sdpa = Mock()
    gems = SimpleNamespace(scaled_dot_product_attention=sdpa)
    monkeypatch.setattr(dispatch.backends, "load_flaggems", lambda: gems)
    with pytest.raises(dispatch.NoImplementationError, match="mhc_pre_norm"):
        mhc.musa_mhc_pre_norm(
            *(object() for _ in range(9)),
            dispatch_config={"mhc_pre_norm": {"order": ["flaggems"]}},
        )
    sdpa.assert_not_called()
