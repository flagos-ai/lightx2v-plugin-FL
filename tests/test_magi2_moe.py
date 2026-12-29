# SPDX-License-Identifier: Apache-2.0
"""Test routing policy and scheduling without importing the host or a device SDK."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from lightx2v_fl.dispatch import NoImplementationError, backends
from lightx2v_fl.models.magi2 import moe


def _call_args(n=4, h=3):
    e, d, i = 4, 2, 3
    return (
        torch.zeros(n, h, d, dtype=torch.bfloat16),
        (torch.empty(0),) * 3,
        torch.arange(h * e * d).view(h * e, d).float(),
        torch.arange(h * e).float(),
        torch.zeros(h * e, i * 2, d, dtype=torch.bfloat16),
        torch.zeros(h * e, d, i, dtype=torch.bfloat16),
        2,
        1.25,
        True,
        "sigmoid",
        h,
        e,
    )


@pytest.mark.parametrize("provider", ["native", "flagtree", "mate_grouped"])
def test_native_owns_non_musa_and_explicit_native(provider, monkeypatch):
    original = Mock(return_value=object())
    args = _call_args() + (torch.empty(0), None, 3.0)
    if provider == "native":
        monkeypatch.setattr(moe, "_on_musa", lambda x: True)
    run = moe.selected_ranked_moe(original, {"musa_moe_backend": provider})
    assert run(*args) is original.return_value
    original.assert_called_once_with(*args)


@pytest.mark.parametrize("field", ["activation_qmax", "w13_scale", "w2_scale"])
def test_reject_quantization_before_dispatch(field, monkeypatch):
    monkeypatch.setattr(moe, "_on_musa", lambda x: True)
    original = Mock()
    run = moe.selected_ranked_moe(original, {})
    with pytest.raises(ValueError, match="BF16"):
        run(*_call_args(), **{field: 0})
    original.assert_not_called()


@pytest.fixture
def provider(monkeypatch):
    monkeypatch.setattr(moe, "_on_musa", lambda x: True)
    monkeypatch.setattr(backends, "load_flaggems", lambda: None)
    library = SimpleNamespace(
        ranked_moe_workspace_bytes=Mock(return_value=1),
        ranked_moe=Mock(side_effect=lambda x, *a, **kwargs: x.clone()),
    )
    monkeypatch.setattr(backends, "load_flagomni", lambda: library)
    return library


@pytest.mark.parametrize("n", [0, 1, 8191, 8192, 8193, 16385])
def test_token_tiles_and_tail_via_dispatch(n, provider):
    args = _call_args(n)
    run = moe.selected_ranked_moe(None, {})
    out = run(*args)
    assert out.shape == args[0].shape and out is not args[0]
    calls = provider.ranked_moe.call_args_list
    assert [len(call.args[0]) for call in calls] == (
        [8192] * (n // 8192) + ([n % 8192] if n % 8192 or not n else [])
    )
    for call in calls:
        assert call.kwargs == dict(
            backend="mate_grouped",
            workspace_limit=2**31,
            scale=1.25,
            normalize=True,
            score_func="sigmoid",
        )
        assert call.args[1].shape == (3, 4, 2) and call.args[2].shape == (3, 4)


def test_dynamic_admission_preserves_head_mapping(provider, monkeypatch):
    monkeypatch.setattr(moe, "_WORKSPACE_LIMIT", 5)
    provider.ranked_moe_workspace_bytes.side_effect = (
        lambda n, h, *args, **kwargs: n + 3 * h
    )
    args = _call_args(5)

    def execute(x, gate, bias, w13, w2, k, **kwargs):
        assert gate.shape == (1, 4, 2) and w13.size(0) == w2.size(0) == 4
        assert torch.equal(gate[0, :, 0], bias[0] * 2)
        return x + bias[0, 0].to(x.dtype)

    provider.ranked_moe.side_effect = execute
    out = moe.selected_ranked_moe(None, {})(*args)
    assert torch.equal(out, torch.tensor([0, 4, 8]).view(1, 3, 1).expand_as(out))
    assert [len(call.args[0]) for call in provider.ranked_moe.call_args_list] == [
        2,
        2,
        1,
    ] * 3
    monkeypatch.setattr(moe, "_WORKSPACE_LIMIT", 3)
    with pytest.raises(RuntimeError, match="budget"):
        moe.selected_ranked_moe(None, {})(*args)
    assert provider.ranked_moe.call_count == 9


def test_policy_blocks_provider_without_execution(provider):
    state = {"fl_dispatch": {"ranked_moe": {"order": ["torch"]}}}
    with pytest.raises(NoImplementationError):
        moe.selected_ranked_moe(None, state)(*_call_args())
    provider.ranked_moe.assert_not_called()


def test_partial_launch_failure_never_retries(provider):
    provider.ranked_moe.side_effect = [
        torch.zeros(8192, 3, 2),
        RuntimeError("kernel failed"),
    ]
    original = Mock()
    with pytest.raises(RuntimeError, match="kernel failed"):
        moe.selected_ranked_moe(original, {})(*_call_args(16385))
    assert provider.ranked_moe.call_count == 2
    original.assert_not_called()


def test_fake_output_requires_no_device_import():
    x, _, gate, bias, w13, w2, *config = _call_args()
    args = tuple(t.to("meta") for t in (x, gate, bias, w13, w2))
    out = moe.ranked_moe(*args, *config, "mate_grouped")
    assert out.device.type == "meta" and out.dtype == x.dtype and out.shape == x.shape


@pytest.mark.parametrize("backend", ["mate_grouped", "flagtree"])
def test_chunk_admission_with_public_workspace_estimate(monkeypatch, backend):
    monkeypatch.setattr(backends, "load_flaggems", lambda: None)
    assert moe._chunk_shape(131072, 1, 8, 512, 2048, 256, backend, {}) == (8192, 1)
    chunk, heads = moe._chunk_shape(131072, 16, 8, 512, 2048, 256, backend, {})
    assert (chunk, heads) == ((8192, 1) if backend == "mate_grouped" else (2048, 16))


def test_reject_invalid_shard_before_dispatch(provider):
    args = list(_call_args())
    args[2] = args[2].T.contiguous()
    with pytest.raises(ValueError, match="router weights"):
        moe.selected_ranked_moe(None, {})(*args)
    provider.ranked_moe.assert_not_called()
    provider.ranked_moe_workspace_bytes.assert_not_called()


@pytest.mark.parametrize("reference", [False, True])
@pytest.mark.parametrize("musa", [False, True])
def test_native_preserves_reference_precision_and_argument_form(
    reference, musa, monkeypatch
):
    monkeypatch.setattr(moe, "_on_musa", lambda x: musa)
    original = Mock()
    run = moe.selected_ranked_moe(original, {"musa_moe_backend": "native"})
    args = _call_args()
    # Legacy call, then the current overlapped EP and explicit keyword forms.
    run(*args)
    original.assert_called_once_with(*args)
    original.reset_mock()
    run(*args, None, None, None, reference)
    original.assert_called_once_with(*args, None, None, None, reference)
    original.reset_mock()
    run(*args, reference_precision=reference)
    original.assert_called_once_with(*args, reference_precision=reference)


@pytest.mark.parametrize("provider_name", ["mate_grouped", "flagtree"])
def test_public_ep_calls_forward_musa_without_reference_mode(provider, provider_name):
    original = Mock()
    run = moe.selected_ranked_moe(original, {"musa_moe_backend": provider_name})
    args = _call_args() + (None, None, None)
    with pytest.raises(ValueError, match="magi2_reference_precision"):
        run(*args, True)
    provider.ranked_moe_workspace_bytes.assert_not_called()
    provider.ranked_moe.assert_not_called()
    run(*args, False)
    assert provider.ranked_moe.call_count == 1
    assert provider.ranked_moe.call_args.kwargs["backend"] == provider_name
    original.assert_not_called()
