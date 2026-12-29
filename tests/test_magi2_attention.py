# SPDX-License-Identifier: Apache-2.0
"""Host orchestration tests. Numerical FA3/MATE tests live with the operator."""

import sys
from types import SimpleNamespace

import pytest
import torch

from lightx2v_fl import dispatch
from lightx2v_fl.models.magi2 import attention


def _shards():
    q = torch.ones(5, 4, 8, dtype=torch.bfloat16)
    k = torch.arange(5 * 8, dtype=q.dtype).view(5, 1, 8)
    return q, k, -k


@pytest.fixture
def install_provider(monkeypatch):
    monkeypatch.setattr(dispatch.backends, "load_flaggems", lambda: None)

    def install(fn):
        monkeypatch.setattr(
            dispatch.backends,
            "load_flagomni",
            lambda: SimpleNamespace(full_attention=fn),
        )

    return install


@pytest.mark.parametrize(
    "rank,used,local", [(0, 8, 5), (1, 8, 3), (1, 5, 0), (0, 0, 0), (1, 10, 5)]
)
def test_context_exchange_order_and_padded_rank(
    monkeypatch, install_provider, rank, used, local
):
    q, k, v = _shards()
    group, sinks = object(), torch.ones(4)
    events = []
    monkeypatch.setattr(attention.dist, "get_world_size", lambda _: 2)
    monkeypatch.setattr(attention.dist, "get_rank", lambda _: rank)

    def gather(out, packed, *, group):
        assert group is cp
        assert torch.equal(packed[:, :1], k) and torch.equal(packed[:, 1:], v)
        out[:5].copy_(packed)
        out[5:].copy_(packed + 1)
        events.append("gather")

    def provider(query, keys, values, **params):
        events.append("operator")
        assert query is q and params["sinks"] is sinks
        assert params["q_used"] == local and params["kv_used"] == used
        assert params["scale"] == 0.125
        assert torch.equal(keys, torch.cat((k, k + 1)))
        assert torch.equal(values, torch.cat((v, v + 1)))
        return query.clone()

    cp = group
    monkeypatch.setattr(attention.dist, "all_gather_into_tensor", gather)
    install_provider(provider)
    out = attention.context_attention(q, k, v, sinks, used, 0.125, group)
    assert events == (["gather", "operator"] if local else ["gather"])
    assert torch.equal(out, q if local else torch.zeros_like(q))


def test_bad_shard_rejected_before_exchange(monkeypatch):
    monkeypatch.setattr(attention.dist, "get_world_size", lambda _: 2)
    monkeypatch.setattr(attention.dist, "get_rank", lambda _: 0)
    monkeypatch.setattr(
        attention.dist,
        "all_gather_into_tensor",
        lambda *a, **kw: pytest.fail("submitted"),
    )
    q, k, v = _shards()
    for keys, used in ((k, 11), (k, 1.5), (k, -1), (k.float(), 8), (k[:-1], 7)):
        with pytest.raises(ValueError):
            attention.context_attention(q, keys, v, None, used, 0.5, object())

    for sinks, scale in ((torch.ones(2), 1.0), (None, float("nan"))):
        with pytest.raises(ValueError):
            attention.context_attention(q, k, v, sinks, 4, scale, object())


def test_missing_or_failed_provider_never_retries(install_provider):
    calls = []

    def broken(q, k, v, **params):
        calls.append(params)
        raise RuntimeError("provider failure")

    install_provider(None)
    with pytest.raises(dispatch.NoImplementationError):
        attention.context_attention(*_shards(), None, 3, 0.5, None)
    install_provider(broken)
    with pytest.raises(RuntimeError, match="provider failure"):
        attention.context_attention(*_shards(), None, 3, 0.5, None)
    assert calls == [dict(q_used=3, kv_used=3, sinks=None, scale=0.5)]


def test_custom_op_graph_shape_and_native_sp_order(monkeypatch, install_provider):
    q, k, v = _shards()
    sp = object()
    events = []

    def prep(*args):
        assert args[-2:] == (sp, None)
        events.append("prep")
        return q.clone(), k.clone(), v.clone()

    def provider(query, keys, values, **params):
        assert params["sinks"] is None
        events.append("attention")
        return query.clone()

    def gate(out, weight, group, scheme):
        assert group is sp and scheme is None
        events.append("gate")
        return out.flatten(1).clone()

    native = SimpleNamespace(
        _get_process_group={10: sp, 20: None}.__getitem__,
        _fused_qknorm_rope_sp_prep=prep,
        _fused_sp_out_gate=gate,
    )
    monkeypatch.setitem(
        sys.modules, "lightx2v.models.networks.magi2", SimpleNamespace(kernels=native)
    )
    install_provider(provider)
    inputs = (torch.cat((q, k, v), 1).flatten(1),) + (torch.empty(0),) * 6
    meta = tuple(t.to("meta") for t in inputs)
    config = (5, 1, 4, 1, 8, 1e-6, 0.5, 10, 20)
    fake = attention.cp_attn(*meta, *config)
    assert not events
    actual = attention.cp_attn(*inputs, *config)
    assert events == ["prep", "attention", "gate"]
    assert actual.shape == fake.shape == (5, 32)
    assert actual.dtype == fake.dtype == q.dtype
    assert torch.equal(actual, q.flatten(1))


def test_attention_policy_crosses_custom_op_boundary(monkeypatch, install_provider):
    q, k, v = _shards()
    native = SimpleNamespace(
        register_process_group=lambda _: 0,
        _get_process_group=lambda _: None,
        _fused_qknorm_rope_sp_prep=lambda *args: (q.clone(), k.clone(), v.clone()),
        _fused_sp_out_gate=lambda out, *args: out.flatten(1).clone(),
    )
    monkeypatch.setitem(
        sys.modules, "lightx2v.models.networks.magi2", SimpleNamespace(kernels=native)
    )

    class Host:
        def __init__(self, config, arch):
            self.attn_type = "flash_attn3"
            self.seq_p_quant_scheme = None
            self._sink_start, self._sink_end = 0, 4
            self.num_heads, self.num_kv_heads, self.head_dim = 4, 1, 8
            self.softmax_scale = 0.5
            self.sp_group_key = 0

    class Model(attention.FullAttentionMixin, Host):
        pass

    passthrough = SimpleNamespace(apply=lambda x, _: x)
    norm = SimpleNamespace(weight=torch.ones(8), eps=1e-6)
    weights = SimpleNamespace(
        linear_qkv=passthrough,
        linear_g=passthrough,
        linear_proj=passthrough,
        q_norm=norm,
        k_norm=norm,
        sinks=SimpleNamespace(tensor=torch.zeros(1, 4)),
        num_modality=1,
    )
    events = []

    def apply(model):
        return model._infer_attention(
            weights, q.flatten(1), torch.empty(0), torch.empty(0), 5
        )

    def provider(query, *args, **kwargs):
        events.append(query)
        return query.clone()

    install_provider(provider)
    # Unrelated policy data never needs to cross the graph boundary.
    policy = {
        "full_attention": {"order": ["torch"]},
        "rms_norm": {"parameters": {"eps": object()}},
    }
    restricted = Model({"fl_dispatch": policy}, None)
    policy["full_attention"]["order"][0] = "flagomni"
    with pytest.raises(dispatch.NoImplementationError):
        apply(restricted)
    assert not events
    assert torch.equal(apply(Model({"fl_dispatch": policy}, None)), q.flatten(1))
    assert len(events) == 1
    with pytest.raises(ValueError, match="Unsupported parameters"):
        Model(
            {"fl_dispatch": {"full_attention": {"parameters": {"causal": True}}}}, None
        )

    monkeypatch.setattr(
        attention,
        "json",
        SimpleNamespace(loads=lambda _: pytest.fail("unexpected policy decode")),
    )
    assert torch.equal(apply(Model({}, None)), q.flatten(1))
    assert len(events) == 2
