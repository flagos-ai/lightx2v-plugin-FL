"""CPU numerical contract of the official portable mHC fallback."""
import pytest
import torch


@pytest.mark.parametrize("tokens,mhc_modality,out_modality,noncontiguous", [
    (1, 1, 1, False),
    (7, 1, 3, False),
    (11, 3, 1, False),
    (19, 3, 3, False),
    (5, 3, 3, True),
])
def test_mhc_pre_norm_independent_storage_and_gold(tokens, mhc_modality, out_modality, noncontiguous):
    pytest.importorskip("lightx2v.models.networks.magi2.kernels")
    from lightx2v_fl.models.magi2.mhc import musa_mhc_pre_norm

    torch.manual_seed(31)
    hidden, streams = 64, 4
    x = (torch.randn(tokens, streams, hidden) * 0.1).to(torch.bfloat16)
    if noncontiguous:
        x = x.transpose(1, 2).contiguous().transpose(1, 2)
        assert not x.is_contiguous()
    weight = torch.randn(mhc_modality * 24, streams * hidden) * 0.003
    bias = torch.randn(24) * 0.02
    norm_weight = 1 + torch.randn(out_modality * hidden) * 0.02
    ids = torch.arange(tokens).div(2, rounding_mode="floor") % 3
    args = (x, weight, bias, 1e-6, norm_weight, 1e-6, ids, mhc_modality, out_modality)
    with torch.no_grad():
        actual = musa_mhc_pre_norm(*args)
        repeat = musa_mhc_pre_norm(*args)
    assert all(torch.equal(a, b) for a, b in zip(actual, repeat))
    assert len({a.untyped_storage().data_ptr() for a in actual}) == 3

    flat = x.double().reshape(tokens, streams * hidden)
    rms = flat / (flat.square().mean(-1, keepdim=True) + 1e-6).sqrt()
    w = weight.double().reshape(mhc_modality, 24, streams * hidden)
    logits = torch.stack([
        w[int(ids[i]) if mhc_modality > 1 else 0] @ rms[i] + bias.double()
        for i in range(tokens)
    ])
    gate = logits[:, :4].sigmoid().to(x.dtype).double()
    v = (gate[:, :, None] * x.double()).sum(1).to(x.dtype).double()
    v = v / (v.square().mean(-1, keepdim=True) + 1e-6).sqrt()
    norm_weight = norm_weight.double().reshape(out_modality, hidden)
    norm = (v * torch.stack([
        norm_weight[int(ids[i]) if out_modality > 1 else 0] for i in range(tokens)
    ])).to(x.dtype)
    gold = (norm, logits[:, 4:8], logits[:, 8:].reshape(tokens, streams, streams))
    for value, expected in zip(actual, gold):
        actual64, expected64 = value.double(), expected.double()
        err = (actual64 - expected64).square().mean().sqrt()
        scale = expected64.square().mean().sqrt().clamp_min(1e-20)
        assert err / scale < 0.008


@pytest.mark.parametrize("tokens,noncontiguous", [(1, False), (2047, False), (2048, False), (2049, True), (4097, False)])
def test_mhc_mix_chunk_exact(tokens, noncontiguous):
    native = pytest.importorskip("lightx2v.models.networks.magi2.kernels")
    from lightx2v_fl.models.magi2.mhc import musa_chunked_mix

    torch.manual_seed(70)
    streams = torch.randn(tokens, 4, 64).to(torch.bfloat16)
    if noncontiguous:
        streams = streams.transpose(1, 2).contiguous().transpose(1, 2)
        assert not streams.is_contiguous()
    residual = torch.randn(tokens, 64).to(torch.bfloat16)
    post = torch.randn(tokens, 4)
    res = torch.randn(tokens, 4, 4)
    args = (streams, residual, post, res, 20, 1e-12)
    expected = native.mix_residual_streams(*args, inplace=False)
    before = streams.clone()
    actual = musa_chunked_mix(native.mix_residual_streams)(*args, inplace=True)
    assert torch.equal(expected, actual)
    assert torch.equal(streams, before)
    assert actual.untyped_storage().data_ptr() != streams.untyped_storage().data_ptr()

    gate = (2 * post.double().sigmoid()).to(streams.dtype).double()
    m = res.double().softmax(-1) + 1e-12
    for _ in range(20):
        m = m / (m.sum(-2, keepdim=True) + 1e-12)
        m = m / (m.sum(-1, keepdim=True) + 1e-12)
    m = m.to(streams.dtype).double()
    golden = (
        torch.einsum("tij,tjc->tic", m, streams.double())
        + gate[:, :, None] * residual.double()[:, None, :]
    ).to(streams.dtype)
    gold64 = golden.double()
    err = (actual.double() - gold64).square().mean().sqrt()
    ref_err = (expected.double() - gold64).square().mean().sqrt()
    assert err == ref_err
    assert err / gold64.square().mean().sqrt().clamp_min(1e-20) < 0.008
